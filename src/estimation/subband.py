"""PRB-aligned patches, I/O-local shuffling, and overlap reconstruction."""

from bisect import bisect_right

import torch
from torch.utils.data import ConcatDataset, Dataset, Sampler

from estimation.channel_contract import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    NUM_SUBCARRIERS,
    PRB_SUBCARRIERS,
)


class RandomSubbandDataset(Dataset):
    """One aligned random patch per sample access; torch seeds each worker.

    Wrap only the training split, after checking split independence. Source
    samples remain full-band on disk. No extra normalization is applied.
    """

    def __init__(
        self,
        dataset,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        num_subcarriers: int = NUM_SUBCARRIERS,
        alignment: int = PRB_SUBCARRIERS,
    ) -> None:
        if alignment < 1 or not 0 < chunk_size <= num_subcarriers:
            raise ValueError("Invalid chunk size or alignment.")
        if chunk_size % alignment or num_subcarriers % alignment:
            raise ValueError("Band and chunk sizes must be multiples of alignment.")
        self.dataset = dataset
        self.chunk_size = chunk_size
        self.num_subcarriers = num_subcarriers
        self.alignment = alignment
        self.storage_sample_chunk = preferred_io_block_size(dataset)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        choices = (self.num_subcarriers - self.chunk_size) // self.alignment + 1
        start = int(torch.randint(choices, ()).item()) * self.alignment
        values = _get_subband(self.dataset, index, start, self.chunk_size)
        if any(value.shape[-2] != self.num_subcarriers for value in values):
            if any(value.shape[-2] != self.chunk_size for value in values):
                raise ValueError("Dataset returned an invalid frequency crop.")
        return tuple(value.contiguous() for value in values)


def _get_subband(dataset, index: int, start: int, width: int):
    """Route a global index to a direct sub-band reader when one is available."""

    if isinstance(dataset, ConcatDataset):
        child_index = bisect_right(dataset.cumulative_sizes, index)
        previous = 0 if child_index == 0 else dataset.cumulative_sizes[child_index - 1]
        return _get_subband(
            dataset.datasets[child_index], index - previous, start, width
        )
    reader = getattr(dataset, "get_subband", None)
    if reader is not None:
        return reader(index, start, width)
    values = dataset[index]
    return tuple(value[..., start:start + width, :] for value in values)


def _dataset_segments(dataset, offset: int = 0) -> list[tuple[int, int, int]]:
    """Return global index spans and preferred storage block sizes."""

    if isinstance(dataset, ConcatDataset):
        segments: list[tuple[int, int, int]] = []
        child_offset = offset
        for child in dataset.datasets:
            segments.extend(_dataset_segments(child, child_offset))
            child_offset += len(child)
        return segments
    block_size = max(1, int(getattr(dataset, "storage_sample_chunk", 1)))
    return [(offset, offset + len(dataset), block_size)]


def preferred_io_block_size(dataset) -> int:
    """Return a common HDF5 sample-chunk size, or one when it is unknown."""

    sizes = {block_size for _, _, block_size in _dataset_segments(dataset)}
    return sizes.pop() if len(sizes) == 1 else 1


class ChunkShuffleSampler(Sampler[int]):
    """Shuffle storage blocks and their contents while preserving I/O locality.

    HDF5 shards in this project are gzip-compressed in 64-sample chunks. A
    completely random sample permutation repeatedly decompresses unrelated
    chunks. This sampler still visits every sample exactly once per epoch, but
    keeps samples from one compressed block adjacent in the iterator.
    """

    def __init__(
        self,
        dataset,
        block_size: int | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        if block_size is not None and block_size < 1:
            raise ValueError("block_size must be positive.")
        self.dataset = dataset
        self.block_size = block_size
        self.generator = generator

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self):
        blocks: list[tuple[int, int]] = []
        for segment_start, segment_stop, storage_block in _dataset_segments(
            self.dataset
        ):
            size = self.block_size or storage_block
            for start in range(segment_start, segment_stop, size):
                blocks.append((start, min(start + size, segment_stop)))

        block_order = torch.randperm(len(blocks), generator=self.generator).tolist()
        for block_index in block_order:
            start, stop = blocks[block_index]
            local_order = torch.randperm(
                stop - start, generator=self.generator
            ).tolist()
            for local_index in local_order:
                yield start + local_index


class FullBandBatchSampler(Sampler[list[int]]):
    """Visit every sample once, batching equal bandwidths without padding.

    Shuffle storage blocks and their samples for bounded HDF5 read overhead.
    Incomplete batches are retained separately for each bandwidth.
    """

    def __init__(self, dataset, batch_size, *, shuffle=False, generator=None,
                 shuffle_mode="chunk", block_size=None, max_samples=None):
        if batch_size < 1 or shuffle_mode not in ("chunk", "sample", "none"):
            raise ValueError("Invalid full-band batching options.")
        self.batch_size = batch_size
        self.shuffle = shuffle and shuffle_mode != "none"
        self.generator = generator
        self.shuffle_mode = shuffle_mode
        self.segments = []
        offset = 0
        children = dataset.datasets if isinstance(dataset, ConcatDataset) else [dataset]
        for child in children:
            stop = offset + len(child)
            if max_samples is not None:
                stop = min(stop, max_samples)
            if stop > offset:
                self.segments.append((offset, stop, child.num_subcarriers,
                                      block_size or child.storage_sample_chunk))
            offset += len(child)

    def __len__(self):
        counts = {}
        for start, stop, width, _ in self.segments:
            counts[width] = counts.get(width, 0) + stop - start
        return sum((count + self.batch_size - 1) // self.batch_size
                   for count in counts.values())

    def __iter__(self):
        blocks = []
        for start, stop, width, size in self.segments:
            if self.shuffle_mode == "sample":
                size = 1
            blocks.extend((first, min(first + size, stop), width)
                          for first in range(start, stop, size))
        order = (torch.randperm(len(blocks), generator=self.generator).tolist()
                 if self.shuffle else range(len(blocks)))
        pending = {}
        for block_index in order:
            start, stop, width = blocks[block_index]
            local = (torch.randperm(stop - start, generator=self.generator).tolist()
                     if self.shuffle else range(stop - start))
            batch = pending.setdefault(width, [])
            for index in local:
                batch.append(start + index)
                if len(batch) == self.batch_size:
                    yield batch[:]
                    batch.clear()
        for batch in pending.values():
            if batch:
                yield batch


def window_starts(
    num_subcarriers: int, chunk_size: int, overlap: int
) -> list[int]:
    """Cover every carrier, shifting the last window back rather than padding."""
    if not 0 < chunk_size <= num_subcarriers or not 0 <= overlap < chunk_size:
        raise ValueError("Require 0 <= overlap < chunk_size <= band size.")
    starts = list(range(0, num_subcarriers - chunk_size + 1, chunk_size - overlap))
    last = num_subcarriers - chunk_size
    if starts[-1] != last:
        starts.append(last)
    return starts


@torch.inference_mode()
def predict_subbands(
    model,
    inputs: torch.Tensor,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    window_batch_size: int = 1,
) -> torch.Tensor:
    """Call an eval-mode model per window and blend full-band outputs in FP32.

    Positive triangular weights favor window centers without zero-weight edges.
    GroupNorm and legacy RMS depend on patch width: this need not equal a
    single full-band forward pass. Call model.eval() before using this helper.
    """
    if window_batch_size < 1:
        raise ValueError("window_batch_size must be positive.")
    if chunk_size == 0:
        if overlap != 0:
            raise ValueError("Full-band inference requires zero overlap.")
        return model(inputs).float()
    # A historical teacher window may exceed a newly supported LTE bandwidth.
    if chunk_size >= inputs.shape[-2]:
        return model(inputs).float()
    starts = window_starts(inputs.shape[-2], chunk_size, overlap)
    weights = torch.arange(chunk_size, device=inputs.device, dtype=torch.float32)
    weights = torch.minimum(weights + 1, chunk_size - weights).view(1, 1, -1, 1)
    output: torch.Tensor | None = None
    denominator = torch.zeros(1, 1, inputs.shape[-2], 1, device=inputs.device)
    for offset in range(0, len(starts), window_batch_size):
        group = starts[offset:offset + window_batch_size]
        patches = torch.cat([inputs[..., start:start + chunk_size, :] for start in group])
        predictions = model(patches).float().split(inputs.shape[0])
        for start, prediction in zip(group, predictions):
            end = start + chunk_size
            if output is None:
                output = prediction.new_zeros(
                    prediction.shape[0], prediction.shape[1], inputs.shape[-2], prediction.shape[-1])
            output[..., start:end, :] += prediction * weights
            denominator[..., start:end, :] += weights
    if output is None:  # ``window_starts`` always returns at least one window.
        raise RuntimeError("Subband reconstruction produced no windows.")
    return output / denominator
