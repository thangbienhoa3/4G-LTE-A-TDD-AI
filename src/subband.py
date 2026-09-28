"""PRB-aligned frequency patches and deterministic overlap reconstruction."""

import torch
from torch.utils.data import Dataset

from channel_contract import (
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

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        values = self.dataset[index]
        if any(value.shape[-2] != self.num_subcarriers for value in values):
            raise ValueError("All sample tensors must share the full frequency axis.")
        choices = (self.num_subcarriers - self.chunk_size) // self.alignment + 1
        start = int(torch.randint(choices, ()).item()) * self.alignment
        return tuple(value[..., start:start + self.chunk_size, :].contiguous()
                     for value in values)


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
) -> torch.Tensor:
    """Call an eval-mode model per window and blend full-band outputs in FP32.

    Positive triangular weights favor window centers without zero-weight edges.
    GroupNorm and legacy RMS depend on patch width: this need not equal a
    single full-band forward pass. Call model.eval() before using this helper.
    """
    starts = window_starts(inputs.shape[-2], chunk_size, overlap)
    weights = torch.arange(chunk_size, device=inputs.device, dtype=torch.float32)
    weights = torch.minimum(weights + 1, chunk_size - weights).view(1, 1, -1, 1)
    output: torch.Tensor | None = None
    denominator = torch.zeros(1, 1, inputs.shape[-2], 1, device=inputs.device)
    for start in starts:
        end = start + chunk_size
        prediction = model(inputs[..., start:end, :].contiguous()).float()
        if output is None:
            output = prediction.new_zeros(
                prediction.shape[0], prediction.shape[1], inputs.shape[-2], prediction.shape[-1])
        output[..., start:end, :] += prediction * weights
        denominator[..., start:end, :] += weights
    if output is None:  # ``window_starts`` always returns at least one window.
        raise RuntimeError("Subband reconstruction produced no windows.")
    return output / denominator
