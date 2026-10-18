"""Shared evaluation, checkpoint, and benchmarking operations."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from estimation.channel_contract import (
    DEFAULT_MODEL_CHANNELS,
    DEFAULT_RESIDUAL_BLOCKS,
    NUM_SUBCARRIERS,
    FeatureSpec,
    feature_spec_from_checkpoint,
)
from estimation.channel_model import SISOChannelEstimator, sample_nmse
from estimation.subband import predict_subbands


def build_model_from_checkpoint(
    checkpoint: Mapping[str, Any], device: torch.device | str = "cpu"
) -> tuple[nn.Module, FeatureSpec]:
    """Construct an evaluation model from its serialized semantic contract."""

    feature_spec = feature_spec_from_checkpoint(checkpoint)
    config = checkpoint["config"]
    if config.get("model_variant") == "compact_siso_v1":
        # Imported lazily so historical checkpoints keep the same lightweight
        # dependency path and state-dict behavior.
        from estimation.compact_channel_model import CompactSISOChannelEstimator

        model = CompactSISOChannelEstimator(
            channels=int(config.get("channels", 16)),
            blocks=int(config.get("blocks", 3)),
            input_contract=feature_spec.contract,
            use_film=bool(config.get("film", True)),
            normalization=str(config.get("normalization", "batch")),
            activation=str(config.get("activation", "relu")),
            feature_spec=feature_spec,
        )
    else:
        model = SISOChannelEstimator(
            channels=int(config.get("channels", DEFAULT_MODEL_CHANNELS)),
            blocks=int(config.get("blocks", DEFAULT_RESIDUAL_BLOCKS)),
            input_contract=feature_spec.contract,
            use_film=bool(config.get("film", False)),
            feature_spec=feature_spec,
        )
    model.load_state_dict(checkpoint["model"])
    return model.to(device), feature_spec


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    baseline_model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
    chunk_size: int = NUM_SUBCARRIERS,
    overlap: int = 0,
    window_batch_size: int = 1,
) -> tuple[float, float]:
    """Return model and linear-LS NMSE averaged over individual examples."""

    model.eval()
    totals = torch.zeros(2, device=device)
    sample_count = 0
    for inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            prediction = predict_subbands(model, inputs, chunk_size, overlap, window_batch_size)
        totals[0] += sample_nmse(prediction, target).sum()
        totals[1] += sample_nmse(baseline_model.baseline(inputs), target).sum()
        sample_count += len(inputs)
    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty data loader.")
    return tuple((totals / sample_count).tolist())


@torch.inference_mode()
def benchmark(
    model: nn.Module, inputs: Tensor, amp: bool, runs: int = 100
) -> tuple[float, float]:
    """Measure warmed batch-one model latency and return p50/p95 milliseconds."""

    if runs < 1:
        raise ValueError("Benchmark runs must be positive.")
    model.eval()
    inputs = inputs[:1].contiguous()
    device = inputs.device
    timings = []
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        for _ in range(20):
            model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for _ in range(runs):
            start = time.perf_counter()
            model(inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start) * 1_000)

    values = torch.tensor(timings)
    p50 = float(values.median())
    p95 = float(values.quantile(0.95))
    print(
        f"Batch=1 model latency ({device}, AMP={amp}): "
        f"p50={p50:.3f} ms, p95={p95:.3f} ms; "
        "excludes host/device transfers and other receiver stages."
    )
    return p50, p95


def save_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically replace a checkpoint after serialization succeeds."""

    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def checkpoint_window(config: Mapping[str, Any]) -> tuple[int, int]:
    """Return inference window settings with legacy-checkpoint defaults."""

    return (
        int(config.get("chunk_size", NUM_SUBCARRIERS)),
        int(config.get("chunk_overlap", 0)),
    )
