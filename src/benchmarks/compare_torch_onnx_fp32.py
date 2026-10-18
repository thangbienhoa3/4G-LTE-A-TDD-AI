"""Compare PyTorch eager/compiled and ONNX Runtime FP32 inference.

The accuracy pass feeds identical batches to both backends and reports NMSE,
linear-LS gain, output drift, SNR-binned NMSE, latency, throughput, and file
sizes.  Subband inference uses the checkpoint's original window and overlap.

Example:
    python src/benchmarks/compare_torch_onnx_fp32.py \
        --checkpoint artifacts/models/best.pt \
        --test "data/siso_h5/test_part*.h5" \
        --onnx artifacts/models/best_fp32.onnx \
        --output artifacts/results/torch_vs_onnx_fp32.json
"""

from __future__ import annotations

# Support direct script execution as well as package imports.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import ConcatDataset, DataLoader

from data.channel_data import SISOChannelDataset, resolve_dataset_paths
from estimation.channel_model import sample_nmse
from estimation.channel_ops import build_model_from_checkpoint, checkpoint_window
from estimation.subband import predict_subbands, window_starts


DEFAULT_SNR_EDGES = (-math.inf, 0.0, 5.0, 10.0, 15.0, 20.0, math.inf)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--throughput-batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--latency-runs", type=int, default=100)
    parser.add_argument("--throughput-runs", type=int, default=20)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune"),
        default="reduce-overhead",
    )
    parser.add_argument("--force-export", action="store_true")
    args = parser.parse_args()
    positive = (
        "batch_size", "throughput_batch_size", "warmup", "latency_runs",
        "throughput_runs", "torch_threads",
    )
    if any(getattr(args, name) < 1 for name in positive) or args.workers < 0:
        parser.error("Batch sizes, run counts, and threads must be positive; workers >= 0.")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive.")
    return args


def require_onnxruntime():
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise SystemExit(
            "onnxruntime is required. Install it with: python -m pip install onnxruntime"
        ) from error
    return ort


def export_onnx(model: nn.Module, path: Path, feature_count: int, chunk_size: int) -> None:
    """Export dynamic batch and frequency axes for native-band inference."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, feature_count, chunk_size or 600, 2, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch", 2: "subcarriers"},
                      "output": {0: "batch", 2: "subcarriers"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    import onnx

    onnx.checker.check_model(onnx.load(path))


class OnnxSubbandBackend:
    """Apply the ONNX chunk model with PyTorch-equivalent reconstruction."""

    def __init__(self, session: Any, chunk_size: int, overlap: int) -> None:
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.chunk_size = chunk_size
        self.overlap = overlap

    def __call__(self, inputs: Tensor) -> Tensor:
        array = inputs.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
        if self.chunk_size == 0 or self.chunk_size >= array.shape[-2]:
            return torch.from_numpy(self.session.run(None, {self.input_name: array})[0])
        starts = window_starts(array.shape[-2], self.chunk_size, self.overlap)
        weights = np.arange(self.chunk_size, dtype=np.float32)
        weights = np.minimum(weights + 1, self.chunk_size - weights)[None, None, :, None]
        output = None
        denominator = np.zeros((1, 1, array.shape[-2], 1), dtype=np.float32)
        for start in starts:
            end = start + self.chunk_size
            prediction = self.session.run(
                None, {self.input_name: np.ascontiguousarray(array[..., start:end, :])}
            )[0]
            if output is None:
                output = np.zeros(
                    (prediction.shape[0], prediction.shape[1], array.shape[-2], prediction.shape[-1]),
                    dtype=np.float32,
                )
            output[..., start:end, :] += prediction.astype(np.float32, copy=False) * weights
            denominator[..., start:end, :] += weights
        return torch.from_numpy(output / denominator)


def torch_backend(model: nn.Module, chunk_size: int, overlap: int) -> Callable[[Tensor], Tensor]:
    @torch.inference_mode()
    def predict(inputs: Tensor) -> Tensor:
        return predict_subbands(model, inputs, chunk_size, overlap).cpu()

    return predict


def _db(value: float) -> float:
    return 10.0 * math.log10(max(value, 1e-12))


def _snr_db(inputs: Tensor, snr_index: int) -> Tensor:
    """Schema-v2 stores SNR normalized from [-5, 30] dB to [0, 1]."""
    return inputs[:, snr_index, 0, 0].float() * 35.0 - 5.0


def compare_accuracy(
    loader: DataLoader,
    torch_predict: Callable[[Tensor], Tensor],
    compiled_predict: Callable[[Tensor], Tensor],
    onnx_predict: Callable[[Tensor], Tensor],
    baseline_model: Any,
    snr_index: int,
) -> dict[str, Any]:
    totals = {
        "torch_nmse": 0.0, "compiled_nmse": 0.0,
        "onnx_nmse": 0.0, "ls_nmse": 0.0,
    }
    drift_template = {"abs_sum": 0.0, "squared_sum": 0.0, "max_abs": 0.0,
                      "reference_squared_sum": 0.0, "elements": 0}
    drifts = {"compiled": drift_template.copy(), "onnx": drift_template.copy()}
    bins = [
        {"low": low, "high": high, "count": 0, "torch_sum": 0.0,
         "compiled_sum": 0.0, "onnx_sum": 0.0}
        for low, high in zip(DEFAULT_SNR_EDGES[:-1], DEFAULT_SNR_EDGES[1:])
    ]
    samples = 0
    for inputs, target in loader:
        torch_output = torch_predict(inputs)
        compiled_output = compiled_predict(inputs)
        onnx_output = onnx_predict(inputs)
        torch_values = sample_nmse(torch_output, target)
        compiled_values = sample_nmse(compiled_output, target)
        onnx_values = sample_nmse(onnx_output, target)
        ls_values = sample_nmse(baseline_model.baseline(inputs), target)
        batch_size = len(inputs)
        samples += batch_size
        totals["torch_nmse"] += float(torch_values.sum())
        totals["compiled_nmse"] += float(compiled_values.sum())
        totals["onnx_nmse"] += float(onnx_values.sum())
        totals["ls_nmse"] += float(ls_values.sum())

        for name, output in (("compiled", compiled_output), ("onnx", onnx_output)):
            difference = (output - torch_output).float()
            drift = drifts[name]
            drift["abs_sum"] += float(difference.abs().sum())
            drift["squared_sum"] += float(difference.square().sum())
            drift["max_abs"] = max(drift["max_abs"], float(difference.abs().max()))
            drift["reference_squared_sum"] += float(torch_output.float().square().sum())
            drift["elements"] += difference.numel()

        snrs = _snr_db(inputs, snr_index)
        for entry in bins:
            mask = (snrs >= entry["low"]) & (snrs < entry["high"])
            count = int(mask.sum())
            if count:
                entry["count"] += count
                entry["torch_sum"] += float(torch_values[mask].sum())
                entry["compiled_sum"] += float(compiled_values[mask].sum())
                entry["onnx_sum"] += float(onnx_values[mask].sum())

    if not samples:
        raise ValueError("Cannot compare an empty test set.")
    means = {name: value / samples for name, value in totals.items()}
    torch_db, compiled_db, onnx_db, ls_db = map(
        _db, (means["torch_nmse"], means["compiled_nmse"],
              means["onnx_nmse"], means["ls_nmse"])
    )
    snr_report = []
    for entry in bins:
        if not entry["count"]:
            continue
        torch_mean = entry["torch_sum"] / entry["count"]
        compiled_mean = entry["compiled_sum"] / entry["count"]
        onnx_mean = entry["onnx_sum"] / entry["count"]
        snr_report.append({
            "snr_low_db": entry["low"] if math.isfinite(entry["low"]) else None,
            "snr_high_db": entry["high"] if math.isfinite(entry["high"]) else None,
            "samples": entry["count"], "torch_nmse": torch_mean,
            "torch_nmse_db": _db(torch_mean), "onnx_nmse": onnx_mean,
            "onnx_nmse_db": _db(onnx_mean),
            "compiled_nmse": compiled_mean, "compiled_nmse_db": _db(compiled_mean),
            "compiled_minus_torch_nmse_db": _db(compiled_mean) - _db(torch_mean),
            "onnx_minus_torch_nmse_db": _db(onnx_mean) - _db(torch_mean),
        })
    def drift_report(drift: dict[str, float]) -> dict[str, float]:
        return {
            "mae": drift["abs_sum"] / drift["elements"],
            "rmse": math.sqrt(drift["squared_sum"] / drift["elements"]),
            "max_abs": drift["max_abs"],
            "relative_l2": math.sqrt(drift["squared_sum"])
            / max(math.sqrt(drift["reference_squared_sum"]), 1e-12),
        }
    return {
        "samples": samples,
        "torch_fp32": {"nmse": means["torch_nmse"], "nmse_db": torch_db,
                        "gain_over_linear_ls_db": ls_db - torch_db},
        "torch_compiled_fp32": {
            "nmse": means["compiled_nmse"], "nmse_db": compiled_db,
            "gain_over_linear_ls_db": ls_db - compiled_db,
        },
        "onnx_fp32": {"nmse": means["onnx_nmse"], "nmse_db": onnx_db,
                       "gain_over_linear_ls_db": ls_db - onnx_db},
        "linear_ls": {"nmse": means["ls_nmse"], "nmse_db": ls_db},
        "compiled_minus_torch_nmse_db": compiled_db - torch_db,
        "onnx_minus_torch_nmse_db": onnx_db - torch_db,
        "output_drift_compiled_vs_torch": drift_report(drifts["compiled"]),
        "output_drift_onnx_vs_torch": drift_report(drifts["onnx"]),
        "snr_bins": snr_report,
    }


def benchmark(predict: Callable[[Tensor], Tensor], inputs: Tensor, warmup: int, runs: int) -> dict[str, float]:
    for _ in range(warmup):
        predict(inputs)
    timings = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        predict(inputs)
        timings.append((time.perf_counter_ns() - start) / 1e6)
    return {"p50_ms": float(np.percentile(timings, 50)),
            "p95_ms": float(np.percentile(timings, 95))}


def throughput(predict: Callable[[Tensor], Tensor], inputs: Tensor, warmup: int, runs: int) -> float:
    for _ in range(warmup):
        predict(inputs)
    start = time.perf_counter()
    for _ in range(runs):
        predict(inputs)
    return len(inputs) * runs / (time.perf_counter() - start)


def main(args: argparse.Namespace) -> None:
    ort = require_onnxruntime()
    torch.set_num_threads(args.torch_threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model, feature_spec = build_model_from_checkpoint(checkpoint, "cpu")
    model.eval()
    compiled_model = torch.compile(model, mode=args.compile_mode)
    chunk_size, overlap = checkpoint_window(checkpoint["config"])
    if args.force_export or not args.onnx.exists():
        export_onnx(model, args.onnx, len(feature_spec.features), chunk_size)

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.torch_threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"]
    )
    onnx_predict = OnnxSubbandBackend(session, chunk_size, overlap)
    pytorch_predict = torch_backend(model, chunk_size, overlap)
    compiled_predict = torch_backend(compiled_model, chunk_size, overlap)

    paths = resolve_dataset_paths(args.test)
    datasets = [SISOChannelDataset(path, feature_spec) for path in paths]
    if any(dataset.split is not None and dataset.split != "test" for dataset in datasets):
        raise ValueError("Every versioned --test shard must declare split='test'.")
    test_data = ConcatDataset(datasets)
    from estimation.subband import FullBandBatchSampler
    loader = DataLoader(test_data,
                        batch_sampler=FullBandBatchSampler(test_data, args.batch_size, max_samples=args.max_samples),
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    result = compare_accuracy(
        loader, pytorch_predict, compiled_predict, onnx_predict,
        model, feature_spec.index("snr_norm")
    )

    sample_inputs, _ = next(iter(loader))
    latency_input = sample_inputs[:1].contiguous()
    throughput_input = sample_inputs[:args.throughput_batch_size].contiguous()
    if len(throughput_input) < args.throughput_batch_size:
        repeats = math.ceil(args.throughput_batch_size / len(throughput_input))
        throughput_input = throughput_input.repeat(repeats, 1, 1, 1)[:args.throughput_batch_size]
    result["performance"] = {
        "scope": "model-only CPU inference; excludes data loading",
        "torch_fp32_latency_batch1": benchmark(pytorch_predict, latency_input, args.warmup, args.latency_runs),
        "torch_compiled_fp32_latency_batch1": benchmark(compiled_predict, latency_input, args.warmup, args.latency_runs),
        "onnx_fp32_latency_batch1": benchmark(onnx_predict, latency_input, args.warmup, args.latency_runs),
        "throughput_batch_size": args.throughput_batch_size,
        "torch_fp32_samples_per_second": throughput(pytorch_predict, throughput_input, args.warmup, args.throughput_runs),
        "torch_compiled_fp32_samples_per_second": throughput(compiled_predict, throughput_input, args.warmup, args.throughput_runs),
        "onnx_fp32_samples_per_second": throughput(onnx_predict, throughput_input, args.warmup, args.throughput_runs),
    }
    result["artifacts"] = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "onnx": str(args.onnx.resolve()),
        "onnx_bytes": args.onnx.stat().st_size,
        "test_files": [str(path) for path in paths],
    }
    result["environment"] = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "onnxruntime": ort.__version__,
        "provider": "CPUExecutionProvider", "torch_threads": args.torch_threads,
        "torch_compile_mode": args.compile_mode,
        "chunk_size": chunk_size, "chunk_overlap": overlap,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main(parse_args())
