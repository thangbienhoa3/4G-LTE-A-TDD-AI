"""Convert ``best.pt`` to OpenVINO FP32/FP16 IR and compare both variants.

The FP16 variant uses OpenVINO's standard constant compression.  OpenVINO
stores eligible floating-point constants as FP16 and inserts conversions when
the target CPU executes the graph in FP32.  The report therefore records both
IR constant types and actual CPU kernel execution types.

Accuracy is measured end-to-end on the LTE test grid after reconstructing all
1,200 subcarriers from the checkpoint's overlapping 300-subcarrier windows.
Latency and throughput use batch size one, one synchronous infer request and
one CPU stream for an apples-to-apples comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import openvino as ov
import torch
from torch.utils.data import ConcatDataset, DataLoader

from channel_data import SISOChannelDataset, resolve_dataset_paths
from channel_ops import build_model_from_checkpoint, checkpoint_window
from subband import window_starts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/models/best.pt"))
    parser.add_argument("--onnx", type=Path, default=Path("artifacts/models/best_fp32.onnx"))
    parser.add_argument("--test", nargs="+", default=["data/siso_h5/test_part*.h5"])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/models/openvino_fp16")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("artifacts/results/openvino_fp32_fp16.json")
    )
    parser.add_argument("--accuracy-batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--benchmark-runs", type=int, default=500)
    parser.add_argument("--benchmark-rounds", type=int, default=5)
    parser.add_argument("--max-nmse-regression-db", type=float, default=0.1)
    parser.add_argument("--min-speedup-percent", type=float, default=5.0)
    args = parser.parse_args()
    positive = ("accuracy_batch_size", "warmup", "benchmark_runs", "benchmark_rounds")
    if any(getattr(args, name) < 1 for name in positive):
        parser.error("Batch sizes and run counts must be positive.")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive.")
    if args.max_nmse_regression_db < 0 or args.min_speedup_percent < 0:
        parser.error("Decision thresholds must be non-negative.")
    return args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dataset(
    patterns: Iterable[str | Path], feature_spec: Any
) -> ConcatDataset:
    paths = resolve_dataset_paths(list(patterns))
    datasets = [SISOChannelDataset(path, feature_spec) for path in paths]
    if any(dataset.split is not None and dataset.split != "test" for dataset in datasets):
        raise ValueError("Expected only test shards.")
    return ConcatDataset(datasets)


def convert_models(onnx_path: Path, output_dir: Path) -> dict[str, Path]:
    """Create IR files from exactly the same source graph."""

    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / "best_fp32.xml"
    fp16_path = output_dir / "best_fp16.xml"
    core = ov.Core()
    model = core.read_model(onnx_path)
    ov.save_model(model, fp32_path, compress_to_fp16=False)
    # This is OpenVINO's supported FP16 IR conversion: constants are compressed
    # while the graph keeps its externally visible FP32 input/output contract.
    ov.save_model(model, fp16_path, compress_to_fp16=True)
    return {"fp32": fp32_path, "fp16": fp16_path}


class OpenVINOSubbandBackend:
    def __init__(self, model_path: Path, chunk_size: int, overlap: int) -> None:
        self.model_path = model_path
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.compiled = ov.Core().compile_model(
            model_path,
            "CPU",
            {
                "PERFORMANCE_HINT": "LATENCY",
                "NUM_STREAMS": "1",
            },
        )
        self.request = self.compiled.create_infer_request()
        self.output = self.compiled.output(0)

    def chunk(self, inputs: np.ndarray) -> np.ndarray:
        result = self.request.infer({"input": inputs})
        return np.asarray(result[self.output])

    def full(self, inputs: np.ndarray) -> np.ndarray:
        starts = window_starts(inputs.shape[-2], self.chunk_size, self.overlap)
        weights = np.arange(self.chunk_size, dtype=np.float32)
        weights = np.minimum(weights + 1, self.chunk_size - weights)[None, None, :, None]
        output = np.zeros((len(inputs), 2, inputs.shape[-2], 14), dtype=np.float32)
        denominator = np.zeros((1, 1, inputs.shape[-2], 1), dtype=np.float32)
        for start in starts:
            end = start + self.chunk_size
            chunk = np.ascontiguousarray(inputs[:, :, start:end, :])
            output[:, :, start:end, :] += self.chunk(chunk) * weights
            denominator[:, :, start:end, :] += weights
        return output / denominator

    def kernel_summary(self, example: np.ndarray) -> dict[str, Any]:
        profiled = ov.Core().compile_model(
            self.model_path,
            "CPU",
            {
                "PERFORMANCE_HINT": "LATENCY",
                "NUM_STREAMS": "1",
                "PERF_COUNT": "YES",
            },
        )
        request = profiled.create_infer_request()
        chunk = np.ascontiguousarray(example[:, :, : self.chunk_size, :])
        request.infer({"input": chunk})
        relevant = [
            item
            for item in request.get_profiling_info()
            if item.node_type in {"Convolution", "FullyConnected", "MatMul"}
        ]
        counts = Counter(f"{item.node_type}:{item.exec_type}" for item in relevant)
        return {
            "counts": dict(counts),
            "nodes": [
                {
                    "name": item.node_name,
                    "type": item.node_type,
                    "exec_type": item.exec_type,
                }
                for item in relevant
            ],
        }


def evaluate_pair(
    backends: dict[str, OpenVINOSubbandBackend],
    dataset: ConcatDataset,
    batch_size: int,
    max_samples: int | None,
) -> dict[str, Any]:
    count = len(dataset) if max_samples is None else min(max_samples, len(dataset))
    if count < 1:
        raise ValueError("Cannot evaluate an empty dataset.")
    # ConcatDataset does not require a Subset when the full test set is used.
    source: Any = dataset
    if count != len(dataset):
        source = torch.utils.data.Subset(dataset, range(count))
    loader = DataLoader(source, batch_size=batch_size, shuffle=False, num_workers=0)

    totals = {
        name: {"error": 0.0, "power": 0.0, "sample_nmse": 0.0}
        for name in backends
    }
    drift_squared = reference_squared = 0.0
    drift_elements = 0
    max_abs = 0.0

    for inputs, targets in loader:
        inputs_np = np.ascontiguousarray(inputs.numpy(), dtype=np.float32)
        targets_np = np.asarray(targets.numpy(), dtype=np.float32)
        predictions = {name: backend.full(inputs_np) for name, backend in backends.items()}
        target_power_per_sample = np.square(targets_np, dtype=np.float64).sum((1, 2, 3))
        for name, prediction in predictions.items():
            error_per_sample = np.square(
                prediction - targets_np, dtype=np.float64
            ).sum((1, 2, 3))
            totals[name]["error"] += float(error_per_sample.sum())
            totals[name]["power"] += float(target_power_per_sample.sum())
            totals[name]["sample_nmse"] += float(
                (error_per_sample / np.maximum(target_power_per_sample, 1e-8)).sum()
            )

        drift = predictions["fp16"] - predictions["fp32"]
        drift_squared += float(np.square(drift, dtype=np.float64).sum())
        reference_squared += float(np.square(predictions["fp32"], dtype=np.float64).sum())
        drift_elements += drift.size
        max_abs = max(max_abs, float(np.abs(drift).max()))

    result: dict[str, Any] = {"samples": count, "variants": {}}
    for name, values in totals.items():
        global_nmse = values["error"] / max(values["power"], 1e-12)
        mean_sample_nmse = values["sample_nmse"] / count
        result["variants"][name] = {
            "global_nmse": global_nmse,
            "global_nmse_db": 10.0 * math.log10(max(global_nmse, 1e-12)),
            "mean_sample_nmse": mean_sample_nmse,
            "mean_sample_nmse_db": 10.0 * math.log10(max(mean_sample_nmse, 1e-12)),
        }
    result["fp16_drift_vs_fp32"] = {
        "relative_l2": math.sqrt(drift_squared) / max(math.sqrt(reference_squared), 1e-12),
        "rmse": math.sqrt(drift_squared / max(drift_elements, 1)),
        "max_abs": max_abs,
    }
    return result


def benchmark_pair(
    backends: dict[str, OpenVINOSubbandBackend],
    example: np.ndarray,
    warmup: int,
    runs: int,
    rounds: int,
) -> dict[str, Any]:
    """Interleave variants on every inference to reduce thermal/order bias."""

    names = list(backends)
    for warmup_index in range(warmup):
        order = names if warmup_index % 2 == 0 else list(reversed(names))
        for name in order:
            backends[name].full(example)

    timings: dict[str, list[float]] = {name: [] for name in backends}
    completed = runs * rounds
    for run_index in range(completed):
        order = names if run_index % 2 == 0 else list(reversed(names))
        for name in order:
            backend = backends[name]
            started = time.perf_counter_ns()
            backend.full(example)
            timings[name].append((time.perf_counter_ns() - started) / 1e6)

    result: dict[str, Any] = {}
    for name, values in timings.items():
        mean_latency = statistics.fmean(values)
        result[name] = {
            "batch_size": 1,
            "input_shape": list(example.shape),
            "subband_calls_per_batch": len(
                window_starts(example.shape[-2], backends[name].chunk_size, backends[name].overlap)
            ),
            "runs": completed,
            "measurement_order": "interleaved_fp32_fp16_per_inference",
            "latency_mean_ms": mean_latency,
            "latency_p50_ms": statistics.median(values),
            "latency_p95_ms": float(np.percentile(values, 95)),
            "batches_per_second": 1000.0 / mean_latency,
        }
    return result


def model_summary(path: Path) -> dict[str, Any]:
    model = ov.Core().read_model(path)
    constants = Counter(
        str(node.get_output_element_type(0))
        for node in model.get_ops()
        if node.get_type_name() == "Constant"
    )
    xml_path, bin_path = path, path.with_suffix(".bin")
    return {
        "xml_bytes": xml_path.stat().st_size,
        "bin_bytes": bin_path.stat().st_size,
        "total_bytes": xml_path.stat().st_size + bin_path.stat().st_size,
        "xml_sha256": sha256(xml_path),
        "bin_sha256": sha256(bin_path),
        "constant_types": dict(constants),
        "input_type": str(model.input(0).get_element_type()),
        "output_type": str(model.output(0).get_element_type()),
    }


def main(args: argparse.Namespace) -> None:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    _, feature_spec = build_model_from_checkpoint(checkpoint, "cpu")
    chunk_size, overlap = checkpoint_window(checkpoint["config"])
    dataset = load_dataset(args.test, feature_spec)

    paths = convert_models(args.onnx, args.output_dir)
    backends = {
        name: OpenVINOSubbandBackend(path, chunk_size, overlap)
        for name, path in paths.items()
    }
    example_inputs, _ = dataset[0]
    example = np.ascontiguousarray(example_inputs.numpy()[None], dtype=np.float32)

    accuracy = evaluate_pair(
        backends, dataset, args.accuracy_batch_size, args.max_samples
    )
    performance = benchmark_pair(
        backends,
        example,
        args.warmup,
        args.benchmark_runs,
        args.benchmark_rounds,
    )
    fp32_nmse_db = accuracy["variants"]["fp32"]["global_nmse_db"]
    fp16_nmse_db = accuracy["variants"]["fp16"]["global_nmse_db"]
    nmse_regression_db = fp16_nmse_db - fp32_nmse_db
    fp32_p50 = performance["fp32"]["latency_p50_ms"]
    fp16_p50 = performance["fp16"]["latency_p50_ms"]
    speedup_percent = (fp32_p50 / fp16_p50 - 1.0) * 100.0
    accuracy_ok = nmse_regression_db <= args.max_nmse_regression_db
    speed_ok = speedup_percent >= args.min_speedup_percent
    keep = accuracy_ok and speed_ok

    report = {
        "scope": {
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha256(args.checkpoint),
            "source_onnx": str(args.onnx.resolve()),
            "source_onnx_sha256": sha256(args.onnx),
            "test_patterns": list(map(str, args.test)),
            "test_samples": accuracy["samples"],
            "accuracy_batch_size": args.accuracy_batch_size,
            "benchmark_batch_size": 1,
            "chunk_size": chunk_size,
            "chunk_overlap": overlap,
            "full_subcarriers": int(example.shape[-2]),
            "runtime_mode": "CPU, LATENCY hint, NUM_STREAMS=1, synchronous",
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu": ov.Core().get_property("CPU", "FULL_DEVICE_NAME"),
            "openvino": ov.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "conversion": {
            "fp32": "OpenVINO IR, compress_to_fp16=False",
            "fp16": "OpenVINO IR, compress_to_fp16=True (FP16 constant compression)",
        },
        "models": {
            name: {
                "path": str(path.resolve()),
                "summary": model_summary(path),
                "cpu_kernels": backends[name].kernel_summary(example),
            }
            for name, path in paths.items()
        },
        "accuracy": accuracy,
        "performance": performance,
        "comparison": {
            "fp16_minus_fp32_global_nmse_db": nmse_regression_db,
            "fp16_p50_speedup_percent": speedup_percent,
            "fp16_storage_reduction_percent": (
                1.0
                - model_summary(paths["fp16"])["total_bytes"]
                / model_summary(paths["fp32"])["total_bytes"]
            )
            * 100.0,
        },
        "decision": {
            "keep_fp16_for_runtime": keep,
            "recommendation": "keep" if keep else "discard",
            "accuracy_pass": accuracy_ok,
            "speed_pass": speed_ok,
            "criteria": {
                "max_nmse_regression_db": args.max_nmse_regression_db,
                "min_p50_speedup_percent": args.min_speedup_percent,
            },
            "reason": (
                "FP16 meets both the accuracy and material speedup criteria."
                if keep
                else "FP16 does not meet both the accuracy and material speedup criteria."
            ),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(parse_args())
