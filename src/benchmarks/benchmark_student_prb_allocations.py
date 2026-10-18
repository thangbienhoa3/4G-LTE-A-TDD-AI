"""Benchmark dynamic best_student OpenVINO inference by LTE UL PRB allocation."""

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
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from estimation.channel_contract import NUM_SUBCARRIERS, PRB_SUBCARRIERS
from data.channel_data import SISOChannelDataset, resolve_dataset_paths
from estimation.channel_ops import build_model_from_checkpoint
from benchmarks.compare_openvino_checkpoints import (
    OpenVINOFullGrid,
    export_checkpoint,
    percentile,
    project_path,
    project_pattern,
    timed_runs,
)


BANDWIDTH_CONFIGS = (
    ("1.4 MHz", 6),
    ("3 MHz", 15),
    ("5 MHz", 25),
    ("10 MHz", 50),
    ("15 MHz", 75),
    ("20 MHz", 100),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=project_path,
                        default=project_path("artifacts/models/best_student.pt"))
    parser.add_argument("--test", nargs="+", type=project_pattern,
                        default=[project_pattern("data/siso_h5/test_part*.h5")])
    parser.add_argument("--output-dir", type=project_path,
                        default=project_path("artifacts/models/openvino_comparison"))
    parser.add_argument("--report", type=project_path,
                        default=project_path("artifacts/results/best_student_prb_benchmark.json"))
    parser.add_argument("--accuracy-batch-size", type=int, default=32)
    parser.add_argument("--throughput-batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--latency-runs", type=int, default=500)
    parser.add_argument("--throughput-runs", type=int, default=50)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force-export", action="store_true")
    args = parser.parse_args()
    if any(getattr(args, name) < 1 for name in (
        "accuracy_batch_size", "throughput_batch_size", "warmup",
        "latency_runs", "throughput_runs", "threads",
    )):
        parser.error("Batch sizes, run counts, warmup and threads must be positive.")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive.")
    return args


def centered_allocation(prbs: int) -> tuple[int, int]:
    """Return a PRB-aligned centered slice in the 100-PRB source grid."""

    subcarriers = prbs * PRB_SUBCARRIERS
    start_prb = (NUM_SUBCARRIERS // PRB_SUBCARRIERS - prbs) // 2
    start = start_prb * PRB_SUBCARRIERS
    return start, start + subcarriers


def main(args: argparse.Namespace) -> None:
    checkpoint, feature_spec, onnx_path, ir_path = export_checkpoint(
        args.checkpoint, "best_student", args.output_dir, args.force_export
    )
    del checkpoint
    paths = resolve_dataset_paths(args.test)
    datasets = [SISOChannelDataset(path, feature_spec) for path in paths]
    if any(dataset.split not in (None, "test") for dataset in datasets):
        raise ValueError("Every --test shard must declare split='test'.")
    data: Any = ConcatDataset(datasets)
    count = len(data) if args.max_samples is None else min(args.max_samples, len(data))
    if count != len(data):
        data = Subset(data, range(count))
    loader = DataLoader(data, batch_size=args.accuracy_batch_size, shuffle=False)

    results: dict[str, Any] = {}
    for bandwidth, prbs in BANDWIDTH_CONFIGS:
        start, end = centered_allocation(prbs)
        backend = OpenVINOFullGrid(ir_path, args.threads)
        error_sum = 0.0
        power_sum = 0.0
        example = None
        for inputs, targets in loader:
            inputs_np = np.ascontiguousarray(inputs.numpy()[:, :, start:end, :], dtype=np.float32)
            targets_np = np.asarray(targets.numpy()[:, :, start:end, :], dtype=np.float32)
            if example is None:
                example = inputs_np
            prediction = backend(inputs_np)
            error_sum += float(np.square(prediction - targets_np, dtype=np.float64).sum())
            power_sum += float(np.square(targets_np, dtype=np.float64).sum())
        if example is None:
            raise ValueError("Test dataset is empty.")

        latency_input = np.ascontiguousarray(example[:1])
        repeats = math.ceil(args.throughput_batch_size / len(example))
        throughput_input = np.ascontiguousarray(
            np.concatenate([example] * repeats)[:args.throughput_batch_size]
        )
        latency, _ = timed_runs(backend, latency_input, args.warmup, args.latency_runs)
        batch_times, elapsed = timed_runs(
            backend, throughput_input, args.warmup, args.throughput_runs
        )
        subcarriers = prbs * PRB_SUBCARRIERS
        samples_per_second = args.throughput_runs * args.throughput_batch_size / elapsed
        nmse = error_sum / max(power_sum, 1e-12)
        results[str(prbs)] = {
            "bandwidth": bandwidth,
            "allocated_prbs": prbs,
            "allocated_subcarriers": subcarriers,
            "source_start_prb_zero_based": start // PRB_SUBCARRIERS,
            "source_end_prb_zero_based_inclusive": end // PRB_SUBCARRIERS - 1,
            "nmse": nmse,
            "nmse_db": 10.0 * math.log10(max(nmse, 1e-12)),
            "inference_time_batch1_ms": {
                "mean": statistics.fmean(latency),
                "p50": percentile(latency, 50),
                "p95": percentile(latency, 95),
            },
            "throughput_batch_size": args.throughput_batch_size,
            "throughput_mean_batch_time_ms": statistics.fmean(batch_times),
            "samples_per_second": samples_per_second,
            "million_subcarriers_per_second": samples_per_second * subcarriers / 1e6,
        }
    baseline = results["100"]
    for item in results.values():
        item["latency_speedup_vs_100_prb"] = (
            baseline["inference_time_batch1_ms"]["p50"]
            / item["inference_time_batch1_ms"]["p50"]
        )
        item["nmse_db_change_vs_100_prb"] = item["nmse_db"] - baseline["nmse_db"]

    report = {
        "model": {
            "checkpoint": str(args.checkpoint.resolve()),
            "onnx": str(onnx_path.resolve()),
            "openvino_ir": str(ir_path.resolve()),
            "input_shape": "[batch, 7, allocated_prbs * 12, 2]",
        },
        "protocol": {
            "samples": count,
            "allocation": "One contiguous, PRB-aligned allocation centered in the 100-PRB source grid.",
            "accuracy": "Global NMSE on the target slice matching the allocated PRBs.",
            "timing": "Warmed synchronous OpenVINO IR inference; excludes HDF5 I/O and slicing.",
            "precision": "FP32",
            "threads": args.threads,
            "streams": 1,
            "warmup": args.warmup,
            "latency_runs": args.latency_runs,
            "throughput_runs": args.throughput_runs,
        },
        "results_by_prb": results,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "openvino": ov.__version__,
            "torch": torch.__version__,
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    print(f"Saved: {args.report}")


if __name__ == "__main__":
    main(parse_args())
