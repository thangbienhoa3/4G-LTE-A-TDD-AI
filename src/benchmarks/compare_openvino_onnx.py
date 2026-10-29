"""Compare existing ONNX models using OpenVINO Runtime only.

ONNX export/conversion is deliberately outside this program.  Reported
timings include only warmed, synchronous full-grid inference and exclude model
loading/compilation, dataset I/O, and ONNX creation.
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
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
from torch.utils.data import ConcatDataset, DataLoader, Subset

from estimation.channel_contract import NORMALIZED_FEATURE_SPEC
from data.channel_data import SISOChannelDataset, resolve_dataset_paths
from benchmarks.compare_openvino_checkpoints import (
    OpenVINOFullGrid,
    parse_model,
    percentile,
    project_path,
    project_pattern,
    timed_runs,
)


# Change default input/output paths only in this block.
DEFAULT_MODELS = (
    ("best", "artifacts/models/openvino_comparison/best.onnx"),
    ("best_student", "artifacts/models/openvino_comparison/best_student.onnx"),
)
DEFAULT_TEST = ("data/siso_h5/test_part*.h5",)
DEFAULT_REPORT = "artifacts/results/openvino_existing_onnx_comparison.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", action="append", type=parse_model, metavar="LABEL=ONNX",
        help="Existing ONNX model; repeat for each model to compare.",
    )
    parser.add_argument(
        "--test", nargs="+", type=project_pattern,
        default=[str(project_path(item)) for item in DEFAULT_TEST],
    )
    parser.add_argument("--report", type=project_path, default=project_path(DEFAULT_REPORT))
    parser.add_argument("--accuracy-batch-size", type=int, default=32)
    parser.add_argument("--throughput-batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--latency-runs", type=int, default=100)
    parser.add_argument("--throughput-runs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.model is None:
        args.model = [(name, project_path(path)) for name, path in DEFAULT_MODELS]
    if len(args.model) < 2:
        parser.error("Provide at least two ONNX models.")
    labels = [name for name, _ in args.model]
    if len(labels) != len(set(labels)):
        parser.error("Every model label must be unique.")
    positive = (
        "accuracy_batch_size", "throughput_batch_size", "warmup",
        "latency_runs", "throughput_runs", "threads",
    )
    if any(getattr(args, name) < 1 for name in positive):
        parser.error("Sizes/runs/threads must be positive.")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive.")
    return args


def main(args: argparse.Namespace) -> None:
    models = dict(args.model)
    for path in models.values():
        if path.suffix.lower() != ".onnx" or not path.is_file():
            raise FileNotFoundError(f"Existing ONNX model not found: {path}")

    paths = resolve_dataset_paths(args.test)
    datasets = [SISOChannelDataset(path, NORMALIZED_FEATURE_SPEC) for path in paths]
    data: Any = ConcatDataset(datasets)
    count = len(data) if args.max_samples is None else min(args.max_samples, len(data))
    if count != len(data):
        data = Subset(data, range(count))
    loader = DataLoader(data, batch_size=args.accuracy_batch_size, shuffle=False)

    # Compilation occurs here, before any timed section.
    backends = {
        name: OpenVINOFullGrid(
            path, args.threads
        )
        for name, path in models.items()
    }
    totals = {name: {"error": 0.0, "power": 0.0} for name in backends}
    example = None
    for inputs, targets in loader:
        inputs_np = np.ascontiguousarray(inputs.numpy(), dtype=np.float32)
        targets_np = np.asarray(targets.numpy(), dtype=np.float32)
        if example is None:
            example = inputs_np
        power = float(np.square(targets_np, dtype=np.float64).sum())
        for name, backend in backends.items():
            prediction = backend(inputs_np)
            totals[name]["error"] += float(
                np.square(prediction - targets_np, dtype=np.float64).sum()
            )
            totals[name]["power"] += power
    if example is None:
        raise ValueError("Test dataset is empty.")

    latency_input = np.ascontiguousarray(example[:1])
    repeats = math.ceil(args.throughput_batch_size / len(example))
    throughput_input = np.ascontiguousarray(
        np.concatenate([example] * repeats)[: args.throughput_batch_size]
    )
    results = {}
    for name, backend in backends.items():
        latency, _ = timed_runs(backend, latency_input, args.warmup, args.latency_runs)
        batch_times, elapsed = timed_runs(
            backend, throughput_input, args.warmup, args.throughput_runs
        )
        nmse = totals[name]["error"] / max(totals[name]["power"], 1e-12)
        results[name] = {
            "nmse": nmse,
            "nmse_db": 10 * math.log10(max(nmse, 1e-12)),
            "inference_time_batch1_ms": {
                "mean": statistics.fmean(latency),
                "p50": percentile(latency, 50),
                "p95": percentile(latency, 95),
            },
            "throughput_batch_size": args.throughput_batch_size,
            "batches_per_second": args.throughput_runs / elapsed,
            "samples_per_second": (
                args.throughput_runs * args.throughput_batch_size / elapsed
            ),
            "throughput_mean_batch_time_ms": statistics.fmean(batch_times),
            "onnx": str(models[name].resolve()),
            "onnx_bytes": models[name].stat().st_size,
        }

    baseline_name = next(iter(results))
    baseline = results[baseline_name]
    comparisons = {}
    for name, candidate in list(results.items())[1:]:
        comparisons[f"{name}_vs_{baseline_name}"] = {
            "nmse_db_change": candidate["nmse_db"] - baseline["nmse_db"],
            "latency_speedup": (
                baseline["inference_time_batch1_ms"]["p50"]
                / candidate["inference_time_batch1_ms"]["p50"]
            ),
            "throughput_speedup": (
                candidate["batches_per_second"] / baseline["batches_per_second"]
            ),
        }
    report = {
        "metrics": results,
        "baseline": baseline_name,
        "comparisons": comparisons,
        "protocol": {
            "samples": count,
            "test_files": [str(path.resolve()) for path in paths],
            "timing_scope": (
                "warmed OpenVINO inference only; excludes ONNX creation, model "
                "loading/compilation, and dataset I/O"
            ),
            "accuracy_batch_size": args.accuracy_batch_size,
            "throughput_batch_size": args.throughput_batch_size,
            "warmup": args.warmup,
            "latency_runs": args.latency_runs,
            "throughput_runs": args.throughput_runs,
            "threads": args.threads,
            "streams": 1,
            "inference": "single-call dynamic full-1200",
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "openvino": ov.__version__,
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, allow_nan=False)
    args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    print(f"Saved: {args.report}")


if __name__ == "__main__":
    main(parse_args())
