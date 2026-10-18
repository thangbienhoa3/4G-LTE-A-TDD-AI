"""Compare SISO checkpoints with OpenVINO on the same data and CPU setup.

The report contains the three primary metrics requested for each checkpoint:
NMSE, batch-one inference time, and throughput in batches/second.  Accuracy and
performance both run the complete 1,200-subcarrier grid in a single dynamic
ONNX/OpenVINO inference. Timings exclude dataset I/O.
"""

from __future__ import annotations

# Support direct script execution as well as package imports.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
from dataclasses import dataclass
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from estimation.channel_contract import NUM_SUBCARRIERS
from data.channel_data import SISOChannelDataset, resolve_dataset_paths
from estimation.channel_ops import build_model_from_checkpoint
from deployment.openvino_onnx_runtime import OpenVinoOnnxRuntime, PtToOnnxConverter


# Change default files only in this block. Relative paths are anchored at the
# repository root, so launching the script from another working directory is safe.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DefaultPaths:
    models: tuple[tuple[str, str], ...] = (
        ("best", "artifacts/models/best.pt"),
        ("best_student", "artifacts/models/best_student.pt"),
    )
    test_patterns: tuple[str, ...] = ("data/siso_h5/test_part*.h5",)
    onnx_dir: str = "artifacts/models/openvino_comparison"
    report: str = "artifacts/results/openvino_best_vs_student.json"


DEFAULT_PATHS = DefaultPaths()


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_pattern(value: str) -> str:
    return str(project_path(value))


def parse_model(value: str) -> tuple[str, Path]:
    """Parse ``LABEL=CHECKPOINT`` supplied on the command line."""

    label, separator, checkpoint = value.partition("=")
    if not separator or not label.strip() or not checkpoint.strip():
        raise argparse.ArgumentTypeError("Model must use LABEL=CHECKPOINT format.")
    label = label.strip()
    if not all(character.isalnum() or character in "-_" for character in label):
        raise argparse.ArgumentTypeError(
            "Model LABEL may contain only letters, numbers, '-' and '_'."
        )
    return label, project_path(checkpoint.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        type=parse_model,
        metavar="LABEL=CHECKPOINT",
        help="Model to compare; repeat for multiple models. Defaults come from DEFAULT_PATHS.",
    )
    parser.add_argument(
        "--test",
        nargs="+",
        type=project_pattern,
        default=[str(project_path(item)) for item in DEFAULT_PATHS.test_patterns],
    )
    parser.add_argument(
        "--output-dir", type=project_path, default=project_path(DEFAULT_PATHS.onnx_dir)
    )
    parser.add_argument(
        "--report", type=project_path, default=project_path(DEFAULT_PATHS.report),
    )
    parser.add_argument("--accuracy-batch-size", type=int, default=32)
    parser.add_argument("--throughput-batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--latency-runs", type=int, default=100)
    parser.add_argument("--throughput-runs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force-export", action="store_true")
    args = parser.parse_args()
    positive = (
        "accuracy_batch_size", "throughput_batch_size", "warmup",
        "latency_runs", "throughput_runs", "threads",
    )
    if any(getattr(args, name) < 1 for name in positive):
        parser.error("Batch sizes, run counts, and --threads must be positive.")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive.")
    if args.model is None:
        args.model = [(label, project_path(path)) for label, path in DEFAULT_PATHS.models]
    labels = [label for label, _ in args.model]
    if len(labels) < 2:
        parser.error("Provide at least two --model entries.")
    if len(labels) != len(set(labels)):
        parser.error("Every model LABEL must be unique.")
    return args


class OpenVINOFullGrid:
    """Run the full LTE grid directly through a dynamic ONNX graph."""

    def __init__(self, model_path: Path, threads: int):
        self.runtime = OpenVinoOnnxRuntime(
            model_path,
            device="CPU",
            config={
                "PERFORMANCE_HINT": "LATENCY",
                "NUM_STREAMS": "1",
                "INFERENCE_NUM_THREADS": str(threads),
            },
        )

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        return self.runtime.infer(inputs)


def export_checkpoint(checkpoint_path: Path, stem: str, output_dir: Path, force: bool):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    _, feature_spec = build_model_from_checkpoint(checkpoint, "cpu")
    onnx_path = output_dir / f"{stem}.onnx"
    ir_path = output_dir / f"{stem}.xml"
    output_dir.mkdir(parents=True, exist_ok=True)
    if force or not onnx_path.exists():
        def load_model(payload):
            loaded_model, loaded_spec = build_model_from_checkpoint(payload, "cpu")
            return loaded_model, len(loaded_spec.features)

        PtToOnnxConverter(load_model).convert(
            checkpoint_path,
            onnx_path,
            (1, len(feature_spec.features), NUM_SUBCARRIERS, 2),
        )
    if force or not ir_path.exists():
        ov.save_model(ov.Core().read_model(onnx_path), ir_path, compress_to_fp16=False)
    return checkpoint, feature_spec, onnx_path, ir_path


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def timed_runs(backend: OpenVINOFullGrid, inputs: np.ndarray, warmup: int, runs: int):
    for _ in range(warmup):
        backend(inputs)
    values = []
    start_all = time.perf_counter()
    for _ in range(runs):
        start = time.perf_counter_ns()
        backend(inputs)
        values.append((time.perf_counter_ns() - start) / 1e6)
    elapsed = time.perf_counter() - start_all
    return values, elapsed


def main(args: argparse.Namespace) -> None:
    variants = dict(args.model)
    exported = {
        name: export_checkpoint(path, name, args.output_dir, args.force_export)
        for name, path in variants.items()
    }
    specs = [item[1].fingerprint for item in exported.values()]
    if len(set(specs)) != 1:
        raise ValueError("Checkpoints use different feature contracts.")

    paths = resolve_dataset_paths(args.test)
    feature_spec = next(iter(exported.values()))[1]
    datasets = [SISOChannelDataset(path, feature_spec) for path in paths]
    if any(ds.split is not None and ds.split != "test" for ds in datasets):
        raise ValueError("Every --test shard must declare split='test'.")
    data: Any = ConcatDataset(datasets)
    count = len(data) if args.max_samples is None else min(args.max_samples, len(data))
    if count != len(data):
        data = Subset(data, range(count))
    loader = DataLoader(data, batch_size=args.accuracy_batch_size, shuffle=False)

    backends = {
        name: OpenVINOFullGrid(item[3], args.threads)
        for name, item in exported.items()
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
        np.concatenate([example] * repeats, axis=0)[: args.throughput_batch_size]
    )
    results: dict[str, Any] = {}
    for name, backend in backends.items():
        latency_ms, _ = timed_runs(
            backend, latency_input, args.warmup, args.latency_runs
        )
        throughput_ms, throughput_elapsed = timed_runs(
            backend, throughput_input, args.warmup, args.throughput_runs
        )
        nmse = totals[name]["error"] / max(totals[name]["power"], 1e-12)
        results[name] = {
            "nmse": nmse,
            "nmse_db": 10.0 * math.log10(max(nmse, 1e-12)),
            "inference_time_batch1_ms": {
                "mean": statistics.fmean(latency_ms),
                "p50": percentile(latency_ms, 50),
                "p95": percentile(latency_ms, 95),
            },
            "throughput_batch_size": args.throughput_batch_size,
            "batches_per_second": args.throughput_runs / throughput_elapsed,
            "samples_per_second": (
                args.throughput_runs * args.throughput_batch_size / throughput_elapsed
            ),
            "throughput_mean_batch_time_ms": statistics.fmean(throughput_ms),
            "checkpoint": str(variants[name].resolve()),
            "checkpoint_bytes": variants[name].stat().st_size,
            "onnx": str(exported[name][2].resolve()),
            "onnx_bytes": exported[name][2].stat().st_size,
            "openvino_ir": str(exported[name][3].resolve()),
            "openvino_ir_bytes": (
                exported[name][3].stat().st_size
                + exported[name][3].with_suffix(".bin").stat().st_size
            ),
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
            "accuracy_batch_size": args.accuracy_batch_size,
            "throughput_batch_size": args.throughput_batch_size,
            "warmup": args.warmup,
            "latency_runs": args.latency_runs,
            "throughput_runs": args.throughput_runs,
            "scope": "Single-call dynamic full-1200 OpenVINO CPU inference; dataset I/O excluded from timing",
            "precision": "FP32 ONNX converted to OpenVINO IR before compilation",
            "streams": 1,
            "threads": args.threads,
            "subcarriers": NUM_SUBCARRIERS,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "openvino": __import__("openvino").__version__,
            "torch": torch.__version__,
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, allow_nan=False)
    args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    print(f"Saved: {args.report}")


if __name__ == "__main__":
    main(parse_args())
