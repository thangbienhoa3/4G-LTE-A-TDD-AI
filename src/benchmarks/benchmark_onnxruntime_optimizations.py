"""Benchmark ONNX models across ONNX Runtime graph optimization levels.

Each model/optimization pair runs in a fresh subprocess so peak RSS and graph
optimizer state do not leak between configurations.  CPU inference uses four
intra-op threads, one inter-op thread, sequential execution, and batch size 1
for latency.  Accuracy is global NMSE over the requested test set.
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
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import psutil


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS = (
    ROOT / "artifacts/models/openvino_comparison/best.onnx",
    ROOT / "artifacts/models/openvino_comparison/best_student.onnx",
)
LEVELS = {
    "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def macs_for_fixed_input(path: Path, shape: tuple[int, ...]) -> int:
    """Count Conv/Gemm/MatMul multiply-accumulates for one fixed-shape input."""
    model = onnx.load(path)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    for dim, value in zip(dims, shape, strict=True):
        dim.ClearField("dim_param")
        dim.dim_value = value
    model = onnx.shape_inference.infer_shapes(model, data_prop=True)
    shapes: dict[str, tuple[int, ...]] = {}
    for item in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
        tensor = item.type.tensor_type
        if tensor.HasField("shape") and all(d.HasField("dim_value") for d in tensor.shape.dim):
            shapes[item.name] = tuple(d.dim_value for d in tensor.shape.dim)
    for item in model.graph.initializer:
        shapes[item.name] = tuple(item.dims)

    total = 0
    for node in model.graph.node:
        if not node.output or node.output[0] not in shapes:
            continue
        output_shape = shapes[node.output[0]]
        if node.op_type == "Conv" and len(node.input) >= 2 and node.input[1] in shapes:
            weight = shapes[node.input[1]]
            group = next((a.i for a in node.attribute if a.name == "group"), 1)
            kernel_macs = math.prod(weight[1:])
            total += math.prod(output_shape) * kernel_macs
        elif node.op_type == "Gemm" and len(node.input) >= 2:
            a, b = shapes.get(node.input[0]), shapes.get(node.input[1])
            if a and b:
                trans_b = next((attr.i for attr in node.attribute if attr.name == "transB"), 0)
                reduction = b[-1] if trans_b else b[-2]
                total += math.prod(output_shape) * reduction
        elif node.op_type == "MatMul" and len(node.input) >= 2:
            a = shapes.get(node.input[0])
            if a:
                total += math.prod(output_shape) * a[-1]
    return int(total)


def worker(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from estimation.channel_contract import NORMALIZED_FEATURE_SPEC
    from data.channel_data import SISOChannelDataset

    model_path = Path(args.worker_model)
    dataset = SISOChannelDataset(args.test, NORMALIZED_FEATURE_SPEC)
    count = min(len(dataset), args.max_samples or len(dataset))
    x0, _ = dataset[0]
    latency_input = np.ascontiguousarray(x0.numpy()[None], dtype=np.float32)

    proc = psutil.Process(os.getpid())
    baseline_rss = proc.memory_info().rss
    peak_rss = baseline_rss
    stop = threading.Event()

    def sample_rss() -> None:
        nonlocal peak_rss
        while not stop.is_set():
            peak_rss = max(peak_rss, proc.memory_info().rss)
            time.sleep(0.001)

    monitor = threading.Thread(target=sample_rss, daemon=True)
    monitor.start()
    options = ort.SessionOptions()
    options.graph_optimization_level = LEVELS[args.worker_level]
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = True
    options.optimized_model_filepath = str(Path(args.optimized_dir) / f"{model_path.stem}_{args.worker_level}.onnx")
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    for _ in range(args.warmup):
        session.run([output_name], {input_name: latency_input})
    timings: list[float] = []
    for _ in range(args.runs):
        started = time.perf_counter_ns()
        session.run([output_name], {input_name: latency_input})
        timings.append((time.perf_counter_ns() - started) / 1e6)

    error = 0.0
    power = 0.0
    for start in range(0, count, args.accuracy_batch_size):
        rows = [dataset[i] for i in range(start, min(start + args.accuracy_batch_size, count))]
        inputs = np.ascontiguousarray(np.stack([x.numpy() for x, _ in rows]), dtype=np.float32)
        targets = np.asarray(np.stack([y.numpy() for _, y in rows]), dtype=np.float32)
        prediction = session.run([output_name], {input_name: inputs})[0]
        error += float(np.square(prediction - targets, dtype=np.float64).sum())
        power += float(np.square(targets, dtype=np.float64).sum())

    peak_rss = max(peak_rss, proc.memory_info().rss)
    stop.set()
    monitor.join()
    nmse = error / max(power, 1e-12)
    result = {
        "optimization": args.worker_level,
        "threads": args.threads,
        "samples": count,
        "nmse": nmse,
        "nmse_db": 10.0 * math.log10(max(nmse, 1e-12)),
        "latency_ms": {
            "mean": statistics.fmean(timings),
            "p50": percentile(timings, 50),
            "p95": percentile(timings, 95),
            "min": min(timings),
        },
        "memory_mb": {
            "baseline_rss": baseline_rss / 2**20,
            "peak_rss": peak_rss / 2**20,
            "peak_delta": (peak_rss - baseline_rss) / 2**20,
        },
        "optimized_model_bytes": Path(options.optimized_model_filepath).stat().st_size,
    }
    print("RESULT_JSON=" + json.dumps(result, separators=(",", ":")))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", type=Path)
    parser.add_argument("--test", type=Path, default=ROOT / "data/siso_h5/test_part0001.h5")
    parser.add_argument("--report", type=Path, default=ROOT / "artifacts/results/onnxruntime_optimization_benchmark.json")
    parser.add_argument("--optimized-dir", type=Path, default=ROOT / "artifacts/models/onnxruntime_optimized")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--accuracy-batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--worker-model")
    parser.add_argument("--worker-level", choices=LEVELS)
    args = parser.parse_args()
    args.model = args.model or list(DEFAULT_MODELS)
    return args


def main(args: argparse.Namespace) -> None:
    if args.worker_model:
        worker(args)
        return
    args.optimized_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for model in args.model:
        if not model.is_file():
            raise FileNotFoundError(model)
        model_results = []
        for level in LEVELS:
            command = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker-model", str(model.resolve()), "--worker-level", level,
                "--test", str(args.test.resolve()), "--optimized-dir", str(args.optimized_dir.resolve()),
                "--threads", str(args.threads), "--warmup", str(args.warmup),
                "--runs", str(args.runs), "--accuracy-batch-size", str(args.accuracy_batch_size),
            ]
            if args.max_samples:
                command += ["--max-samples", str(args.max_samples)]
            completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
            line = next(line for line in completed.stdout.splitlines() if line.startswith("RESULT_JSON="))
            item = json.loads(line.removeprefix("RESULT_JSON="))
            model_results.append(item)
            print(model.stem, level, json.dumps(item, ensure_ascii=False))
        input_shape = (1, 7, 1200, 2)
        results[model.stem] = {
            "source": str(model.resolve()),
            "source_bytes": model.stat().st_size,
            "macs_batch1": macs_for_fixed_input(model, input_shape),
            "input_shape": list(input_shape),
            "variants": model_results,
        }
    report = {
        "protocol": {
            "runtime": "ONNX Runtime CPUExecutionProvider",
            "threads": args.threads,
            "inter_op_threads": 1,
            "execution_mode": "ORT_SEQUENTIAL",
            "latency_batch_size": 1,
            "warmup": args.warmup,
            "timed_runs": args.runs,
            "accuracy_batch_size": args.accuracy_batch_size,
            "test": str(args.test.resolve()),
            "peak_ram_scope": "fresh process: session creation, warmup, latency, and NMSE pass; RSS sampled every 1 ms",
            "mac_definition": "Conv/Gemm/MatMul multiply-accumulates at input shape [1,7,1200,2]",
            "bler": "not available: dataset has channel targets but no coded-bit/transport-block decoder outputs",
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "onnxruntime": ort.__version__,
            "onnx": onnx.__version__,
        },
        "models": results,
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {args.report}")


if __name__ == "__main__":
    main(parse_args())
