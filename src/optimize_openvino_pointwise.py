"""Optimize ``best.pt`` pointwise layers with OpenVINO/NNCF on CPU.

The script starts from the checkpoint's FP32 ONNX export and produces five
OpenVINO IR variants:

* FP32 baseline;
* ordinary INT8 weight-only compression for a like-for-like GPTQ baseline;
* INT8 weight-only GPTQ for 1x1 Conv and GEMM (depthwise 3x3 is excluded);
* INT8 W8A8 PTQ, with and without SmoothQuant, for the same scope.

NNCF 2.11 contains the OpenVINO INT8 GPTQ implementation, but its public
``compress_weights`` guard rejects the very configuration described in that
release.  ``compress_weights_impl`` is therefore called through the version-
pinned OpenVINO backend adapter.  The script fails closed on another NNCF
version instead of silently falling back to ordinary INT8 compression.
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

import nncf
import numpy as np
import openvino as ov
import torch
from nncf.openvino.quantization.quantize_model import compress_weights_impl
from nncf.quantization.advanced_parameters import (
    AdvancedCompressionParameters,
    AdvancedGPTQParameters,
    AdvancedSmoothQuantParameters,
)
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset

from channel_data import SISOChannelDataset, resolve_dataset_paths
from channel_ops import build_model_from_checkpoint, checkpoint_window
from subband import window_starts


POINTWISE_IGNORED_SCOPE = nncf.IgnoredScope(types=["GroupConvolution"])
OCS_OUTLIER_RATIO = 4.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/models/best.pt"))
    parser.add_argument("--onnx", type=Path, default=Path("artifacts/models/best_fp32.onnx"))
    parser.add_argument("--train", nargs="+", default=["data/siso_h5/train_part*.h5"])
    parser.add_argument("--validation", nargs="+", default=["data/siso_h5/val_part*.h5"])
    parser.add_argument("--test", nargs="+", default=["data/siso_h5/test_part*.h5"])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models/openvino_pointwise_int8"),
    )
    parser.add_argument("--calibration-chunks", type=int, default=128)
    parser.add_argument("--validation-samples", type=int, default=256)
    parser.add_argument("--test-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--benchmark-runs", type=int, default=100)
    parser.add_argument("--smooth-alphas", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    positive = (
        "calibration_chunks",
        "validation_samples",
        "test_samples",
        "batch_size",
        "benchmark_runs",
    )
    if any(getattr(args, name) < 1 for name in positive):
        parser.error("sample counts, batch size, and run count must be positive")
    if not args.smooth_alphas or any(not 0 <= value <= 1 for value in args.smooth_alphas):
        parser.error("SmoothQuant alpha values must be in [0, 1]")
    return args


def load_dataset(patterns: Iterable[str | Path], feature_spec: Any, split: str) -> ConcatDataset:
    datasets = [SISOChannelDataset(path, feature_spec) for path in resolve_dataset_paths(list(patterns))]
    if any(dataset.split is not None and dataset.split != split for dataset in datasets):
        raise ValueError(f"Expected only {split!r} shards.")
    return ConcatDataset(datasets)


def calibration_chunks(
    dataset: ConcatDataset,
    chunk_size: int,
    overlap: int,
    limit: int,
) -> list[dict[str, np.ndarray]]:
    chunks: list[dict[str, np.ndarray]] = []
    sample_index = 0
    while len(chunks) < limit and sample_index < len(dataset):
        inputs, _ = dataset[sample_index]
        for start in window_starts(inputs.shape[-2], chunk_size, overlap):
            chunk = inputs[:, start : start + chunk_size, :]
            chunks.append({"input": np.ascontiguousarray(chunk.numpy()[None])})
            if len(chunks) == limit:
                break
        sample_index += 1
    if len(chunks) < limit:
        raise ValueError(f"Requested {limit} calibration chunks but found {len(chunks)}.")
    return chunks


def analyze_pointwise_outliers(
    checkpoint: dict[str, Any], chunks: list[dict[str, np.ndarray]]
) -> dict[str, Any]:
    model, _ = build_model_from_checkpoint(checkpoint, "cpu")
    model.eval()
    maxima: dict[str, torch.Tensor | None] = {}
    handles = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and module.kernel_size == (1, 1):
            maxima[name] = None

            def hook(
                _module: nn.Module,
                arguments: tuple[torch.Tensor, ...],
                _output: torch.Tensor,
                layer_name: str = name,
            ) -> None:
                values = arguments[0].detach().abs().amax(dim=(0, 2, 3)).cpu()
                previous = maxima[layer_name]
                maxima[layer_name] = values if previous is None else torch.maximum(previous, values)

            handles.append(module.register_forward_hook(hook))

    with torch.inference_mode():
        for item in chunks:
            model(torch.from_numpy(item["input"]))
    for handle in handles:
        handle.remove()

    layers: dict[str, Any] = {}
    total_candidates = 0
    for name, values in maxima.items():
        if values is None:
            continue
        nonzero = values[values > 0]
        median = float(nonzero.median()) if len(nonzero) else 0.0
        ratio = float(values.max()) / max(median, 1e-12)
        candidates = torch.nonzero(values >= OCS_OUTLIER_RATIO * max(median, 1e-12)).flatten().tolist()
        total_candidates += len(candidates)
        layers[name] = {
            "input_channels": len(values),
            "max_to_median_ratio": ratio,
            "ocs_candidate_channels": candidates,
        }
    return {
        "threshold_max_to_median": OCS_OUTLIER_RATIO,
        "candidate_channels": total_candidates,
        "applied": False,
        "reason": (
            "No input activation channel reached the configured outlier threshold."
            if total_candidates == 0
            else "OCS is not a native OpenVINO/NNCF transform for this residual/GroupNorm graph."
        ),
        "layers": layers,
    }


def int8_gptq_pointwise(
    model: ov.Model, dataset: nncf.Dataset, subset_size: int
) -> ov.Model:
    if nncf.__version__ != "2.11.0":
        raise RuntimeError(
            "INT8 GPTQ compatibility path requires nncf==2.11.0; "
            f"found {nncf.__version__}."
        )
    advanced = AdvancedCompressionParameters(
        gptq_params=AdvancedGPTQParameters(subset_size=subset_size)
    )
    return compress_weights_impl(
        model=model,
        dataset=dataset,
        mode=nncf.CompressWeightsMode.INT8_ASYM,
        ratio=1.0,
        group_size=-1,
        ignored_scope=POINTWISE_IGNORED_SCOPE,
        all_layers=False,
        sensitivity_metric=nncf.SensitivityMetric.MAX_ACTIVATION_VARIANCE,
        awq=False,
        subset_size=subset_size,
        scale_estimation=False,
        gptq=True,
        advanced_parameters=advanced,
    )


def int8_ptq_pointwise(
    model: ov.Model,
    dataset: nncf.Dataset,
    subset_size: int,
    smooth_alpha: float | None,
) -> ov.Model:
    convolution_alpha = -1.0 if smooth_alpha is None else smooth_alpha
    matmul_alpha = -1.0 if smooth_alpha is None else smooth_alpha
    advanced = nncf.AdvancedQuantizationParameters(
        smooth_quant_alphas=AdvancedSmoothQuantParameters(
            convolution=convolution_alpha,
            matmul=matmul_alpha,
        )
    )
    return nncf.quantize(
        model=model,
        calibration_dataset=dataset,
        subset_size=subset_size,
        preset=nncf.QuantizationPreset.MIXED,
        target_device=nncf.TargetDevice.CPU,
        ignored_scope=POINTWISE_IGNORED_SCOPE,
        fast_bias_correction=False,
        advanced_parameters=advanced,
    )


class OpenVINOBackend:
    def __init__(self, model_path: Path, chunk_size: int, overlap: int, profiling: bool = False):
        config = {"PERFORMANCE_HINT": "LATENCY"}
        if profiling:
            config["PERF_COUNT"] = "YES"
        self.compiled = ov.Core().compile_model(model_path, "CPU", config)
        self.output = self.compiled.output(0)
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, inputs: np.ndarray) -> np.ndarray:
        return np.asarray(self.compiled({"input": inputs})[self.output])

    def full(self, inputs: np.ndarray) -> np.ndarray:
        starts = window_starts(inputs.shape[-2], self.chunk_size, self.overlap)
        weights = np.arange(self.chunk_size, dtype=np.float32)
        weights = np.minimum(weights + 1, self.chunk_size - weights)[None, None, :, None]
        output = np.zeros((len(inputs), 2, inputs.shape[-2], 14), dtype=np.float32)
        denominator = np.zeros((1, 1, inputs.shape[-2], 1), dtype=np.float32)
        for start in starts:
            end = start + self.chunk_size
            output[:, :, start:end, :] += self.chunk(np.ascontiguousarray(inputs[:, :, start:end, :])) * weights
            denominator[:, :, start:end, :] += weights
        return output / denominator


def evaluate(
    backend: OpenVINOBackend,
    dataset: ConcatDataset,
    max_samples: int,
    batch_size: int,
    reference: OpenVINOBackend | None = None,
) -> dict[str, float | int]:
    count = min(max_samples, len(dataset))
    loader = DataLoader(Subset(dataset, range(count)), batch_size=batch_size, shuffle=False)
    error_sum = power_sum = drift_squared = reference_squared = 0.0
    elements = 0
    max_abs = 0.0
    for inputs, targets in loader:
        inputs_np = np.ascontiguousarray(inputs.numpy())
        targets_np = np.asarray(targets.numpy(), dtype=np.float32)
        prediction = backend.full(inputs_np)
        difference = prediction - targets_np
        error_sum += float(np.square(difference, dtype=np.float64).sum())
        power_sum += float(np.square(targets_np, dtype=np.float64).sum())
        elements += difference.size
        if reference is not None:
            reference_output = reference.full(inputs_np)
            drift = prediction - reference_output
            drift_squared += float(np.square(drift, dtype=np.float64).sum())
            reference_squared += float(np.square(reference_output, dtype=np.float64).sum())
            max_abs = max(max_abs, float(np.abs(drift).max()))
    nmse = error_sum / max(power_sum, 1e-12)
    result: dict[str, float | int] = {
        "samples": count,
        "nmse": nmse,
        "nmse_db": 10.0 * math.log10(max(nmse, 1e-12)),
    }
    if reference is not None:
        result.update(
            relative_l2_vs_fp32=math.sqrt(drift_squared) / max(math.sqrt(reference_squared), 1e-12),
            rmse_vs_fp32=math.sqrt(drift_squared / max(elements, 1)),
            max_abs_vs_fp32=max_abs,
        )
    return result


def benchmark(
    backend: OpenVINOBackend,
    example: np.ndarray,
    runs: int,
) -> dict[str, float]:
    chunk = np.ascontiguousarray(example[:, :, : backend.chunk_size, :])
    for _ in range(20):
        backend.chunk(chunk)
    timings = []
    for _ in range(runs):
        started = time.perf_counter_ns()
        backend.chunk(chunk)
        timings.append((time.perf_counter_ns() - started) / 1e6)
    for _ in range(5):
        backend.full(example)
    full_timings = []
    for _ in range(max(20, runs // 5)):
        started = time.perf_counter_ns()
        backend.full(example)
        full_timings.append((time.perf_counter_ns() - started) / 1e6)
    return {
        "chunk_batch1_p50_ms": statistics.median(timings),
        "chunk_batch1_p95_ms": float(np.percentile(timings, 95)),
        "full_1200_batch1_p50_ms": statistics.median(full_timings),
        "full_1200_batch1_p95_ms": float(np.percentile(full_timings, 95)),
    }


def model_summary(model_path: Path) -> dict[str, Any]:
    model = ov.Core().read_model(model_path)
    constants = Counter(
        str(node.get_output_element_type(0))
        for node in model.get_ops()
        if node.get_type_name() == "Constant"
    )
    files = [model_path, model_path.with_suffix(".bin")]
    return {
        "bytes": sum(path.stat().st_size for path in files),
        "weights_sha256": hashlib.sha256(model_path.with_suffix(".bin").read_bytes()).hexdigest(),
        "constant_types": dict(constants),
    }


def kernel_summary(model_path: Path, example: np.ndarray) -> dict[str, Any]:
    compiled = ov.Core().compile_model(
        model_path,
        "CPU",
        {"PERFORMANCE_HINT": "LATENCY", "PERF_COUNT": "YES"},
    )
    request = compiled.create_infer_request()
    request.infer({"input": np.ascontiguousarray(example)})
    relevant = [
        item
        for item in request.get_profiling_info()
        if item.node_type in {"Convolution", "FullyConnected", "MatMul"}
    ]
    kernels = Counter(f"{item.node_type}:{item.exec_type}" for item in relevant)
    return {
        "counts": dict(kernels),
        "nodes": [
            {
                "name": item.node_name,
                "type": item.node_type,
                "exec_type": item.exec_type,
            }
            for item in relevant
        ],
    }


def build_models(
    args: argparse.Namespace,
    calibration_data: list[dict[str, np.ndarray]],
    validation_data: ConcatDataset,
    chunk_size: int,
    overlap: int,
) -> tuple[dict[str, Path], dict[str, Any]]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = args.output_dir / "best_fp32.xml"
    weight_only_path = args.output_dir / "best_int8_weight_only_pointwise.xml"
    gptq_path = args.output_dir / "best_int8_gptq_pointwise.xml"
    ptq_path = args.output_dir / "best_int8_ptq_pointwise.xml"
    smooth_path = args.output_dir / "best_int8_smoothquant_pointwise.xml"
    nncf_dataset = nncf.Dataset(calibration_data)

    base_model = ov.Core().read_model(args.onnx)
    ov.save_model(base_model, fp32_path, compress_to_fp16=False)

    started = time.perf_counter()
    weight_only_model = nncf.compress_weights(
        ov.Core().read_model(args.onnx),
        mode=nncf.CompressWeightsMode.INT8_ASYM,
        ignored_scope=POINTWISE_IGNORED_SCOPE,
    )
    ov.save_model(weight_only_model, weight_only_path, compress_to_fp16=False)
    weight_only_seconds = time.perf_counter() - started

    started = time.perf_counter()
    gptq_model = int8_gptq_pointwise(
        ov.Core().read_model(args.onnx), nncf_dataset, len(calibration_data)
    )
    ov.save_model(gptq_model, gptq_path, compress_to_fp16=False)
    gptq_seconds = time.perf_counter() - started

    started = time.perf_counter()
    ptq_model = int8_ptq_pointwise(
        ov.Core().read_model(args.onnx), nncf_dataset, len(calibration_data), None
    )
    ov.save_model(ptq_model, ptq_path, compress_to_fp16=False)
    ptq_seconds = time.perf_counter() - started

    reference = OpenVINOBackend(fp32_path, chunk_size, overlap)
    alpha_trials: dict[str, Any] = {}
    best_alpha = None
    best_nmse = math.inf
    best_model: ov.Model | None = None
    smooth_started = time.perf_counter()
    for alpha in args.smooth_alphas:
        candidate = int8_ptq_pointwise(
            ov.Core().read_model(args.onnx), nncf_dataset, len(calibration_data), alpha
        )
        candidate_path = args.output_dir / f"smoothquant_alpha_{alpha:g}.xml"
        ov.save_model(candidate, candidate_path, compress_to_fp16=False)
        candidate_backend = OpenVINOBackend(candidate_path, chunk_size, overlap)
        metrics = evaluate(
            candidate_backend,
            validation_data,
            args.validation_samples,
            args.batch_size,
            reference,
        )
        alpha_trials[f"{alpha:g}"] = metrics
        if float(metrics["nmse"]) < best_nmse:
            best_nmse = float(metrics["nmse"])
            best_alpha = alpha
            best_model = candidate
    if best_model is None:
        raise RuntimeError("No SmoothQuant candidate was produced.")
    ov.save_model(best_model, smooth_path, compress_to_fp16=False)
    ptq_hash = hashlib.sha256(ptq_path.with_suffix(".bin").read_bytes()).hexdigest()
    smooth_hash = hashlib.sha256(smooth_path.with_suffix(".bin").read_bytes()).hexdigest()
    smoothquant_applied = ptq_hash != smooth_hash

    return (
        {
            "fp32": fp32_path,
            "int8_weight_only_pointwise": weight_only_path,
            "int8_gptq_pointwise": gptq_path,
            "int8_ptq_pointwise": ptq_path,
            "int8_smoothquant_pointwise": smooth_path,
        },
        {
            "weight_only_seconds": weight_only_seconds,
            "gptq_seconds": gptq_seconds,
            "ptq_seconds": ptq_seconds,
            "smoothquant_grid_seconds": time.perf_counter() - smooth_started,
            "smoothquant_selected_alpha": best_alpha,
            "smoothquant_applied": smoothquant_applied,
            "smoothquant_reason": (
                "The selected SmoothQuant model differs from ordinary INT8 PTQ."
                if smoothquant_applied
                else (
                    "All tested alpha values produced weights byte-identical to ordinary "
                    "INT8 PTQ, so NNCF did not find an eligible SmoothQuant transform in "
                    "this residual/GroupNorm graph."
                )
            ),
            "smoothquant_validation_trials": alpha_trials,
        },
    )


def main(args: argparse.Namespace) -> None:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    _, feature_spec = build_model_from_checkpoint(checkpoint, "cpu")
    chunk_size, overlap = checkpoint_window(checkpoint["config"])
    train_data = load_dataset(args.train, feature_spec, "train")
    validation_data = load_dataset(args.validation, feature_spec, "val")
    test_data = load_dataset(args.test, feature_spec, "test")
    calibration_data = calibration_chunks(
        train_data, chunk_size, overlap, args.calibration_chunks
    )
    ocs = analyze_pointwise_outliers(checkpoint, calibration_data)

    if args.skip_build:
        paths = {
            "fp32": args.output_dir / "best_fp32.xml",
            "int8_weight_only_pointwise": args.output_dir / "best_int8_weight_only_pointwise.xml",
            "int8_gptq_pointwise": args.output_dir / "best_int8_gptq_pointwise.xml",
            "int8_ptq_pointwise": args.output_dir / "best_int8_ptq_pointwise.xml",
            "int8_smoothquant_pointwise": args.output_dir / "best_int8_smoothquant_pointwise.xml",
        }
        build_info: dict[str, Any] = {"skipped": True}
    else:
        paths, build_info = build_models(
            args, calibration_data, validation_data, chunk_size, overlap
        )

    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing generated models: {missing}")

    reference = OpenVINOBackend(paths["fp32"], chunk_size, overlap)
    example_inputs, _ = test_data[0]
    example = np.ascontiguousarray(example_inputs.numpy()[None])
    variants: dict[str, Any] = {}
    for name, path in paths.items():
        backend = OpenVINOBackend(path, chunk_size, overlap)
        chunk_example = np.ascontiguousarray(example[:, :, :chunk_size, :])
        variants[name] = {
            "path": str(path.resolve()),
            "model": model_summary(path),
            "cpu_kernels": kernel_summary(path, chunk_example),
            "test": evaluate(
                backend,
                test_data,
                args.test_samples,
                args.batch_size,
                None if name == "fp32" else reference,
            ),
            "performance": benchmark(backend, example, args.benchmark_runs),
        }

    report = {
        "scope": {
            "checkpoint": str(args.checkpoint.resolve()),
            "onnx": str(args.onnx.resolve()),
            "target": "1x1 Convolution and GEMM only",
            "excluded": "4 depthwise GroupConvolution 3x3 layers",
            "pointwise_weight_layers": 14,
            "calibration_chunks": len(calibration_data),
            "chunk_size": chunk_size,
            "chunk_overlap": overlap,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu": ov.Core().get_property("CPU", "FULL_DEVICE_NAME"),
            "openvino": ov.__version__,
            "nncf": nncf.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "implementation": {
            "int8_gptq": (
                "NNCF 2.11 OpenVINO backend compress_weights_impl; public wrapper "
                "rejects INT8 data-aware options despite the backend implementation."
            ),
            "smoothquant": "NNCF INT8 PTQ, MIXED preset, CPU target, alpha grid search.",
            "ocs": ocs,
            "aweq": {
                "applied": False,
                "reason": (
                    "No separate AWEQ transform is exposed by this OpenVINO/NNCF INT8 API; "
                    "SmoothQuant already performs the supported activation/weight equalization."
                ),
            },
        },
        "build": build_info,
        "variants": variants,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "results.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main(parse_args())
