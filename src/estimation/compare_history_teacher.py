"""Evaluate the existing teacher/student ONNX and waveform-fine-tuned V3.

No training or checkpoint selection. Score the same declared 25-PRB test
trajectories; benchmark FP32 ONNX CPU batch-one latency with one ORT thread.
"""

from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from data.legacy_history_adapter import inspect_shard, load_waveform_split
from estimation.channel_ops import build_model_from_checkpoint
from estimation.experiment_srs_history import cpu_session, nmse, paired_interval, run_history, sha256
from estimation.history_channel_model import load_history_checkpoint


def conv_linear_macs(model: nn.Module, args: tuple[torch.Tensor, ...]) -> int:
    """Count dense Conv2d/Linear multiply-accumulates for the actual forward.

    Batch=Rx=1. Excludes normalization, activations, pooling, elementwise ops,
    preprocessing and memory traffic; one MAC is conventionally two FLOPs.
    """
    counts, handles = [], []

    def record(module, inputs, output):
        weight_per_output = module.weight[0].numel()
        counts.append(output.numel() * weight_per_output)

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            handles.append(module.register_forward_hook(record))
    try:
        with torch.inference_mode():
            model(*args)
    finally:
        for handle in handles:
            handle.remove()
    return sum(counts)


def interleaved_latency(sessions: dict, feeds: dict, runs: int = 200) -> dict:
    """Warm all sessions, then rotate order to reduce timing-order bias."""
    keys = list(sessions)
    samples = {name: [] for name in keys}
    for _ in range(20):
        for name in keys:
            sessions[name].run(None, feeds[name])
    for iteration in range(runs):
        offset = iteration % len(keys)
        for name in keys[offset:] + keys[:offset]:
            start = time.perf_counter_ns()
            sessions[name].run(None, feeds[name])
            samples[name].append((time.perf_counter_ns() - start) / 1000)
    return {name: {"p50_us": float(np.median(values)),
                   "p95_us": float(np.percentile(values, 95)), "runs": runs}
            for name, values in samples.items()}


def summarize(errors: torch.Tensor) -> dict:
    mean = float(errors.mean())
    return {"mean_nmse": mean, "nmse_db_of_mean": float(10 * np.log10(max(mean, 1e-12))),
            "samples": len(errors)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=Path("artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"))
    parser.add_argument("--v3-dir", type=Path, default=Path("artifacts/results/dmrs_srs_v3/waveform_t4_20261018"))
    parser.add_argument("--teacher-onnx", type=Path, default=Path("artifacts/models/openvino_comparison/best.onnx"))
    parser.add_argument("--teacher-checkpoint", type=Path, default=Path("artifacts/models/best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/results/dmrs_srs_v3/teacher_comparison_20261018"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (args.output_dir / "report.json").exists() and not args.overwrite:
        parser.error("Output already exists; use a new directory to preserve evidence.")
    torch.set_num_threads(2)
    torch.manual_seed(20261018)
    data = load_waveform_split([args.test], "test")
    if data.inputs.dmrs.shape[-1] != 300:
        raise ValueError("This comparison is scoped to the 25-PRB holdout.")
    teacher, spec = build_model_from_checkpoint(torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=True))
    student, student_spec = build_model_from_checkpoint(torch.load("artifacts/models/best_student.pt", map_location="cpu", weights_only=True))
    if spec.contract != "lte_h5_v2" or spec != student_spec:
        raise ValueError("Teacher/student input contracts differ.")
    models = {"best_onnx": teacher.eval(), "best_student_onnx": student.eval(),
              "v3_trained": load_history_checkpoint(args.v3_dir / "history_student.pt")}
    paths = {"best_onnx": args.teacher_onnx, "best_student_onnx": Path("artifacts/models/best_student.onnx"),
             "v3_trained": args.v3_dir / "history_student.onnx"}
    sessions = {name: cpu_session(path) for name, path in paths.items()}
    results = {name: [] for name in [*sessions, "v3_no_srs", "best_onnx_no_srs"]}
    drift = {name: 0. for name in sessions}
    with torch.inference_mode():
        for start in range(0, len(data.target), 64):
            stop = start + 64
            legacy = data.legacy[start:stop].contiguous()
            inputs = tuple(v[start:stop] for v in data.inputs.model_args())
            target = data.target[start:stop]
            for name in ("best_onnx", "best_student_onnx"):
                out = torch.from_numpy(sessions[name].run(None, {"input": legacy.numpy()})[0])
                if start == 0:
                    drift[name] = float((models[name](legacy) - out).abs().max())
                prediction = out[:, None] / data.inputs.scale[start:stop, :, None]
                results[name].append(nmse(prediction, target))
            out = run_history(sessions["v3_trained"], inputs)
            if start == 0:
                drift["v3_trained"] = float((models["v3_trained"](*inputs) - out).abs().max())
            results["v3_trained"].append(nmse(out, target))
            latest = inputs[1].clone()
            latest.zero_()  # Missing associated SRS must leave DMRS unchanged.
            results["v3_no_srs"].append(nmse(run_history(sessions["v3_trained"], (inputs[0], latest, inputs[2])), target))
            no_srs_legacy = legacy.clone()
            no_srs_legacy[:, 2:4] = 0
            no_srs_legacy[:, 6] = 0
            teacher_missing = torch.from_numpy(sessions["best_onnx"].run(None, {"input": no_srs_legacy.numpy()})[0])[:, None]
            teacher_missing /= data.inputs.scale[start:stop, :, None]
            results["best_onnx_no_srs"].append(nmse(teacher_missing, target))
    if max(drift.values()) > 1e-5:
        raise ValueError(f"ONNX/checkpoint parity failed: {drift}")
    errors = {name: torch.cat(values) for name, values in results.items()}
    # Reproducing prior held-out scores detects scale/history/ordering mistakes.
    saved = np.load(args.v3_dir / "primary_errors.npz", allow_pickle=False)
    for name in ("best_student_onnx", "v3_trained", "v3_no_srs"):
        np.testing.assert_allclose(errors[name].numpy(), saved[name], rtol=1e-5, atol=1e-6)
    example = tuple(v[:1].contiguous() for v in data.inputs.model_args())
    feeds = {"best_onnx": {"input": data.legacy[:1].contiguous().numpy()},
             "best_student_onnx": {"input": data.legacy[:1].contiguous().numpy()},
             "v3_trained": {key: value.numpy() for key, value in zip(("dmrs", "srs", "doppler"), example)}}
    complexity = {name: {"trainable_parameters": sum(p.numel() for p in model.parameters()),
                         "conv_linear_macs_K300": conv_linear_macs(model, example if name == "v3_trained" else (data.legacy[:1],)),
                         "onnx_bytes": paths[name].stat().st_size} for name, model in models.items()}
    latency = interleaved_latency(sessions, feeds)
    metadata = inspect_shard(args.test, "test")["metadata"]
    groups = {}
    for field in ("profile_id", "doppler_hz"):
        for value in np.unique(metadata[field]):
            mask = torch.from_numpy(metadata[field] == value)
            groups[f"{field}={float(value):g}"] = {name: summarize(v[mask]) for name, v in errors.items()}
    comparisons = {}
    for name in ("v3_trained", "v3_no_srs", "best_student_onnx"):
        reference = "best_onnx_no_srs" if name == "v3_no_srs" else "best_onnx"
        delta = errors[name] - errors[reference]
        comparisons[name] = {"delta_mean_nmse_vs_teacher": float(delta.mean()),
                             "teacher_reference": reference,
                             "delta_nmse_db_vs_teacher": summarize(errors[name])["nmse_db_of_mean"] - summarize(errors[reference])["nmse_db_of_mean"],
                             "paired_seed_bootstrap_ci95": paired_interval(delta, data.trajectory_ids)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "errors.npz", **{name: v.numpy() for name, v in errors.items()}, trajectory_id=data.trajectory_ids)
    report = {"environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                              "onnxruntime": ort.__version__, "platform": platform.platform(),
                              "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                              "provider": "CPUExecutionProvider", "ORT_intra_inter_threads": 1,
                              "precision": "FP32", "latency_batch": 1, "K": 300},
              "test_provenance": data.provenance, "independent_test_seeds": len(set(data.trajectory_ids)),
              "test_sha256": sha256(args.test), "model_sha256": {name: sha256(p) for name, p in paths.items()},
              "teacher_checkpoint_sha256": sha256(args.teacher_checkpoint),
              "source_sha256": sha256(Path(__file__)), "metrics": {name: summarize(v) for name, v in errors.items()},
              "by_group": groups, "versus_teacher": comparisons, "complexity": complexity,
              "latency": latency, "onnx_checkpoint_max_abs_drift_first_batch": drift,
              "limitations": ["Frozen existing teacher versus waveform-fine-tuned V3; not matched training budgets",
                              "V3 has one associated SRS or none; no age/history; missing-SRS ablation included",
                              "Single 25-PRB waveform holdout; oracle noise/Doppler; no BLER or other-bandwidth claim",
                              "CPU latency excludes packing, HDF5, validation and device transfers; MACs omit non-Conv/Linear work",
                              "Pretrained data lineage unverified; no new training or test-based model selection"]}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("metrics", "versus_teacher", "complexity", "latency")}, indent=2))


if __name__ == "__main__":
    main()
