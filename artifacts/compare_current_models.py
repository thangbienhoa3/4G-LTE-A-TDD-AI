"""Audit current teacher/student checkpoints and existing ONNX on the test shard.

Runs CPU FP32 with identical batches, both checkpoint-native windowed inference
and direct full-band inference. No model is exported or overwritten.
"""

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmarks.compare_torch_onnx_fp32 import OnnxSubbandBackend
from data.channel_data import SISOChannelDataset
from estimation.channel_model import sample_nmse
from estimation.channel_ops import build_model_from_checkpoint, checkpoint_window
from estimation.subband import predict_subbands


def fingerprint(path):
    """Identify the exact artifact measured by this audit."""
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    """Write accuracy and output-drift evidence for both inference policies."""
    torch.set_num_threads(1)
    models, checkpoints, specs = {}, {}, {}
    report = {"artifacts": {}, "protocol": {"precision": "FP32", "threads": 1,
              "batch_size": 32, "torch": torch.__version__, "onnxruntime": ort.__version__}}
    for name in ("best", "best_student"):
        path = ROOT / "artifacts/models" / (name + ".pt")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model, spec = build_model_from_checkpoint(checkpoint)
        models[name], checkpoints[name], specs[name] = model.eval(), checkpoint, spec
        report["artifacts"][name] = {
            **fingerprint(path), "parameters": sum(p.numel() for p in model.parameters()),
            "config": checkpoint["config"], "feature_spec": spec.to_dict(),
            "best_validation_nmse": checkpoint["best_nmse"],
            "teacher": checkpoint.get("teacher")}
    assert specs["best"].fingerprint == specs["best_student"].fingerprint
    report["teacher_hash_matches"] = (
        checkpoints["best_student"]["teacher"]["sha256"] == report["artifacts"]["best"]["sha256"])
    path = ROOT / "artifacts/models/best_student.onnx"
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    report["artifacts"]["onnx"] = {
        **fingerprint(path), "operators": dict(Counter(n.op_type for n in graph.graph.node)),
        "opset": graph.opset_import[0].version,
        "inputs": [{"name": i.name, "shape": i.shape, "dtype": i.type} for i in session.get_inputs()],
        "outputs": [{"name": i.name, "shape": i.shape, "dtype": i.type} for i in session.get_outputs()],
        "initializer_dtypes": dict(Counter(onnx.TensorProto.DataType.Name(i.data_type) for i in graph.graph.initializer))}
    dataset_path = ROOT / "data/siso_h5/test_part0001.h5"
    dataset = SISOChannelDataset(dataset_path, specs["best"])
    assert dataset.split == "test"
    report["protocol"].update(test_file=str(dataset_path), samples=len(dataset))
    report["results"] = {}
    for policy in ("checkpoint_window", "direct_full_band"):
        windows = {name: checkpoint_window(c["config"]) if policy == "checkpoint_window" else (0, 0)
                   for name, c in checkpoints.items()}
        onnx_predict = OnnxSubbandBackend(session, *windows["best_student"])
        totals = Counter()
        bins = {}
        elements = 0
        with torch.inference_mode():
            for inputs, target in DataLoader(dataset, batch_size=32, shuffle=False):
                outputs = {name: predict_subbands(model, inputs, *windows[name])
                           for name, model in models.items()}
                outputs["onnx"] = onnx_predict(inputs)
                outputs["linear_ls"] = models["best"].baseline(inputs)
                assert all(out.shape == target.shape and torch.isfinite(out).all() for out in outputs.values())
                nmse = {name: sample_nmse(out, target) for name, out in outputs.items()}
                for name, values in nmse.items():
                    totals[name] += values.double().sum().item()
                delta = (outputs["onnx"] - outputs["best_student"]).double()
                totals["abs"] += delta.abs().sum().item()
                totals["square"] += delta.square().sum().item()
                totals["reference_square"] += outputs["best_student"].double().square().sum().item()
                totals["max_abs"] = max(totals["max_abs"], delta.abs().max().item())
                elements += delta.numel()
                snrs = inputs[:, specs["best"].index("snr_norm"), 0, 0] * 35 - 5
                for low, high in ((-5, 0), (0, 5), (5, 10), (10, 15), (15, 20), (20, 31)):
                    mask = (snrs >= low) & (snrs < high)
                    entry = bins.setdefault(f"{low}:{high}", Counter())
                    entry["samples"] += mask.sum().item()
                    for name, values in nmse.items():
                        entry[name] += values[mask].double().sum().item()
        result = {name: {"nmse": totals[name] / len(dataset),
                        "nmse_db": 10 * math.log10(totals[name] / len(dataset))}
                  for name in outputs}
        result["student_minus_teacher_db"] = result["best_student"]["nmse_db"] - result["best"]["nmse_db"]
        result["onnx_minus_student_db"] = result["onnx"]["nmse_db"] - result["best_student"]["nmse_db"]
        result["output_drift"] = {"mae": totals["abs"] / elements,
                                  "rmse": math.sqrt(totals["square"] / elements),
                                  "max_abs": totals["max_abs"],
                                  "relative_l2": math.sqrt(totals["square"] / totals["reference_square"])}
        result["snr_bins"] = {key: {"samples": entry["samples"], **{
            name + "_nmse_db": 10 * math.log10(entry[name] / entry["samples"])
            for name in outputs}} for key, entry in bins.items() if entry["samples"]}
        result["input_shape"] = list(inputs.shape)
        result["output_shape"] = list(target.shape)
        report["results"][policy] = result
        print(policy, json.dumps(result), flush=True)
    output = ROOT / "artifacts/results/current_teacher_student_onnx_parity.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
