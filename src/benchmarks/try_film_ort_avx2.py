"""Lightweight end-to-end comparison with four native FP32 FiLM custom ops."""
from pathlib import Path
from time import perf_counter, perf_counter_ns, sleep
import hashlib
import json
import sys

import numpy as np
from numpy.core._multiarray_umath import __cpu_features__
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.legacy_history_adapter import load_waveform_split

DEST = ROOT / "artifacts/results/film_avx2_model"
DLL = DEST / "film_avx2.dll"


def options(custom=False):
    """Use one CPU thread without spinning, identical optimization levels."""
    result = ort.SessionOptions()
    result.intra_op_num_threads = result.inter_op_num_threads = 1
    result.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    result.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    result.add_session_config_entry("session.intra_op.allow_spinning", "0")
    result.add_session_config_entry("session.inter_op.allow_spinning", "0")
    if custom:
        result.register_custom_ops_library(str(DLL))
    return result


def fuse(source, destination):
    """Replace only known FiLM Mul/Add pairs, preserving existing gain and names."""
    model = onnx.shape_inference.infer_shapes(onnx.load(source))
    nodes = {node.name: node for node in model.graph.node}
    replacements, removed = {}, set()
    for index in range(4):
        mul = nodes[f"/Mul_{5 + index}"]
        add = nodes[f"/Add_{3 + 2 * index}"]
        assert mul.op_type == "Mul" and add.op_type == "Add"
        assert add.input[0] == mul.output[0]
        consumers = [n for n in model.graph.node if mul.output[0] in n.input]
        assert len(consumers) == 1
        replacements[add.name] = helper.make_node(
            "AffineAvx2", [*mul.input, add.input[1]], list(add.output),
            name=f"FiLM_AVX2_{index}", domain="local.avx2")
        removed.update((mul.name, add.name))
    rewritten = []
    for node in model.graph.node:
        if node.name in replacements:
            rewritten.append(replacements[node.name])
        elif node.name not in removed:
            rewritten.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    model.opset_import.append(helper.make_opsetid("local.avx2", 1))
    onnx.checker.check_model(model)
    onnx.save(model, destination)


def verify_kernel():
    """Exercise vector tails and independent gains across multiple batches."""
    rng = np.random.default_rng(7)
    for width in (1, 7, 8, 9, 600, 602):
        shape = [2, 3, width, 1]
        gain_shape = [2, 3, 1, 1]
        graph = helper.make_graph([
            helper.make_node("AffineAvx2", ["x", "g", "b"], ["y"], domain="local.avx2")],
            "affine_test", [helper.make_tensor_value_info(n, TensorProto.FLOAT, dims)
                            for n, dims in (("x", shape), ("g", gain_shape), ("b", gain_shape))],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17),
                                                        helper.make_opsetid("local.avx2", 1)])
        # The installed ONNX package defaults to a newer IR than ORT accepts.
        model.ir_version = 9
        session = ort.InferenceSession(model.SerializeToString(), options(True), providers=["CPUExecutionProvider"])
        inputs = {"x": rng.normal(size=shape).astype(np.float32),
                  "g": rng.normal(size=gain_shape).astype(np.float32),
                  "b": rng.normal(size=gain_shape).astype(np.float32)}
        np.testing.assert_array_equal(session.run(None, inputs)[0], inputs["x"] * inputs["g"] + inputs["b"])


def main():
    """Screen the integrated model on 64 real test rows and short timing rounds."""
    begin = perf_counter()
    if not __cpu_features__.get("AVX2", False):
        raise RuntimeError("AVX2 host required for this experimental DLL")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify_kernel()
    source = ROOT / "artifacts/models/best_optional_srs.onnx"
    candidate = DEST / "best_optional_srs_film_avx2.onnx"
    fuse(source, candidate)
    sessions = {"original": ort.InferenceSession(str(source), options(), providers=["CPUExecutionProvider"]),
                "custom_avx2": ort.InferenceSession(str(candidate), options(True), providers=["CPUExecutionProvider"])}
    data = load_waveform_split([ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"], "test", limit=64)
    report = {"scope": "Full ONNX model with four fused native affine custom ops",
              "original_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "threads": 1, "spinning": False, "test_rows": 64,
              "test_seeds": len(set(data.trajectory_ids)), "ort": ort.__version__,
              "kernel_tests": "Exact FP32 parity: N=2,C=3,width=1,7,8,9,600,602",
              "timing_protocol": "5 warmup; 5 alternating rounds x 20 calls per model/mode",
              "limitations": "Small first-shard screening; AVX2 not isolated from operator fusion; no full-test claim",
              "modes": {}}
    saved = {}
    last_feed = None
    for missing in (False, True):
        mode = "no_srs" if missing else "with_srs"
        feeds = []
        for i in range(64):
            values = [np.ascontiguousarray(t[i:i+1].numpy()) for t in data.inputs.model_args()]
            if missing:
                values[1] = np.zeros_like(values[1])
            feeds.append(dict(zip(("dmrs", "srs", "doppler"), values)))
        predictions, errors = {}, {}
        truth = data.target.numpy().astype(np.float64)
        axes = tuple(range(1, truth.ndim))
        for name, session in sessions.items():
            predictions[name] = np.concatenate([session.run(None, inputs)[0] for inputs in feeds])
            assert predictions[name].shape == truth.shape and np.isfinite(predictions[name]).all()
            errors[name] = float(np.mean(np.square(predictions[name].astype(np.float64) - truth).sum(axis=axes) /
                                         np.maximum(np.square(truth).sum(axis=axes), 1e-12)))
        np.testing.assert_allclose(predictions["custom_avx2"], predictions["original"], atol=1e-5, rtol=1e-4)
        timings = {name: [] for name in sessions}
        rounds = {name: [] for name in sessions}
        for session in sessions.values():
            for i in range(5):
                session.run(None, feeds[i])
        for r in range(5):
            for name in (("original", "custom_avx2") if r % 2 == 0 else ("custom_avx2", "original")):
                samples = []
                for i in range(20):
                    tick = perf_counter_ns()
                    sessions[name].run(None, feeds[i])
                    samples.append((perf_counter_ns() - tick) / 1e6)
                timings[name].extend(samples)
                rounds[name].append(float(np.median(samples)))
                sleep(0.005)
        latency = {n: {"p50_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
                       "round_p50_ms": rounds[n]} for n, t in timings.items()}
        physical = predictions["custom_avx2"][:1] * data.inputs.scale[:1].numpy()[..., None]
        channel = physical[:, :, 0] + 1j * physical[:, :, 1]
        report["modes"][mode] = {"latency": latency, "mean_nmse": errors,
            "speedup": latency["original"]["p50_ms"] / latency["custom_avx2"]["p50_ms"],
            "nmse_relative_increase_percent": 100 * (errors["custom_avx2"] / errors["original"] - 1),
            "max_abs_output_drift": float(np.max(np.abs(predictions["custom_avx2"] - predictions["original"]))),
            "first5_symbol0_re_im": [[float(v.real), float(v.imag)] for v in channel[0, 0, :5, 0]]}
        for name, output in predictions.items():
            saved[f"{mode}_{name}"] = output
        last_feed = feeds[0]
    # A separate one-call profile verifies that the custom kernels actually execute.
    profile_options = options(True)
    profile_options.enable_profiling = True
    profile_options.profile_file_prefix = str(DEST / "custom_profile")
    profile_session = ort.InferenceSession(str(candidate), profile_options, providers=["CPUExecutionProvider"])
    profile_session.run(None, last_feed)
    events = json.loads(Path(profile_session.end_profiling()).read_text())
    report["profile_custom_kernel_calls"] = sum(
        e.get("cat") == "Node" and e.get("args", {}).get("op_name") == "AffineAvx2" for e in events)
    assert report["profile_custom_kernel_calls"] == 4
    report["wall_seconds"] = perf_counter() - begin
    np.savez(DEST / "outputs.npz", **saved)
    (DEST / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
