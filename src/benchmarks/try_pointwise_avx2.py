"""Lightweight direct 1x1 Conv screen; integrate only total-latency winners."""
from pathlib import Path
from time import perf_counter, perf_counter_ns
import copy
import hashlib
import json

import numpy as np
from numpy.core._multiarray_umath import __cpu_features__
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
import torch

import try_depthwise_avx2 as bench
from try_depthwise_fma import measure_pipeline
from data.legacy_history_adapter import load_waveform_split, inspect_shard

ROOT = bench.ROOT
DEST = ROOT / "artifacts/results/pointwise_avx2"
DLL = DEST / "pointwise.dll"


def make_session(model, custom=False, depthwise=False):
    """Include DLL registration and session/weight preparation in setup timing."""
    tick = perf_counter_ns()
    opts = bench.options(depthwise)
    if custom:
        opts.register_custom_ops_library(str(DLL))
    s = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    return s, (perf_counter_ns() - tick) / 1e6


def isolated(xshape, w, b, custom):
    """Build equivalent NCHW boundaries with constant original weights and bias."""
    yshape = [xshape[0], len(b), *xshape[2:]]
    if custom:
        node = helper.make_node("PointwiseAvx2", ["x", "w", "b"], ["y"], domain="local.pointwise")
    else:
        node = helper.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[1, 1],
            group=1, strides=[1, 1], dilations=[1, 1], pads=[0, 0, 0, 0])
    graph = helper.make_graph([node], "pointwise", [helper.make_tensor_value_info("x", TensorProto.FLOAT, xshape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, yshape)],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17),
                                                  helper.make_opsetid("local.pointwise", 1)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def verify():
    """Test multiple batches, channel tails, spatial tails and model-sized channels."""
    rng = np.random.default_rng(123)
    cases = [(2, 3, 5, 1, 1), (2, 3, 5, 7, 2), (1, 10, 32, 9, 2),
             (1, 32, 64, 17, 2), (1, 64, 32, 9, 1), (1, 64, 28, 15, 1)]
    worst = 0.0
    for n, ci, co, height, width in cases:
        shape = [n, ci, height, width]
        x = rng.normal(size=shape).astype(np.float32)
        w = rng.normal(size=(co, ci, 1, 1)).astype(np.float32)
        b = rng.normal(size=co).astype(np.float32)
        expected = make_session(isolated(shape, w, b, False))[0].run(None, {"x": x})[0]
        actual = make_session(isolated(shape, w, b, True), True)[0].run(None, {"x": x})[0]
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
        worst = max(worst, float(np.max(np.abs(actual - expected))))
    return {"cases": len(cases), "max_abs_drift": worst}


def main():
    """Keep originals unchanged; gate integration on >=5% lower copied-I/O latency."""
    wall = perf_counter()
    if not all(__cpu_features__.get(k, False) for k in ("AVX2", "FMA3")):
        raise RuntimeError("AVX2 and FMA3 required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = {"threads": 1, "spinning": False, "kernel_checks": verify(),
        "kernel": "FP32, 4 output channels x 16 spatial positions, AVX/FMA, direct NCHW, no packing/workspace",
        "gate": ">=5% lower copied-I/O median, lower p95, >=4/5 winning rounds vs optimized ORT",
        "costs": "ready ORT call includes dispatch/output allocation/layout/kernel; copied-I/O adds input and output copies; setup includes weight preparation and DLL registration",
        "isolated": {}, "full_model": None}
    source = ROOT / "artifacts/models/best_optional_srs.onnx"
    report["original_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    model = onnx.shape_inference.infer_shapes(onnx.load(source))
    weights = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    convs = [n for n in model.graph.node if n.op_type == "Conv" and weights[n.input[1]].shape[2:] == (1, 1)]
    path = ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data = load_waveform_split([path], "test", limit=32)
    capture = copy.deepcopy(model)
    known = {v.name: v for v in model.graph.value_info}
    for n in convs:
        capture.graph.output.append(copy.deepcopy(known[n.input[0]]))
    s, _ = make_session(capture)
    feed = dict(zip(("dmrs", "srs", "doppler"), (v[:1].numpy() for v in data.inputs.model_args())))
    inputs = s.run([n.input[0] for n in convs], feed)
    del s
    selected = []
    for node, x in zip(convs, inputs):
        x = np.ascontiguousarray(x)
        w, b = weights[node.input[1]], weights[node.input[2]]
        sessions, setup, cold = {}, {}, {}
        models = {}
        for name, custom in (("ort", False), ("custom", True)):
            models[name] = isolated(list(x.shape), w, b, custom)
            sessions[name], setup[name] = make_session(models[name], custom)
            tick = perf_counter_ns()
            sessions[name].run(None, {"x": x})
            cold[name] = (perf_counter_ns() - tick) / 1e3
        expected = sessions["ort"].run(None, {"x": x})[0]
        actual = sessions["custom"].run(None, {"x": x})[0]
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
        ready = bench.measure(sessions, [{"x": x}])
        total = bench.measure(sessions, [{"x": x}], True, True)
        old, new = total["ort"], total["custom"]
        wins = sum(c < o for c, o in zip(new["round_p50_us"], old["round_p50_us"]))
        reduction = 100 * (1 - new["p50_us"] / old["p50_us"])
        passed = reduction >= 5 and new["p95_us"] < old["p95_us"] and wins >= 4
        report["isolated"][node.name] = {"input_shape": list(x.shape), "weight_shape": list(w.shape),
            "ready_input": ready, "copied_io": total, "setup_ms": setup, "first_call_us": cold,
            "latency_reduction_percent": reduction, "winning_rounds": wins, "passed": bool(passed),
            "max_abs_output_drift": float(np.max(np.abs(actual - expected))),
            "first8_outputs": actual.ravel()[:8].tolist()}
        if passed:
            selected.append(node.name)
        print(node.name, f"{w.shape[1]}->{w.shape[0]}", "ORT/custom us",
              round(old["p50_us"], 2), round(new["p50_us"], 2), "pass", bool(passed), flush=True)
        del sessions
    if selected:
        # Integrate only winners into the retained non-FMA depthwise candidate.
        previous_path = ROOT / "artifacts/results/depthwise_avx2/candidate_depthwise.onnx"
        previous = onnx.load(previous_path)
        candidate = copy.deepcopy(previous)
        for n in candidate.graph.node:
            if n.name in selected:
                n.CopyFrom(helper.make_node("PointwiseAvx2", list(n.input), list(n.output),
                                             name=n.name + "_PW", domain="local.pointwise"))
        candidate.opset_import.append(helper.make_opsetid("local.pointwise", 1))
        onnx.checker.check_model(candidate)
        onnx.save(candidate, DEST / "candidate_pointwise.onnx")
        sessions, setup = {}, {}
        sessions["ort"], setup["ort"] = make_session(onnx.load(source))
        sessions["avx2"], setup["avx2"] = make_session(previous, depthwise=True)
        sessions["custom"], setup["custom"] = make_session(candidate, custom=True, depthwise=True)
        full = {"selected_nodes": selected, "setup_ms": setup, "modes": {}}
        outputs = {}
        info = inspect_shard(path, "test")
        for missing in (False, True):
            mode = "no_srs" if missing else "with_srs"
            feeds = []
            for i in range(32):
                arrays = [v[i:i+1].numpy() for v in data.inputs.model_args()]
                if missing:
                    arrays[1] = np.zeros_like(arrays[1])
                feeds.append(dict(zip(("dmrs", "srs", "doppler"), arrays)))
            predictions = {n: np.concatenate([s.run(None, f)[0] for f in feeds]) for n, s in sessions.items()}
            truth = data.target.numpy().astype(np.float64)
            axes = tuple(range(1, truth.ndim))
            errors = {}
            for n, p in predictions.items():
                assert np.isfinite(p).all()
                np.testing.assert_allclose(p, predictions["ort"], atol=1e-5, rtol=1e-4)
                errors[n] = float(np.mean(np.square(p.astype(np.float64) - truth).sum(axis=axes) /
                    np.maximum(np.square(truth).sum(axis=axes), 1e-12)))
                outputs[f"{mode}_{n}"] = p
            total = bench.measure(sessions, feeds, True, True)
            pipeline = measure_pipeline(sessions, missing, data.legacy.numpy(), info)
            old, new = pipeline["avx2"], pipeline["custom"]
            wins = sum(c < o for c, o in zip(new["round_p50_us"], old["round_p50_us"]))
            reduction = 100 * (1 - new["p50_us"] / old["p50_us"])
            drift = 100 * (errors["custom"] / errors["ort"] - 1)
            full["modes"][mode] = {"model_with_io_copies": total, "pipeline": pipeline,
                "mean_nmse": errors, "relative_nmse_increase_percent": drift,
                "pipeline_reduction_percent_vs_avx2": reduction, "winning_rounds": wins,
                "max_abs_output_drift": float(np.max(np.abs(predictions["custom"] - predictions["ort"]))),
                "passed": bool(reduction >= 2 and new["p95_us"] < old["p95_us"] and wins >= 4 and drift <= 1)}
        np.savez(DEST / "outputs.npz", **outputs)
        report["full_model"] = full
        report["decision"] = "candidate_for_consideration" if all(m["passed"] for m in full["modes"].values()) else "keep_previous_avx2"
    else:
        report["decision"] = "reject_no_integration"
    report["wall_seconds"] = perf_counter() - wall
    report["limitations"] = "Short warm-data one-thread screening; real inputs/weights from first test row; if integrated, 32 examined test rows; no disk/receiver-estimation/decoder/energy costs"
    (DEST / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Decision", report["decision"], "seconds", report["wall_seconds"], flush=True)
    if report["full_model"]:
        print(json.dumps(report["full_model"]["modes"], indent=2))


if __name__ == "__main__":
    main()
