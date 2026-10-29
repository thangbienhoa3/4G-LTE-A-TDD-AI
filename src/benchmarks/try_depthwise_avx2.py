"""Screen a direct depthwise kernel against optimized ORT, including call/copy costs.

One CPU thread, short alternating rounds, real activations and original weights.
Only isolated winners proceed to a full-model screening on 32 labeled test rows.
"""
from pathlib import Path
from time import perf_counter, perf_counter_ns, sleep
import copy
import hashlib
import json
import sys

import numpy as np
from numpy.core._multiarray_umath import __cpu_features__
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.legacy_history_adapter import load_waveform_split

DEST = ROOT / "artifacts/results/depthwise_avx2"
DLL = DEST / "depthwise.dll"


def options(custom=False):
    """Keep both engines on one CPU thread without busy waiting."""
    value = ort.SessionOptions()
    value.intra_op_num_threads = value.inter_op_num_threads = 1
    value.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    value.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    value.add_session_config_entry("session.intra_op.allow_spinning", "0")
    value.add_session_config_entry("session.inter_op.allow_spinning", "0")
    if custom:
        value.register_custom_ops_library(str(DLL))
    return value


def make_session(model, custom=False):
    """Measure initialization separately; it is not hidden in steady-state latency."""
    start = perf_counter_ns()
    session = ort.InferenceSession(model.SerializeToString(), options(custom), providers=["CPUExecutionProvider"])
    return session, (perf_counter_ns() - start) / 1e6


def isolated_model(weight, bias, shape, dilation, custom=False):
    """Build identical tensor boundaries and weights for native/custom operators."""
    if custom:
        node = helper.make_node("DepthwiseW2", ["x", "w", "b"], ["y"],
                                name="dw_custom", domain="local.depthwise", dilation=dilation)
    else:
        node = helper.make_node("Conv", ["x", "w", "b"], ["y"], name="dw_original",
                                group=shape[1], kernel_shape=[3, 3], strides=[1, 1],
                                dilations=[dilation, 1], pads=[dilation, 1, dilation, 1])
    graph = helper.make_graph([node], "depthwise_screen",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
        [numpy_helper.from_array(weight, "w"), numpy_helper.from_array(bias, "b")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17),
                                                   helper.make_opsetid("local.depthwise", 1)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def measure(sessions, feeds, prepare_copy=False, output_copy=False):
    """Include Python dispatch, ORT allocation/layout/kernel work; optionally copy I/O.

    Input copies represent a caller that owns a separate receive buffer. Output
    copies represent a caller committing the result to a separate destination.
    These are explicitly measured scenarios, not a claim that copies are required.
    """
    timings = {name: [] for name in sessions}
    rounds = {name: [] for name in sessions}
    for session in sessions.values():
        for i in range(5):
            session.run(None, feeds[i % len(feeds)])
    for r in range(5):
        order = list(sessions) if r % 2 == 0 else list(reversed(sessions))
        for name in order:
            batch = []
            for i in range(20):
                original = feeds[i % len(feeds)]
                tick = perf_counter_ns()
                inputs = {k: v.copy(order="C") for k, v in original.items()} if prepare_copy else original
                result = sessions[name].run(None, inputs)[0]
                if output_copy:
                    result = result.copy(order="C")
                batch.append((perf_counter_ns() - tick) / 1e3)
            timings[name].extend(batch)
            rounds[name].append(float(np.median(batch)))
            sleep(0.002)
    return {name: {"p50_us": float(np.median(values)), "p95_us": float(np.percentile(values, 95)),
                   "round_p50_us": rounds[name]} for name, values in timings.items()}


def verify_kernel():
    """Check batch/channel separation, padding, dilation, short tensors and tails."""
    rng = np.random.default_rng(101)
    worst = 0.0
    for dilation in (1, 2, 4, 8):
        for height in (1, 7, 17, 301):
            shape = [2, 3, height, 2]
            x = rng.normal(size=shape).astype(np.float32)
            w = rng.normal(size=(3, 1, 3, 3)).astype(np.float32)
            b = rng.normal(size=3).astype(np.float32)
            baseline, _ = make_session(isolated_model(w, b, shape, dilation))
            custom, _ = make_session(isolated_model(w, b, shape, dilation, True), True)
            expected, actual = baseline.run(None, {"x": x})[0], custom.run(None, {"x": x})[0]
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
            worst = max(worst, float(np.max(np.abs(actual - expected))))
    return {"cases": 16, "max_abs_drift": worst}


def profile_once(model, inputs, custom, prefix):
    """Get operator/layout events separately from all latency measurements."""
    opts = options(custom)
    opts.enable_profiling = True
    opts.profile_file_prefix = str(DEST / prefix)
    session = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    session.run(None, inputs)
    events = json.loads(Path(session.end_profiling()).read_text())
    return [{"name": e["name"], "op": e.get("args", {}).get("op_name"), "duration_us": e.get("dur")}
            for e in events if e.get("cat") == "Node"]


def main():
    """Gate full-model integration on total isolated latency, never arithmetic alone."""
    wall = perf_counter()
    if not __cpu_features__.get("AVX2", False):
        raise RuntimeError("AVX2 host required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checks = verify_kernel()
    source = ROOT / "artifacts/models/best_optional_srs.onnx"
    model = onnx.shape_inference.infer_shapes(onnx.load(source))
    weights = {v.name: numpy_helper.to_array(v) for v in model.graph.initializer}
    convs = [n for n in model.graph.node if n.op_type == "Conv" and
             next(a.i for a in n.attribute if a.name == "group") == 32]
    assert len(convs) == 4
    data = load_waveform_split([ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"], "test", limit=32)
    feed = dict(zip(("dmrs", "srs", "doppler"), (v[:1].numpy() for v in data.inputs.model_args())))
    capture = copy.deepcopy(model)
    known = {v.name: v for v in [*model.graph.value_info, *model.graph.output]}
    for node in convs:
        capture.graph.output.append(copy.deepcopy(known[node.input[0]]))
    capture_session, _ = make_session(capture)
    activations = capture_session.run([n.input[0] for n in convs], feed)
    del capture_session
    report = {"scope": "AVX2 depthwise Conv screening against optimized ORT",
        "threads": 1, "spinning": False, "kernel_checks": checks,
        "original_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "ort_version": ort.__version__, "packing_workspace_bytes": 0,
        "steady_cost_scope": "ORT run includes Python/C++ dispatch, output allocation/arena reuse, layout transforms and native kernel",
        "copied_io_scope": "add input C-order copy + output copy each call; no allocation excluded",
        "one_time_scope": "session setup includes graph optimization/weight preparation/DLL registration; excludes DLL compile",
        "gate": "At least 5% faster copied-I/O median, lower p95, wins >=4/5 rounds",
        "isolated": {}, "full_model": None}
    selected = []
    for node, activation in zip(convs, activations):
        activation = np.ascontiguousarray(activation)
        dilation = next(a.ints[0] for a in node.attribute if a.name == "dilations")
        models = {name: isolated_model(weights[node.input[1]], weights[node.input[2]],
                                      list(activation.shape), dilation, custom)
                  for name, custom in (("original", False), ("custom", True))}
        sessions, setup, cold = {}, {}, {}
        for name, isolated in models.items():
            sessions[name], setup[name] = make_session(isolated, name == "custom")
            tick = perf_counter_ns()
            result = sessions[name].run(None, {"x": activation})[0]
            cold[name] = (perf_counter_ns() - tick) / 1e3
        expected = sessions["original"].run(None, {"x": activation})[0]
        actual = sessions["custom"].run(None, {"x": activation})[0]
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
        ready = measure(sessions, [{"x": activation}])
        total = measure(sessions, [{"x": activation}], True, True)
        wins = sum(c < o for c, o in zip(total["custom"]["round_p50_us"], total["original"]["round_p50_us"]))
        speedup = total["original"]["p50_us"] / total["custom"]["p50_us"]
        passed = (speedup >= 1.05 and total["custom"]["p95_us"] < total["original"]["p95_us"] and wins >= 4)
        saved_us = total["original"]["p50_us"] - total["custom"]["p50_us"]
        extra_setup_ms = max(0, setup["custom"] - setup["original"])
        record = {"dilation": dilation, "shape": list(activation.shape), "session_setup_ms": setup,
            "first_call_us": cold, "ready_input": ready, "copied_io_total": total,
            "copied_io_speedup": speedup, "winning_rounds": wins, "passed": bool(passed),
            "setup_break_even_calls": int(np.ceil(extra_setup_ms * 1000 / saved_us)) if saved_us > 0 else None,
            "max_abs_output_drift": float(np.max(np.abs(actual - expected))),
            "first8_outputs": actual.ravel()[:8].tolist(),
            "profiles": {name: profile_once(m, {"x": activation}, name == "custom", f"dw{dilation}_{name}")
                         for name, m in models.items()}}
        report["isolated"][node.name] = record
        if passed:
            selected.append(node.name)
        print(node.name, "speedup", round(speedup, 3), "pass", bool(passed), flush=True)
        del sessions
    if selected:
        candidate = copy.deepcopy(model)
        for i, node in enumerate(candidate.graph.node):
            if node.name in selected:
                dilation = next(a.ints[0] for a in node.attribute if a.name == "dilations")
                candidate.graph.node[i].CopyFrom(helper.make_node("DepthwiseW2", list(node.input), list(node.output),
                    name=node.name + "_AVX2", domain="local.depthwise", dilation=dilation))
        candidate.opset_import.append(helper.make_opsetid("local.depthwise", 1))
        onnx.checker.check_model(candidate)
        onnx.save(candidate, DEST / "candidate_depthwise.onnx")
        sessions = {}
        setup = {}
        # Benchmark the untouched original, without added intermediate value-info.
        sessions["original"], setup["original"] = make_session(onnx.load(source))
        sessions["custom"], setup["custom"] = make_session(candidate, True)
        full = {"replaced_nodes": selected, "session_setup_ms": setup, "modes": {}}
        outputs = {}
        for missing in (False, True):
            mode = "no_srs" if missing else "with_srs"
            feeds = []
            for i in range(32):
                values = [np.ascontiguousarray(v[i:i+1].numpy()) for v in data.inputs.model_args()]
                if missing: values[1] = np.zeros_like(values[1])
                feeds.append(dict(zip(("dmrs", "srs", "doppler"), values)))
            predictions = {n: np.concatenate([s.run(None, f)[0] for f in feeds]) for n, s in sessions.items()}
            np.testing.assert_allclose(predictions["custom"], predictions["original"], atol=1e-5, rtol=1e-4)
            truth = data.target.numpy().astype(np.float64)
            axes = tuple(range(1, truth.ndim))
            errors = {n: float(np.mean(np.square(p.astype(np.float64) - truth).sum(axis=axes) /
                       np.maximum(np.square(truth).sum(axis=axes), 1e-12))) for n, p in predictions.items()}
            total = measure(sessions, feeds, True, True)
            ready = measure(sessions, feeds)
            full["modes"][mode] = {"ready_input": ready, "copied_io_total": total, "mean_nmse": errors,
                "speedup": total["original"]["p50_us"] / total["custom"]["p50_us"],
                "nmse_relative_increase_percent": 100 * (errors["custom"] / errors["original"] - 1),
                "max_abs_output_drift": float(np.max(np.abs(predictions["custom"] - predictions["original"]))) }
            for n, p in predictions.items(): outputs[f"{mode}_{n}"] = p
        np.savez(DEST / "outputs.npz", **outputs)
        full["custom_profile"] = profile_once(candidate, feeds[0], True, "full_custom")
        report["full_model"] = full
    report["wall_seconds"] = perf_counter() - wall
    report["limitations"] = "Short single-thread screen; warm resident weights/data; 32 previously examined test rows; no disk/network/receiver pipeline or energy measurements"
    (DEST / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Selected:", selected, "Wall seconds:", report["wall_seconds"], flush=True)
    if report["full_model"]:
        print(json.dumps(report["full_model"]["modes"], indent=2))


if __name__ == "__main__":
    main()
