"""Small FMA screening against the existing AVX2 kernel, before model integration."""
from pathlib import Path
from time import perf_counter, perf_counter_ns, sleep
import copy
import hashlib
import json

import numpy as np
from numpy.core._multiarray_umath import __cpu_features__
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort
import torch

import try_depthwise_avx2 as bench
from data.legacy_history_adapter import load_waveform_split, inspect_shard, adapt_batch

ROOT = bench.ROOT
DEST = ROOT / "artifacts/results/depthwise_fma"
FMA_DLL = DEST / "depthwise_fma.dll"


def session(model, variant):
    """Time setup including DLL registration; no thread pools beyond one thread."""
    start = perf_counter_ns()
    opts = bench.options(variant == "avx2")
    if variant == "fma":
        opts.register_custom_ops_library(str(FMA_DLL))
    result = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    return result, (perf_counter_ns() - start) / 1e6


def isolated(w, b, shape, dilation, variant):
    """Use the same input/output boundaries for all three implementations."""
    model = bench.isolated_model(w, b, shape, dilation, variant != "ort")
    if variant == "fma":
        model.graph.node[0].op_type = "DepthwiseW2Fma"
        model.graph.node[0].domain = "local.depthwise.fma"
        model.opset_import.append(helper.make_opsetid("local.depthwise.fma", 1))
    return model


def verify():
    """Check FMA rounding, padding, independent batches/channels and vector tails."""
    rng = np.random.default_rng(101)
    worst = 0.0
    for dilation in (1, 2, 4, 8):
        for height in (1, 7, 17, 301):
            shape = [2, 3, height, 2]
            x = rng.normal(size=shape).astype(np.float32)
            w = rng.normal(size=(3, 1, 3, 3)).astype(np.float32)
            b = rng.normal(size=3).astype(np.float32)
            expected = session(isolated(w, b, shape, dilation, "ort"), "ort")[0].run(None, {"x": x})[0]
            actual = session(isolated(w, b, shape, dilation, "fma"), "fma")[0].run(None, {"x": x})[0]
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
            worst = max(worst, float(np.max(np.abs(actual - expected))))
    return {"cases": 16, "max_abs_drift": worst}


def pipeline(session_value, row, missing, legacy, info):
    """Include existing input validation/normalization and physical complex output allocation."""
    metadata = {k: v[row:row+1] for k, v in info["metadata"].items()}
    packed = adapt_batch(legacy[row:row+1], metadata, info["local_comb"])
    arrays = [np.ascontiguousarray(t.numpy()) for t in packed.model_args()]
    if missing:
        arrays[1] = np.zeros_like(arrays[1])
    inputs = dict(zip(("dmrs", "srs", "doppler"), arrays))
    prediction = session_value.run(None, inputs)[0]
    physical = prediction * packed.scale.numpy()[..., None] * float(metadata["rms_scale"][0])
    return physical[:, :, 0] + 1j * physical[:, :, 1]


def measure_pipeline(sessions, missing, legacy, info):
    """Five short rotated rounds; report medians and p95 without profiling overhead."""
    timings = {n: [] for n in sessions}
    rounds = {n: [] for n in sessions}
    names = list(sessions)
    for s in sessions.values():
        for row in range(5):
            pipeline(s, row, missing, legacy, info)
    for r in range(5):
        for name in names[r % len(names):] + names[:r % len(names)]:
            values = []
            for row in range(20):
                tick = perf_counter_ns()
                pipeline(sessions[name], row, missing, legacy, info)
                values.append((perf_counter_ns() - tick) / 1e3)
            timings[name].extend(values)
            rounds[name].append(float(np.median(values)))
            sleep(0.005)
    return {n: {"p50_us": float(np.median(t)), "p95_us": float(np.percentile(t, 95)),
                "round_p50_us": rounds[n]} for n, t in timings.items()}


def main():
    """Only integrate isolated winners; never replace the original model or AVX2 DLL."""
    start = perf_counter()
    if not all(__cpu_features__.get(f, False) for f in ("AVX2", "FMA3")):
        raise RuntimeError("AVX2 and FMA3 are required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = {"threads": 1, "spinning": False, "kernel_checks": verify(),
        "change": "Explicit FMA with three independent accumulators; scalar borders unchanged",
        "kernel_gate": "FMA copied-I/O median at least 5% lower than existing AVX2; lower p95; wins >=4/5 rounds",
        "integration_gate": "pipeline median >=2% lower than existing AVX2, lower p95, wins >=4/5, NMSE relative increase <=1% vs ORT in BOTH modes",
        "isolated": {}, "full_model": None}
    source = ROOT / "artifacts/models/best_optional_srs.onnx"
    report["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    model = onnx.shape_inference.infer_shapes(onnx.load(source))
    weights = {v.name: numpy_helper.to_array(v) for v in model.graph.initializer}
    convs = [n for n in model.graph.node if n.op_type == "Conv" and
             next(a.i for a in n.attribute if a.name == "group") == 32]
    path = ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data = load_waveform_split([path], "test", limit=32)
    feed = dict(zip(("dmrs", "srs", "doppler"), (v[:1].numpy() for v in data.inputs.model_args())))
    capture = copy.deepcopy(model)
    known = {v.name: v for v in model.graph.value_info}
    for n in convs:
        capture.graph.output.append(copy.deepcopy(known[n.input[0]]))
    capture_session, _ = session(capture, "ort")
    activations = capture_session.run([n.input[0] for n in convs], feed)
    del capture_session
    selected = []
    for node, x in zip(convs, activations):
        dilation = next(a.ints[0] for a in node.attribute if a.name == "dilations")
        sessions, setup = {}, {}
        for name in ("ort", "avx2", "fma"):
            m = isolated(weights[node.input[1]], weights[node.input[2]], list(x.shape), dilation, name)
            sessions[name], setup[name] = session(m, name)
        expected = sessions["ort"].run(None, {"x": x})[0]
        actual = sessions["fma"].run(None, {"x": x})[0]
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
        total = bench.measure(sessions, [{"x": np.ascontiguousarray(x)}], True, True)
        base, fma = total["avx2"], total["fma"]
        wins = sum(f < b for f, b in zip(fma["round_p50_us"], base["round_p50_us"]))
        reduction = 100 * (1 - fma["p50_us"] / base["p50_us"])
        passed = reduction >= 5 and fma["p95_us"] < base["p95_us"] and wins >= 4
        report["isolated"][node.name] = {"dilation": dilation, "copied_io_total": total,
            "setup_ms": setup, "fma_latency_reduction_percent_vs_avx2": reduction,
            "winning_rounds": wins, "passed": bool(passed),
            "max_abs_drift_vs_ort": float(np.max(np.abs(actual - expected)))}
        if passed:
            selected.append(node.name)
        print(node.name, "FMA reduction %", round(reduction, 2), "pass", bool(passed), flush=True)
        del sessions
    if selected:
        # Start with the previous four-depthwise AVX2 candidate, not the slower FiLM variant.
        previous_path = ROOT / "artifacts/results/depthwise_avx2/candidate_depthwise.onnx"
        candidate = onnx.load(previous_path)
        for n in candidate.graph.node:
            if n.name.removesuffix("_AVX2") in selected and n.op_type == "DepthwiseW2":
                n.op_type = "DepthwiseW2Fma"
                n.domain = "local.depthwise.fma"
        candidate.opset_import.append(helper.make_opsetid("local.depthwise.fma", 1))
        onnx.checker.check_model(candidate)
        onnx.save(candidate, DEST / "candidate_fma.onnx")
        # Mixed candidate may retain non-winning AVX2 ops, so register both libraries.
        def mixed_session():
            tick = perf_counter_ns()
            opts = bench.options(True)
            opts.register_custom_ops_library(str(FMA_DLL))
            s = ort.InferenceSession(candidate.SerializeToString(), opts, providers=["CPUExecutionProvider"])
            return s, (perf_counter_ns() - tick) / 1e6
        sessions, setup = {}, {}
        sessions["ort"], setup["ort"] = session(onnx.load(source), "ort")
        sessions["avx2"], setup["avx2"] = session(onnx.load(previous_path), "avx2")
        sessions["fma"], setup["fma"] = mixed_session()
        full = {"selected_fma_nodes": selected, "setup_ms": setup, "test_rows": 32, "modes": {}}
        saved = {}
        info = inspect_shard(path, "test")
        for missing in (False, True):
            mode = "no_srs" if missing else "with_srs"
            feeds = []
            for i in range(32):
                values = [np.ascontiguousarray(v[i:i+1].numpy()) for v in data.inputs.model_args()]
                if missing:
                    values[1] = np.zeros_like(values[1])
                feeds.append(dict(zip(("dmrs", "srs", "doppler"), values)))
            predictions = {n: np.concatenate([s.run(None, f)[0] for f in feeds]) for n, s in sessions.items()}
            for n, p in predictions.items():
                assert np.isfinite(p).all()
                np.testing.assert_allclose(p, predictions["ort"], atol=1e-5, rtol=1e-4)
                saved[f"{mode}_{n}"] = p
            truth = data.target.numpy().astype(np.float64)
            axes = tuple(range(1, truth.ndim))
            errors = {n: float(np.mean(np.square(p.astype(np.float64) - truth).sum(axis=axes) /
                np.maximum(np.square(truth).sum(axis=axes), 1e-12))) for n, p in predictions.items()}
            ready = bench.measure(sessions, feeds, True, True)
            pipeline_times = measure_pipeline(sessions, missing, data.legacy.numpy(), info)
            old, new = pipeline_times["avx2"], pipeline_times["fma"]
            wins = sum(f < b for f, b in zip(new["round_p50_us"], old["round_p50_us"]))
            increase = 100 * (errors["fma"] / errors["ort"] - 1)
            reduction = 100 * (1 - new["p50_us"] / old["p50_us"])
            full["modes"][mode] = {"model_with_io_copies": ready, "pipeline": pipeline_times,
                "mean_nmse": errors, "nmse_relative_increase_percent_vs_ort": increase,
                "max_abs_output_drift_vs_ort": float(np.max(np.abs(predictions["fma"] - predictions["ort"]))),
                "pipeline_reduction_percent_vs_avx2": reduction, "winning_rounds": wins,
                "passed": bool(reduction >= 2 and new["p95_us"] < old["p95_us"] and wins >= 4 and increase <= 1)}
        np.savez(DEST / "outputs.npz", **saved)
        # Profile once, outside latency measurement, to verify selected FMA ops execute.
        opts = bench.options(True)
        opts.register_custom_ops_library(str(FMA_DLL))
        opts.enable_profiling = True
        opts.profile_file_prefix = str(DEST / "fma_profile")
        ps = ort.InferenceSession(candidate.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        ps.run(None, feeds[0])
        events = json.loads(Path(ps.end_profiling()).read_text())
        full["fma_profile_calls"] = sum(e.get("cat") == "Node" and e.get("args", {}).get("op_name") == "DepthwiseW2Fma" for e in events)
        assert full["fma_profile_calls"] == len(selected)
        report["full_model"] = full
        report["decision"] = "candidate_for_consideration" if all(m["passed"] for m in full["modes"].values()) else "keep_previous_avx2"
    else:
        report["decision"] = "no_integration_kernel_gain_insufficient"
    report["wall_seconds"] = perf_counter() - start
    report["limitations"] = "Short warm-data single-thread screen, previously examined test subset, no full-test guarantee; pipeline excludes disk/waveform generation/receiver estimation/decoder"
    (DEST / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Decision:", report["decision"], "seconds", report["wall_seconds"], flush=True)
    if report["full_model"]:
        print(json.dumps(report["full_model"]["modes"], indent=2))


if __name__ == "__main__":
    main()
