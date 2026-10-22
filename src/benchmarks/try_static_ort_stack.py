"""Small ORT-only ablation: fixed shapes, bound I/O, AVX2 tails and threads.

Only one session lives during measurement. Short bursts are separated by rests;
profiling, packing, session setup and output restoration are outside timers.
"""
from collections import Counter
from pathlib import Path
from time import perf_counter_ns, sleep
import copy
import gc
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

import try_nchwc_tail as tail
from try_tail_fusion_subsets import fuse_subset
from try_numpy_io_25rb import receiver_rows
from data.legacy_history_adapter import load_waveform_split, inspect_shard
from deployment.optional_srs_ort import BoundOptionalSrsWorkspace
from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO

ROOT = tail.ROOT
DEST = ROOT / "artifacts/results/static_ort_stack"
DEPTHWISE = ROOT / "artifacts/results/depthwise_avx2/candidate_depthwise.onnx"
CONFIGS = [
    ("dynamic_run", "dynamic", 1, False, False),
    ("dynamic_bound", "dynamic", 1, False, True),
    ("static_bound", "static", 1, False, True),
    ("static_fused_t1", "fused", 1, False, True),
    ("static_fused_t2_off", "fused", 2, False, True),
    ("static_fused_t2_on", "fused", 2, True, True),
]


def freeze_shape(model):
    """Copy the model and specialize only B=1,R=1,K=300 public dimensions."""
    result = copy.deepcopy(model)
    shapes = {"dmrs": [1,1,4,2,300], "srs": [1,1,5,300], "doppler": [1,1]}
    for value in result.graph.input:
        shape = value.type.tensor_type.shape
        del shape.dim[:]
        for size in shapes[value.name]:
            shape.dim.add().dim_value = size
    for value in result.graph.output:
        shape = value.type.tensor_type.shape
        del shape.dim[:]
        for size in (1,1,2,300,14):
            shape.dim.add().dim_value = size
    # Old intermediate annotations may refer to symbolic public dimensions.
    # Let the consuming runtime resolve them using the specialized inputs.
    del result.graph.value_info[:]
    assert [v.SerializeToString() for v in result.graph.initializer] == [
        v.SerializeToString() for v in model.graph.initializer]
    onnx.checker.check_model(result)
    return result


def options(fused=False, threads=1, spinning=False):
    """CPUExecutionProvider uses ORT pool controls, not OMP_WAIT_POLICY."""
    value = ort.SessionOptions()
    value.log_severity_level = 3
    value.intra_op_num_threads = threads
    value.inter_op_num_threads = 1
    value.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    value.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    value.add_session_config_entry("session.intra_op.allow_spinning", str(int(spinning)))
    value.add_session_config_entry("session.inter_op.allow_spinning", "0")
    value.register_custom_ops_library(str(tail.bench.DLL))
    if fused:
        value.register_custom_ops_library(str(tail.DLL))
    value.enable_mem_pattern = True
    return value


def physical_nmse(prediction, scales, truth):
    """Score normalized predictions only after restoring physical channel units."""
    value = prediction * np.concatenate(scales)[..., None]
    channel = (value[:,:,0] + 1j*value[:,:,1]).astype(np.complex128)
    truth = truth.astype(np.complex128)
    axes = tuple(range(1, truth.ndim))
    return float(np.mean(np.sum(np.abs(channel-truth)**2, axis=axes) /
                         np.maximum(np.sum(np.abs(truth)**2, axis=axes), 1e-12)))


def profile_graph(path, fused, feed, label):
    """Collect operator counts/context outside all performance measurements."""
    opts = options(fused)
    opts.enable_profiling = True
    opts.profile_file_prefix = str(DEST / f"profile_{label}")
    opts.optimized_model_filepath = str(DEST / f"profile_graph_{label}.onnx")
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    session.run(None, feed)
    profile = Path(session.end_profiling())
    del session
    events = json.loads(profile.read_text(encoding="utf-8"))
    nodes = [e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    graph = onnx.load(opts.optimized_model_filepath)
    producers = {output: n for n in graph.graph.node for output in n.output}
    consumers = {}
    for node in graph.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node.name)
    context = [{"name": n.name, "op": n.op_type,
                "producers": [producers[x].name for x in n.input if x in producers],
                "consumers": [name for x in n.output for name in consumers.get(x, [])]}
               for n in graph.graph.node if n.op_type in ("ReorderInput", "ReorderOutput", "Transpose", "BlockedTail8")]
    return {"profile": profile.name, "execution_counts": dict(Counter(e["args"]["op_name"] for e in nodes)),
            "layout_context": context,
            "top10_diagnostic_nodes": [{"name": e["name"], "op": e["args"]["op_name"], "duration_us": e["dur"]}
                                       for e in sorted(nodes, key=lambda e: e["dur"], reverse=True)[:10]]}


def main():
    """Screen six configurations on eight resident real rows in both SRS modes."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    static = freeze_shape(onnx.load(DEPTHWISE))
    onnx.save(static, DEST / "static_depthwise.onnx")
    opts = options()
    opts.optimized_model_filepath = str(DEST / "static_all.onnx")
    exporter = ort.InferenceSession(str(DEST / "static_depthwise.onnx"), opts, providers=["CPUExecutionProvider"])
    del exporter
    checks = {"layout": tail.probe_block_size()}
    inherited = onnx.load(DEST / "static_all.onnx")
    matches = tail.find_tails(inherited)
    assert len(matches) == 4
    fused = fuse_subset(inherited, matches, 15)
    onnx.save(fused, DEST / "static_fused.onnx")
    paths = {"dynamic": DEPTHWISE, "static": DEST / "static_depthwise.onnx", "fused": DEST / "static_fused.onnx"}
    shard = ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data = load_waveform_split([shard], "test", limit=8)
    info = inspect_shard(shard, "test")
    rows = {mode: receiver_rows(data, info, missing)
            for mode, missing in (("with_srs", False), ("no_srs", True))}
    target = data.target.numpy()
    amplitude = data.inputs.scale.numpy() * info["metadata"]["rms_scale"][:len(target),None,None,None].astype(np.float32)
    truth = (target[:,:,0] + 1j*target[:,:,1]) * amplitude
    prepared, scales = {}, {}
    io = OptionalSrsNumpyIO()
    for mode, observations in rows.items():
        prepared[mode], scales[mode] = [], []
        for row in observations:
            prepared[mode].append({n: a.copy() for n, a in io.prepare(*row).items()})
            scales[mode].append(io.scale.copy())
    report = {"ort": ort.__version__, "provider": "CPUExecutionProvider", "shape": {"B":1,"R":1,"K":300},
              "nmse_scope": "Physical complex output and physical truth; input-only RMS restoration; truth only used for scoring",
              "protocol": "ORT-only; 3 rotated rounds x 8 real rows/mode/config; 2 warmups/mode; 0.5s rest after each destroyed session; one live session; profiling separate",
              "limitations": "Small previously examined subset, not stable p95, blind validation or thermal measurement; no allocation-count claim",
              "checks": checks, "nodes": {"static_all":len(inherited.graph.node), "fused":len(fused.graph.node)},
              "source_sha256": hashlib.sha256(DEPTHWISE.read_bytes()).hexdigest(),
              "fusion": "Separate AVX2 epilogue, retaining native ORT/MLAS Conv; output still NCHW, not all-block NCHWc or Conv post-op",
              "timings": {}, "accuracy": {}, "profiles": {}}
    times = {mode: {c[0]: [] for c in CONFIGS} for mode in rows}
    round_values = {mode: {c[0]: [] for c in CONFIGS} for mode in rows}
    outputs = {}
    # Standard original is the numerical oracle; exclude it from latency comparisons.
    oracle_opts = ort.SessionOptions()
    oracle_opts.intra_op_num_threads = oracle_opts.inter_op_num_threads = 1
    oracle_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    oracle = ort.InferenceSession(str(ROOT / "artifacts/models/best_optional_srs.onnx"), oracle_opts,
                                  providers=["CPUExecutionProvider"])
    reference = {mode: np.concatenate([oracle.run(None, f)[0] for f in feeds]) for mode, feeds in prepared.items()}
    del oracle
    for index in range(3):
        order = CONFIGS[index:] + CONFIGS[:index]
        for name, model, threads, spinning, bound in order:
            tick = perf_counter_ns()
            session = ort.InferenceSession(str(paths[model]), options(model == "fused", threads, spinning),
                                          providers=["CPUExecutionProvider"])
            entry = BoundOptionalSrsWorkspace(session, 1, 300)
            report.setdefault("setup_ms", {}).setdefault(name, []).append((perf_counter_ns()-tick)/1e6)
            for mode in rows:
                for _ in range(2):
                    session.run(None, prepared[mode][0])
                values, actuals = [], []
                for feed in prepared[mode]:
                    for key, array in feed.items():
                        np.copyto(entry.io.feed[key], array)
                    # Packing/copy above is intentionally outside the ORT timer.
                    tick = perf_counter_ns()
                    if bound:
                        session.run_with_iobinding(entry.binding)
                        prediction = entry.io.output
                    else:
                        prediction = session.run(None, entry.io.feed)[0]
                    values.append((perf_counter_ns()-tick)/1000)
                    if index == 0:
                        actuals.append(prediction.copy())
                times[mode][name].extend(values)
                round_values[mode][name].append(float(np.median(values)))
                if index == 0:
                    actual = np.concatenate(actuals)
                    np.testing.assert_allclose(actual, reference[mode], atol=1e-5, rtol=1e-4)
                    if name != "dynamic_run":
                        np.testing.assert_array_equal(actual, outputs[f"{mode}_dynamic_run"])
                    outputs[f"{mode}_{name}"] = actual
                    old_nmse = physical_nmse(reference[mode], scales[mode], truth)
                    new_nmse = physical_nmse(actual, scales[mode], truth)
                    report["accuracy"].setdefault(mode, {})[name] = {
                        "max_abs_drift_vs_original": float(np.max(np.abs(actual-reference[mode]))),
                        "exact_vs_dynamic_depthwise": bool(np.array_equal(actual, outputs[f"{mode}_dynamic_run"])),
                        "mean_nmse_original": float(old_nmse), "mean_nmse": float(new_nmse)}
            del prediction, entry, session
            gc.collect()
            sleep(.5)
        print(f"Light round {index+1}/3 complete", flush=True)
    for mode in rows:
        report["timings"][mode] = {name: {"p50_us": float(np.median(v)), "p95_us":float(np.percentile(v,95)),
                                                       "round_p50_us": round_values[mode][name]}
                                             for name,v in times[mode].items()}
        first = outputs[f"{mode}_static_fused_t1"][:1] * scales[mode][0][...,None]
        physical = first[:,:,0] + 1j*first[:,:,1]
        outputs[f"{mode}_first_physical"] = physical
        report.setdefault("first5_physical_symbol0", {})[mode] = [[float(v.real),float(v.imag)] for v in physical[0,0,:5,0]]
    for label in ("static", "fused"):
        report["profiles"][label] = profile_graph(paths[label], label == "fused", prepared["with_srs"][0], label)
    counts = report["profiles"]["fused"]["execution_counts"]
    assert counts["BlockedTail8"] == 4 and counts["DepthwiseW2"] == 4 and counts["Conv"] == 10
    np.savez(DEST / "outputs.npz", **outputs)
    report["decision"] = "experimental_only_no_default_change"
    (DEST / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["timings"], indent=2))


if __name__ == "__main__":
    main()
