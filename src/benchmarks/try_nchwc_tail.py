"""Inherit ORT's prepared NCHWc Conv; screen a fused residual/FiLM epilogue.

Bounded one-thread runs. No original model or previous DLL is overwritten.
"""
from pathlib import Path
from time import perf_counter, perf_counter_ns
from collections import Counter
import copy
import hashlib
import json

import numpy as np
from numpy.core._multiarray_umath import __cpu_features__
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort
import torch

import try_depthwise_avx2 as bench
from try_depthwise_fma import measure_pipeline, pipeline
from data.legacy_history_adapter import load_waveform_split, inspect_shard

ROOT = bench.ROOT
DEST = ROOT / "artifacts/results/nchwc_tail"
DLL = DEST / "tail.dll"


def options(custom=False, depthwise=False):
    """One thread, no spinning, optional experimental libraries."""
    result = bench.options(depthwise)
    if custom:
        result.register_custom_ops_library(str(DLL))
    result.log_severity_level = 3
    return result


def session(model, custom=False, depthwise=False):
    """Time DLL registration and runtime graph/weight preparation separately."""
    start = perf_counter_ns()
    s = ort.InferenceSession(model.SerializeToString(), options(custom, depthwise), providers=["CPUExecutionProvider"])
    return s, (perf_counter_ns() - start) / 1e6


def new_model(nodes, inputs, output, shape, name):
    """Build an API-compatible small graph with explicit IR/opsets."""
    model = helper.make_model(helper.make_graph(nodes, name, inputs,
        [helper.make_tensor_value_info(output, TensorProto.FLOAT, shape)]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft.nchwc", 1),
                       helper.make_opsetid("local.nchwc_tail", 1)])
    model.ir_version = 9
    return model


def probe_block_size():
    """Verify installed ORT's exact block-eight byte order, rather than assuming AVX2 implies it."""
    x = np.arange(8 * 3 * 2, dtype=np.float32).reshape(1, 8, 3, 2)
    graph = new_model([helper.make_node("ReorderInput", ["x"], ["packed"], domain="com.microsoft.nchwc")],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))],
        "packed", [None, None, None, None], "layout_probe")
    packed = session(graph)[0].run(None, {"x": x})[0]
    expected = np.ascontiguousarray(x.reshape(1, 1, 8, 6).transpose(0, 1, 3, 2)).reshape(x.shape)
    if packed.shape != x.shape or not np.array_equal(packed, expected):
        raise RuntimeError("Installed ORT does not use the required verified NCHWc block-eight layout")
    return {"block_size": 8, "byte_order_matches_runtime": True}


def tail_model(shape, custom):
    """Equivalent four-node ORT reference and single fused epilogue boundaries."""
    gshape = [shape[0], shape[1], 1, 1]
    inputs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, s)
              for n, s in (("packed", shape), ("skip", shape), ("gain", gshape), ("beta", gshape))]
    if custom:
        nodes = [helper.make_node("BlockedTail8", ["packed", "skip", "gain", "beta"], ["y"],
                                  name="fused_tail", domain="local.nchwc_tail")]
    else:
        nodes = [helper.make_node("ReorderOutput", ["packed"], ["plain"], name="unpack",
                                  domain="com.microsoft.nchwc", channels=shape[1]),
                 helper.make_node("Add", ["skip", "plain"], ["sum"], name="residual"),
                 helper.make_node("Mul", ["sum", "gain"], ["scaled"], name="film_mul"),
                 helper.make_node("Add", ["scaled", "beta"], ["y"], name="film_add")]
    return new_model(nodes, inputs, "y", shape, "tail_screen")


def verify_tail():
    """Exact FP32 checks against both original operations and NumPy, including tails."""
    rng = np.random.default_rng(17)
    for n, c, h, w in ((1,8,1,1), (2,16,3,2), (2,32,7,2), (1,32,300,2), (2,16,301,2)):
        shape = [n,c,h,w]
        x = rng.normal(size=shape).astype(np.float32)
        packed = np.ascontiguousarray(x.reshape(n,c//8,8,h*w).transpose(0,1,3,2)).reshape(shape)
        skip = rng.normal(size=shape).astype(np.float32)
        gain = rng.normal(size=[n,c,1,1]).astype(np.float32)
        beta = rng.normal(size=[n,c,1,1]).astype(np.float32)
        inputs = {"packed": packed, "skip": skip, "gain": gain, "beta": beta}
        expected = (skip + x) * gain + beta
        for custom in (False, True):
            result = session(tail_model(shape, custom), custom)[0].run(None, inputs)[0]
            np.testing.assert_array_equal(result, expected)
    return {"cases": 5, "exact_fp32_parity": True}


def find_tails(model):
    """Match full graph context; reject fusion if any removed intermediate has another user."""
    names = {n.name: n for n in model.graph.node}
    producer = {o: n for n in model.graph.node for o in n.output}
    use_count = Counter(i for n in model.graph.node for i in n.input)
    matches = []
    for index in range(4):
        add = names[f"/blocks.{index}/Add"]
        mul = names[f"/Mul_{5+index}"]
        end = names[f"/Add_{3+2*index}"]
        reorder = producer[add.input[1]]
        conv = producer[reorder.input[0]]
        assert reorder.op_type == "ReorderOutput" and conv.domain == "com.microsoft.nchwc"
        assert conv.op_type == "Conv" and len(conv.input) == 3
        assert mul.input[0] == add.output[0] and end.input[0] == mul.output[0]
        assert all(use_count[n.output[0]] == 1 for n in (reorder, add, mul))
        matches.append({"index": index, "remove": [reorder.name, add.name, mul.name, end.name],
            "conv_name": conv.name, "inputs": [reorder.input[0], add.input[0], mul.input[1], end.input[1]],
            "output": end.output[0]})
    return matches


def main():
    """Profile-derived fusion, gate isolated gains, then bounded full-model/pipeline checks."""
    start = perf_counter()
    if not __cpu_features__.get("AVX2", False):
        raise RuntimeError("AVX2 CPU required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = {"threads": 1, "spinning": False, "ort_version": ort.__version__,
        "layout_probe": probe_block_size(), "kernel_checks": verify_tail(),
        "bottleneck": "Separate reorder/residual/multiply/add materialize and traverse NCHW intermediates",
        "proposal": "Retain ORT native NCHWc Conv and its exact prepared weights; fuse four epilogue nodes into one AVX2 pass",
        "isolated_gate": ">=5% lower copied-I/O median, lower p95, >=4/5 winning rounds",
        "promotion_gate": "Full measured pipeline >=2% lower median and >=4/5 wins, p95 no worse, mean NMSE relative increase <=1% in BOTH modes",
        "isolated": {}, "full_model": None}
    source = ROOT / "artifacts/models/best_optional_srs.onnx"
    report["original_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    # Export the baseline from the installed runtime: inherit actual NCHWc layout and packing.
    previous = ROOT / "artifacts/results/depthwise_avx2/candidate_depthwise.onnx"
    export_opts = options(depthwise=True)
    export_opts.optimized_model_filepath = str(DEST / "inherited_ort.onnx")
    exporter = ort.InferenceSession(str(previous), export_opts, providers=["CPUExecutionProvider"])
    del exporter
    model = onnx.load(export_opts.optimized_model_filepath)
    matches = find_tails(model)
    test_path = ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data = load_waveform_split([test_path], "test", limit=32)
    capture = copy.deepcopy(model)
    declared = {v.name: v for v in [*model.graph.input, *model.graph.output, *model.graph.value_info]}
    captures = list(dict.fromkeys(name for match in matches for name in match["inputs"]))
    for name in captures:
        # Optimized internal tensor shapes may not be declared: keep shape symbolic.
        capture.graph.output.append(copy.deepcopy(declared[name]) if name in declared else
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [None,None,None,None]))
    feed = dict(zip(("dmrs","srs","doppler"), (v[:1].numpy() for v in data.inputs.model_args())))
    capture_session, _ = session(capture, depthwise=True)
    captured = dict(zip(captures, capture_session.run(captures, feed)))
    del capture_session
    selected = []
    for match in matches:
        inputs = dict(zip(("packed","skip","gain","beta"),
                          (np.ascontiguousarray(captured[n]) for n in match["inputs"])))
        shape = list(inputs["skip"].shape)
        sessions = {"ort_tail": session(tail_model(shape, False))[0],
                    "fused": session(tail_model(shape, True), True)[0]}
        expected = sessions["ort_tail"].run(None, inputs)[0]
        actual = sessions["fused"].run(None, inputs)[0]
        np.testing.assert_array_equal(actual, expected)
        total = bench.measure(sessions, [inputs], True, True)
        old, new = total["ort_tail"], total["fused"]
        wins = sum(c < o for c,o in zip(new["round_p50_us"],old["round_p50_us"]))
        reduction = 100 * (1-new["p50_us"]/old["p50_us"])
        passed = reduction >= 5 and new["p95_us"] < old["p95_us"] and wins >= 4
        report["isolated"][str(match["index"])] = {"copied_io_total": total,
            "latency_reduction_percent": reduction, "winning_rounds": wins, "passed": bool(passed)}
        if passed:
            selected.append(match)
        print("Block",match["index"],"tail reduction %",round(reduction,2),"pass",bool(passed),flush=True)
        del sessions
    if selected:
        removed = {n for m in selected for n in m["remove"]}
        replacements = {m["remove"][3]: helper.make_node("BlockedTail8", m["inputs"], [m["output"]],
            name=f"BlockedTail_{m['index']}", domain="local.nchwc_tail") for m in selected}
        candidate = copy.deepcopy(model)
        nodes = []
        for n in candidate.graph.node:
            if n.name in replacements:
                nodes.append(replacements[n.name])
            elif n.name not in removed:
                nodes.append(n)
        del candidate.graph.node[:]
        candidate.graph.node.extend(nodes)
        candidate.opset_import.append(helper.make_opsetid("local.nchwc_tail",1))
        onnx.checker.check_model(candidate)
        onnx.save(candidate,DEST/"candidate_nchwc_tail.onnx")
        # Prove that every native Conv and all prepared initializer bytes are retained.
        native_before = [n.SerializeToString() for n in model.graph.node if n.op_type=="Conv"]
        native_after = [n.SerializeToString() for n in candidate.graph.node if n.op_type=="Conv"]
        assert native_before == native_after
        assert [t.SerializeToString() for t in model.graph.initializer] == [t.SerializeToString() for t in candidate.graph.initializer]
        full = {"selected_blocks":[m["index"] for m in selected], "native_convs_unchanged":True,
                "prepared_initializers_unchanged":True,"test_rows":32,"setup_ms":{},"modes":{}}
        sessions = {}
        for name,m,custom,dw in (("original",onnx.load(source),False,False),
                                 ("previous",model,False,True),("fused",candidate,True,True)):
            sessions[name],full["setup_ms"][name] = session(m,custom,dw)
        saved = {}
        info = inspect_shard(test_path,"test")
        for missing in (False,True):
            mode = "no_srs" if missing else "with_srs"
            feeds = []
            for i in range(32):
                arrays = [np.ascontiguousarray(v[i:i+1].numpy()) for v in data.inputs.model_args()]
                if missing: arrays[1] = np.zeros_like(arrays[1])
                feeds.append(dict(zip(("dmrs","srs","doppler"),arrays)))
            predictions = {n:np.concatenate([s.run(None,f)[0] for f in feeds]) for n,s in sessions.items()}
            truth = data.target.numpy().astype(np.float64)
            axes = tuple(range(1,truth.ndim))
            errors = {}
            for n,p in predictions.items():
                assert p.shape == truth.shape and np.isfinite(p).all()
                np.testing.assert_allclose(p,predictions["original"],atol=1e-5,rtol=1e-4)
                errors[n]=float(np.mean(np.square(p.astype(np.float64)-truth).sum(axis=axes)/
                                       np.maximum(np.square(truth).sum(axis=axes),1e-12)))
                saved[f"{mode}_{n}"]=p
            np.testing.assert_array_equal(predictions["fused"],predictions["previous"])
            total = bench.measure(sessions,feeds,True,True)
            pipeline_times = measure_pipeline(sessions,missing,data.legacy.numpy(),info)
            old,new = pipeline_times["previous"],pipeline_times["fused"]
            wins=sum(c<o for c,o in zip(new["round_p50_us"],old["round_p50_us"]))
            reduction=100*(1-new["p50_us"]/old["p50_us"])
            drift=100*(errors["fused"]/errors["original"]-1)
            physical=pipeline(sessions["fused"],0,missing,data.legacy.numpy(),info)
            saved[f"{mode}_first_physical_channel"]=physical
            full["modes"][mode]={"model_with_io_copies":total,"pipeline":pipeline_times,"mean_nmse":errors,
                "nmse_relative_increase_percent":drift,"exact_parity_vs_previous":True,
                "max_abs_output_drift_vs_original":float(np.max(np.abs(predictions["fused"]-predictions["original"]))),
                "pipeline_reduction_percent":reduction,"winning_rounds":wins,
                "first5_physical_channel_symbol0_re_im":[[float(v.real),float(v.imag)] for v in physical[0,0,:5,0]],
                "passed":bool(reduction>=2 and wins>=4 and new["p95_us"]<=old["p95_us"] and drift<=1)}
        np.savez(DEST/"outputs.npz",**saved)
        # Profile separate from performance timing and verify native Conv/fusion execution.
        opts=options(True,True)
        opts.enable_profiling=True
        opts.profile_file_prefix=str(DEST/"fused_profile")
        ps=ort.InferenceSession(candidate.SerializeToString(),opts,providers=["CPUExecutionProvider"])
        ps.run(None,feeds[0])
        events=json.loads(Path(ps.end_profiling()).read_text())
        counts=Counter(e.get("args",{}).get("op_name") for e in events if e.get("cat")=="Node")
        assert counts["BlockedTail8"]==len(selected) and counts["Conv"]==len(native_before)
        full["profile_counts"]=dict(counts)
        report["full_model"]=full
        report["decision"]="candidate_for_consideration" if all(m["passed"] for m in full["modes"].values()) else "keep_previous_pending_evidence"
    else:
        report["decision"]="reject_no_integration"
    report["wall_seconds"]=perf_counter()-start
    report["limitations"]="Warm-data one-thread short screen; 32 previously examined test rows, not a full/blind holdout. Pipeline excludes disk, waveform generation, LS/noise/Doppler estimation, decoding and energy. Optimized artifact is CPU/layout-specific."
    (DEST/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("Decision",report["decision"],"seconds",report["wall_seconds"],flush=True)
    if report["full_model"]: print(json.dumps(report["full_model"],indent=2))


if __name__=="__main__":
    main()
