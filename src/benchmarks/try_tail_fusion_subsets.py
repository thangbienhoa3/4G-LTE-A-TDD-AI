"""Screen all four-block tail fusion subsets with current NumPy/bound I/O.

Keep ORT's prepared Conv weights/layout; use the existing verified AVX2 tail
DLL. Selection timings are exploratory; confirm the winner in fresh rounds.
"""
from collections import Counter
from time import perf_counter_ns
import copy
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

import try_nchwc_tail as tail
from try_onnx_simplifier import Pipeline, contract
from try_numpy_io_25rb import receiver_rows
from data.legacy_history_adapter import load_waveform_split, inspect_shard
from estimation.srs_history import pack_observations

ROOT = tail.ROOT
DEST = ROOT / "artifacts/results/tail_fusion_subsets"


def fuse_subset(model, matches, mask):
    """Fuse selected single-consumer epilogues without changing Conv or weights."""
    selected = [m for m in matches if mask & (1 << m["index"])]
    removed = {n for m in selected for n in m["remove"]}
    replacements = {m["remove"][-1]: onnx.helper.make_node(
        "BlockedTail8", m["inputs"], [m["output"]],
        name=f"BlockedTail_{m['index']}", domain="local.nchwc_tail") for m in selected}
    result = copy.deepcopy(model)
    nodes = [replacements[n.name] if n.name in replacements else n
             for n in result.graph.node if n.name not in removed or n.name in replacements]
    del result.graph.node[:]
    result.graph.node.extend(nodes)
    if selected:
        result.opset_import.append(onnx.helper.make_opsetid("local.nchwc_tail", 1))
    assert contract(result) == contract(model)
    assert [t.SerializeToString() for t in result.graph.initializer] == [
        t.SerializeToString() for t in model.graph.initializer]
    assert [n.SerializeToString() for n in result.graph.node if n.op_type == "Conv"] == [
        n.SerializeToString() for n in model.graph.node if n.op_type == "Conv"]
    onnx.checker.check_model(result)
    return result


def measure(pipelines, rows, rounds):
    """Rotate variant order and include prepare, bound inference and restoration."""
    names = list(pipelines)
    samples, medians = {n: [] for n in names}, {n: [] for n in names}
    for pipeline in pipelines.values():
        for row in rows[:10]:
            pipeline.run(row)
    for index in range(rounds):
        for name in names[index % len(names):] + names[:index % len(names)]:
            values = []
            for row in rows:
                start = perf_counter_ns()
                pipelines[name].run(row)
                values.append((perf_counter_ns() - start) / 1e3)
            samples[name].extend(values)
            medians[name].append(float(np.median(values)))
    return {n: {"p50_us": float(np.median(samples[n])),
                "p95_us": float(np.percentile(samples[n], 95)),
                "round_p50_us": medians[n]} for n in names}


def main():
    """Validate all subsets, screen both SRS modes, independently confirm one winner."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    source = ROOT / "artifacts/results/optional_srs_graph_optimizations/retained_avx2_all.onnx"
    model = onnx.load(source)
    checks = {"layout": tail.probe_block_size(), "kernel": tail.verify_tail()}
    matches = tail.find_tails(model)
    models = {str(mask): fuse_subset(model, matches, mask) for mask in range(16)}
    pipelines = {n: Pipeline(m, True, tail.options(custom=n != "0", depthwise=True))
                 for n, m in models.items()}
    shard = ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data = load_waveform_split([shard], "test", limit=32)
    info = inspect_shard(shard, "test")
    rows = {mode: receiver_rows(data, info, missing)
            for mode, missing in (("with_srs", False), ("no_srs", True))}
    report = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "ort_version": ort.__version__,
              "tail_dll_sha256": hashlib.sha256(tail.DLL.read_bytes()).hexdigest(),
              "checks": checks, "nodes": {n: len(m.graph.node) for n, m in models.items()},
              "protocol": "CPU, one thread, spinning off; NumPy reusable I/O and binding; 10 warmups; screen 3 rotated rounds x 32 rows; confirm 7 fresh rounds x 32 rows",
              "limitations": "32 previously examined 25-RB rows, warm host; subset selection may overfit timing noise. Excludes disk, waveform, receiver estimation, decoding and energy. CPU/layout-specific DLL required.",
              "screen": {}, "confirmation": {}, "dynamic_checks": []}
    for mode, inputs in rows.items():
        reference = np.concatenate([pipelines["0"].run(row).copy() for row in inputs])
        for name, pipeline in pipelines.items():
            actual = np.concatenate([pipeline.run(row).copy() for row in inputs])
            np.testing.assert_array_equal(actual, reference)
        report["screen"][mode] = measure(pipelines, inputs, 3)
    winner = min((str(i) for i in range(1, 16)), key=lambda n: sum(
        report["screen"][m][n]["p50_us"] / report["screen"][m]["0"]["p50_us"] for m in rows))
    report["selected_mask"] = int(winner)
    report["selected_blocks"] = [i for i in range(4) if int(winner) & (1 << i)]
    # Selection data is never counted as confirmation evidence.
    selected = {n: pipelines[n] for n in ("0", winner)}
    rng = np.random.default_rng(860)
    for batch, rx, k in ((1, 1, 12), (2, 2, 48), (1, 1, 1200)):
        for missing in (False, True):
            h = (rng.normal(size=(batch, rx, 2, k)) +
                 1j * rng.normal(size=(batch, rx, 2, k))).astype(np.complex64)
            mask = np.zeros((batch, rx, k), np.float32)
            if not missing:
                mask[..., ::2] = 1
            packed = pack_observations(h, .01, h[:, :, 0], mask, .01,
                                       np.full((batch, 1), 50, np.float32))
            feed = dict(zip(("dmrs", "srs", "doppler"),
                            (v.numpy() for v in packed.model_args())))
            expected = selected["0"].session.run(None, feed)[0]
            np.testing.assert_array_equal(selected[winner].session.run(None, feed)[0], expected)
            report["dynamic_checks"].append([batch, rx, k, missing])
    del pipelines
    for mode, inputs in rows.items():
        timings = measure(selected, inputs, 7)
        old, new = timings["0"], timings[winner]
        reduction = 100 * (1 - new["p50_us"] / old["p50_us"])
        wins = sum(a < b for a, b in zip(new["round_p50_us"], old["round_p50_us"]))
        report["confirmation"][mode] = {"timings": timings, "reduction_percent": reduction,
            "round_wins": wins, "exact_physical_output_parity": True,
            "passed": bool(reduction >= 2 and wins >= 5 and new["p95_us"] <= old["p95_us"])}
    report["decision"] = "candidate_for_review" if all(
        m["passed"] for m in report["confirmation"].values()) else "keep_retained_avx2"
    report["selected_ops"] = dict(Counter(n.op_type for n in models[winner].graph.node))
    onnx.save(models[winner], DEST / "candidate.onnx")
    opts = tail.options(custom=True, depthwise=True)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.enable_profiling = True
    opts.profile_file_prefix = str(DEST / "confirmation_profile")
    reloaded = ort.InferenceSession(str(DEST / "candidate.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    feed = dict(zip(("dmrs", "srs", "doppler"),
                    (v[:1].numpy() for v in data.inputs.model_args())))
    np.testing.assert_array_equal(reloaded.run(None, feed)[0],
                                  selected["0"].session.run(None, feed)[0])
    events = json.loads(open(reloaded.end_profiling(), encoding="utf-8").read())
    counts = Counter(e.get("args", {}).get("op_name") for e in events
                     if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"))
    assert counts["BlockedTail8"] == len(report["selected_blocks"])
    assert counts["Conv"] == 10 and counts["DepthwiseW2"] == 4
    report["saved_reload_exact_parity"] = True
    report["profile_execution_counts"] = dict(counts)
    (DEST / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("selected_blocks", "confirmation", "decision")}, indent=2))


if __name__ == "__main__":
    main()
