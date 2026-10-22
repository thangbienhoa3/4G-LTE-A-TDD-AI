"""Compare ORT optimization levels with receiver I/O and retained AVX2 kernels.

Artifacts are host/runtime-specific. Run after try_onnx_simplifier.py; source
models are preserved. Latency includes prepare, bound inference and restore.
"""
from collections import Counter
from time import perf_counter_ns
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

import try_depthwise_avx2 as bench
from try_onnx_simplifier import Pipeline, ROOT, SOURCE
from try_numpy_io_25rb import receiver_rows
from data.legacy_history_adapter import load_waveform_split, inspect_shard
from estimation.srs_history import pack_observations

DEST = ROOT / "artifacts/results/optional_srs_graph_optimizations"
LEVELS = {"disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
          "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
          "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
          "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}


def main():
    """Validate accuracy, saved-graph reload and dynamic shapes before timing."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    sources = {
        "simplified": ROOT / "artifacts/results/onnx_simplifier/simplified.onnx",
        "simplified_avx2": ROOT / "artifacts/results/onnx_simplifier/simplified_depthwise.onnx"}
    configs = [(f"{source}_{level}", path, level, source.endswith("avx2"))
               for source, path in sources.items() for level in LEVELS]
    configs += [("retained_avx2_all", ROOT / "artifacts/results/depthwise_avx2/candidate_depthwise.onnx", "all", True),
                ("original_all", SOURCE, "all", False)]
    pipelines, graphs = {}, {}
    for name, path, level, custom in configs:
        options = bench.options(custom)
        options.graph_optimization_level = LEVELS[level]
        saved = DEST / f"{name}.onnx"
        options.optimized_model_filepath = str(saved)
        pipelines[name] = Pipeline(onnx.load(path), custom, options)
        graph = onnx.load(saved)
        graphs[name] = {"nodes": len(graph.graph.node), "bytes": saved.stat().st_size,
                        "ops": dict(Counter(f"{n.domain or 'ai.onnx'}::{n.op_type}" for n in graph.graph.node)),
                        "setup_ms": pipelines[name].setup_ms}
    shard = ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data = load_waveform_split([shard], "test", limit=32)
    info = inspect_shard(shard, "test")
    report = {"versions": {"onnxruntime": ort.__version__, "onnx": onnx.__version__, "numpy": np.__version__},
        "source_hashes": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in {SOURCE, *sources.values(), configs[-2][1]}},
        "graphs": graphs, "modes": {}, "dynamic_checks": [],
        "protocol": "CPUExecutionProvider; 1 intra/inter thread; sequential; spinning off; NumPy reuse and CPU I/O binding; 10 warmups, 7 rotating rounds x 32 calls; total prepare/infer/restore",
        "gate": ">=2% lower p50 and lower p95, >=5/7 round wins versus retained AVX2 ALL, NMSE increase <=1% in both modes",
        "limitations": "32 previously examined 25-RB labeled rows; warm host data. Excludes disk, LS/noise/Doppler estimation, waveform generation, decoder and energy. No full/blind holdout or ISA-isolated benchmark."}
    # Saved internal ORT graphs must load on this target runtime without another
    # optimization pass. This also tests the offline deployment path explicitly.
    reloaded = {}
    for name, _, _, custom in configs:
        options = bench.options(custom)
        options.graph_optimization_level = LEVELS["disable"]
        reloaded[name] = ort.InferenceSession(str(DEST / f"{name}.onnx"), options,
                                             providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(85)
    for batch, rx, k in ((1, 1, 12), (2, 2, 48), (1, 1, 1200)):
        for missing in (False, True):
            dmrs = (rng.normal(size=(batch, rx, 2, k)) +
                    1j * rng.normal(size=(batch, rx, 2, k))).astype(np.complex64)
            mask = np.zeros((batch, rx, k), np.float32)
            if not missing:
                mask[..., ::2] = 1
            packed = pack_observations(dmrs, .01, dmrs[:, :, 0], mask, .01,
                                       np.full((batch, 1), 50, np.float32))
            feed = dict(zip(("dmrs", "srs", "doppler"), (v.numpy() for v in packed.model_args())))
            expected = pipelines["original_all"].session.run(None, feed)[0]
            for name, pipeline in pipelines.items():
                value = pipeline.session.run(None, feed)[0]
                np.testing.assert_allclose(value, expected, atol=1e-5, rtol=1e-4)
                np.testing.assert_allclose(reloaded[name].run(None, feed)[0], value, atol=1e-5, rtol=1e-4)
            report["dynamic_checks"].append([batch, rx, k, missing])
    del reloaded
    for missing in (False, True):
        rows = receiver_rows(data, info, missing)
        predictions = {n: np.concatenate([p.run(row).copy() for row in rows]) for n, p in pipelines.items()}
        amplitude = data.inputs.scale.numpy() * info["metadata"]["rms_scale"][:32, None, None, None].astype(np.float32)
        target = data.target.numpy()
        truth = ((target[:, :, 0] + 1j * target[:, :, 1]) * amplitude).astype(np.complex128)
        power = np.maximum(np.square(np.abs(truth)).sum(axis=(1, 2, 3)), 1e-12)
        accuracy = {}
        for name, value in predictions.items():
            np.testing.assert_allclose(value, predictions["original_all"], atol=1e-5, rtol=1e-4)
            accuracy[name] = {"mean_nmse": float(np.mean(np.square(np.abs(value - truth)).sum(axis=(1, 2, 3)) / power)),
                              "max_abs_drift": float(np.max(np.abs(value - predictions["original_all"])))}
        timings, rounds = {n: [] for n in pipelines}, {n: [] for n in pipelines}
        for pipeline in pipelines.values():
            for row in rows[:10]:
                pipeline.run(row)
        names = list(pipelines)
        for r in range(7):
            for name in names[r % len(names):] + names[:r % len(names)]:
                values = []
                for row in rows:
                    tick = perf_counter_ns()
                    pipelines[name].run(row)
                    values.append((perf_counter_ns() - tick) / 1e3)
                timings[name].extend(values)
                rounds[name].append(float(np.median(values)))
        results = {n: {"p50_us": float(np.median(v)), "p95_us": float(np.percentile(v, 95)),
                        "round_p50_us": rounds[n], **accuracy[n]} for n, v in timings.items()}
        base = results["retained_avx2_all"]
        for name, result in results.items():
            result["reduction_percent"] = 100 * (1 - result["p50_us"] / base["p50_us"])
            result["round_wins"] = sum(a < b for a, b in zip(rounds[name], rounds["retained_avx2_all"]))
            result["nmse_increase_percent"] = 100 * (result["mean_nmse"] / accuracy["original_all"]["mean_nmse"] - 1)
            result["passed"] = bool(result["reduction_percent"] >= 2 and result["p95_us"] < base["p95_us"]
                                    and result["round_wins"] >= 5 and result["nmse_increase_percent"] <= 1)
        report["modes"]["no_srs" if missing else "with_srs"] = results
    report["qualified_candidates"] = [n for n in pipelines if all(m[n]["passed"] for m in report["modes"].values())]
    report["decision"] = "keep_retained_avx2_all" if not report["qualified_candidates"] else "qualified_candidates_available"
    (DEST / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"nodes": {n: g["nodes"] for n, g in graphs.items()},
                      "timings": {m: {n: round(v["p50_us"], 2) for n, v in r.items()}
                                  for m, r in report["modes"].items()}, "decision": report["decision"]}, indent=2))


if __name__ == "__main__":
    main()
