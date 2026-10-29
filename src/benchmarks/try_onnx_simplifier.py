"""Screen simplification with retained ORT, depthwise AVX2 and NumPy I/O optimizations.

Run from the project venv. Candidate files never overwrite the source model.
Latency includes receiver packing, bound CPU inference and physical restoration.
"""
from pathlib import Path
from time import perf_counter_ns
import copy
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import onnxsim
import torch

import try_depthwise_avx2 as bench
from try_numpy_io_25rb import receiver_rows
from data.legacy_history_adapter import load_waveform_split, inspect_shard
from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO
from estimation.srs_history import pack_observations

ROOT = bench.ROOT
DEST = ROOT / "artifacts/results/onnx_simplifier"
SOURCE = ROOT / "artifacts/models/best_optional_srs.onnx"


def contract(model):
    """Serialize public input/output types, shapes and metadata for preservation checks."""
    return ([v.SerializeToString() for v in model.graph.input],
            [v.SerializeToString() for v in model.graph.output],
            {v.key: v.value for v in model.metadata_props if not v.key.startswith("onnxsim.")})


class Pipeline:
    """One in-flight 25-RB PUSCH with reusable CPU inputs and bound output."""

    def __init__(self, model, custom, session_options=None):
        tick = perf_counter_ns()
        self.session = ort.InferenceSession(model.SerializeToString(),
                                            session_options if session_options is not None else bench.options(custom),
                                            providers=["CPUExecutionProvider"])
        self.io = OptionalSrsNumpyIO()
        self.binding = self.session.io_binding()
        for name, value in self.io.feed.items():
            self.binding.bind_cpu_input(name, value)
        self.output = ort.OrtValue.ortvalue_from_numpy(self.io.output)
        self.binding.bind_ortvalue_output(self.session.get_outputs()[0].name, self.output)
        self.setup_ms = (perf_counter_ns() - tick) / 1e6

    def run(self, row):
        """Return aliased physical complex64 [1,R,K,14]; consume before reuse."""
        self.io.prepare(*row)
        self.session.run_with_iobinding(self.binding)
        return self.io.restore(self.io.output)


def main():
    """Gate promotion on numerical parity and repeated full-pipeline timing."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    original = onnx.load(SOURCE)
    shard = ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data = load_waveform_split([shard], "test", limit=32)
    info = inspect_shard(shard, "test")
    feed = dict(zip(("dmrs", "srs", "doppler"),
                    (v[:1].numpy() for v in data.inputs.model_args())))
    # test_input_shapes only supplies checker examples; it must not freeze dynamic axes.
    simplified, checked = onnxsim.simplify(
        original, check_n=1, test_input_shapes={k: list(v.shape) for k, v in feed.items()},
        input_data=feed)
    if not checked:
        raise RuntimeError("onnxsim validation failed")
    assert contract(original) == contract(simplified), "Public contract changed"
    assert original.ir_version == simplified.ir_version
    assert {v.domain: v.version for v in original.opset_import} == {
        v.domain: v.version for v in simplified.opset_import}
    onnx.checker.check_model(simplified)
    onnx.save(simplified, DEST / "simplified.onnx")
    previous = onnx.load(ROOT / "artifacts/results/depthwise_avx2/candidate_depthwise.onnx")
    replacements = {n.name.removesuffix("_AVX2"): n for n in previous.graph.node
                    if n.domain == "local.depthwise"}
    combined = copy.deepcopy(simplified)
    replaced = []
    for node in combined.graph.node:
        if node.name in replacements:
            replacement = replacements[node.name]
            assert node.op_type == "Conv" and list(node.input) == list(replacement.input)
            assert list(node.output) == list(replacement.output)
            replaced.append(node.name)
            node.CopyFrom(replacement)
    assert len(replaced) == len(replacements) == 4
    combined.opset_import.append(onnx.helper.make_opsetid("local.depthwise", 1))
    onnx.checker.check_model(combined)
    onnx.save(combined, DEST / "simplified_depthwise.onnx")
    models = {"ort": original, "simplified": simplified,
              "avx2": previous, "simplified_avx2": combined}
    pipelines = {n: Pipeline(m, n in ("avx2", "simplified_avx2")) for n, m in models.items()}
    # Check several legal dynamic allocations independently of the fixed-size workspace.
    rng = np.random.default_rng(84)
    dynamic_checks = []
    for batch, receivers, width in ((1, 1, 12), (2, 2, 48), (1, 1, 1200)):
        for missing in (False, True):
            h = (rng.normal(size=(batch, receivers, 2, width)) +
                 1j * rng.normal(size=(batch, receivers, 2, width))).astype(np.complex64)
            srs = h[:, :, 0].copy()
            mask = np.zeros(srs.shape, np.float32)
            if not missing:
                mask[..., ::2] = 1
            packed = pack_observations(h, .01, srs, mask, .01,
                                       np.full((batch, 1), 50, np.float32))
            inputs = dict(zip(feed, (v.numpy() for v in packed.model_args())))
            reference = pipelines["ort"].session.run(None, inputs)[0]
            for p in pipelines.values():
                prediction = p.session.run(None, inputs)[0]
                np.testing.assert_allclose(prediction, reference, atol=1e-5, rtol=1e-4)
            dynamic_checks.append([batch, receivers, width, missing])
    report = {"source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "versions": {"onnx": onnx.__version__, "onnxsim": onnxsim.__version__,
                           "onnxruntime": ort.__version__, "numpy": np.__version__},
              "nodes": {n: len(m.graph.node) for n, m in models.items()},
              "bytes": {n: len(m.SerializeToString()) for n, m in models.items()},
              "setup_ms": {n: p.setup_ms for n, p in pipelines.items()},
              "dynamic_checks": dynamic_checks, "modes": {},
              "protocol": "CPU, 1 thread, ORT ALL, spinning off; NumPy reuse + I/O binding; 10 warmups, 7 rotating rounds x 32 calls; prepare/infer/restore included",
              "promotion_gate": "Both modes: >=2% lower total p50, lower p95, >=5/7 round wins versus retained AVX2 pipeline; NMSE relative increase <=1%",
              "limitations": "32 previously examined 25-RB rows; dynamic checks synthetic. Excludes disk, waveform/LS estimation, decoder and energy; no full-test accuracy claim."}
    for missing in (False, True):
        rows = receiver_rows(data, info, missing)
        predictions = {n: np.concatenate([p.run(row).copy() for row in rows])
                       for n, p in pipelines.items()}
        np.testing.assert_array_equal(predictions["simplified"], predictions["ort"])
        np.testing.assert_array_equal(predictions["simplified_avx2"], predictions["avx2"])
        amplitude = data.inputs.scale.numpy() * info["metadata"]["rms_scale"][:32, None, None, None].astype(np.float32)
        target = data.target.numpy()
        truth = ((target[:, :, 0] + 1j * target[:, :, 1]) * amplitude).astype(np.complex128)
        power = np.maximum(np.square(np.abs(truth)).sum(axis=(1, 2, 3)), 1e-12)
        errors, drift = {}, {}
        for name, prediction in predictions.items():
            np.testing.assert_allclose(prediction, predictions["ort"], atol=1e-5, rtol=1e-4)
            errors[name] = float(np.mean(np.square(np.abs(prediction - truth)).sum(axis=(1, 2, 3)) / power))
            drift[name] = float(np.max(np.abs(prediction - predictions["ort"])))
        timings = {n: [] for n in pipelines}
        rounds = {n: [] for n in pipelines}
        for p in pipelines.values():
            for row in rows[:10]:
                p.run(row)
        names = list(pipelines)
        for r in range(7):
            for name in names[r % 4:] + names[:r % 4]:
                values = []
                for row in rows:
                    tick = perf_counter_ns()
                    pipelines[name].run(row)
                    values.append((perf_counter_ns() - tick) / 1e3)
                timings[name].extend(values)
                rounds[name].append(float(np.median(values)))
        latency = {n: {"p50_us": float(np.median(v)), "p95_us": float(np.percentile(v, 95)),
                       "round_p50_us": rounds[n]} for n, v in timings.items()}
        base, candidate = latency["avx2"], latency["simplified_avx2"]
        reduction = 100 * (1 - candidate["p50_us"] / base["p50_us"])
        wins = sum(a < b for a, b in zip(rounds["simplified_avx2"], rounds["avx2"]))
        increase = 100 * (errors["simplified_avx2"] / errors["ort"] - 1)
        mode = "no_srs" if missing else "with_srs"
        report["modes"][mode] = {"latency": latency, "mean_nmse": errors, "max_abs_drift": drift,
            "reduction_percent": reduction, "winning_rounds": wins, "nmse_increase_percent": increase,
            "passed": bool(reduction >= 2 and candidate["p95_us"] < base["p95_us"] and wins >= 5 and increase <= 1)}
        print(mode, json.dumps(report["modes"][mode]), flush=True)
    report["decision"] = ("promote_simplified_avx2" if all(m["passed"] for m in report["modes"].values())
                          else "keep_previous_avx2")
    (DEST / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Decision:", report["decision"], flush=True)


if __name__ == "__main__":
    main()
