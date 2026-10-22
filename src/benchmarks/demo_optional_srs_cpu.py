"""Small synthetic CPU demo; timings measure ORT calls, not receiver processing."""
from pathlib import Path
import argparse
import json
import sys
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
import torch
from numpy.core._multiarray_umath import __cpu_features__

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from estimation.srs_history import pack_observations


def main():
    """Save physical complex channel estimates and a simple FP32 timing report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-threads", action="store_true",
                        help="Lightweight 1-vs-4 thread comparison with graph optimizations enabled.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    warmup, runs = (5, 20) if args.compare_threads else (20, 100)
    configurations = (
        [("threads_1", ort.GraphOptimizationLevel.ORT_ENABLE_ALL, 1),
         ("threads_4", ort.GraphOptimizationLevel.ORT_ENABLE_ALL, 4)]
        if args.compare_threads else
        [("disabled", ort.GraphOptimizationLevel.ORT_DISABLE_ALL, 1),
         ("optimized", ort.GraphOptimizationLevel.ORT_ENABLE_ALL, 1)]
    )
    rng = np.random.default_rng(42)
    k = 300
    frequency = np.arange(k) / k
    channel = (np.exp(-2j * np.pi * frequency) +
               0.3 * np.exp(-6j * np.pi * frequency)).astype(np.complex64)

    def noisy(shape):
        return (channel + np.sqrt(0.01 / 2) *
                (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))).astype(np.complex64)

    dmrs = noisy((1, 1, 2, k))
    srs = noisy((1, 1, k))
    mask = np.zeros((1, 1, k), dtype=np.float32)
    mask[..., ::2] = 1
    report = {"avx2_supported": bool(__cpu_features__.get("AVX2", False)),
              "ort_version": ort.__version__, "warmup": warmup, "runs": runs,
              "spinning": False,
              "scope": "Synthetic smoke demo on host CPU; no ISA isolation or accuracy claim",
              "modes": {}}
    outputs = {}
    for mode, srs_mask in (("with_srs", mask), ("no_srs", np.zeros_like(mask))):
        packed = pack_observations(dmrs, 0.01, srs, srs_mask, 0.01,
                                   np.array([[50]], dtype=np.float32))
        feed = dict(zip(("dmrs", "srs", "doppler"),
                        (t.numpy() for t in packed.model_args())))
        variants = {}
        reference = None
        for name, level, threads in configurations:
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = level
            # Avoid keeping worker cores busy between calls on a personal PC.
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.add_session_config_entry("session.inter_op.allow_spinning", "0")
            session = ort.InferenceSession(str(ROOT / "artifacts/models/best_optional_srs.onnx"),
                                           options, providers=["CPUExecutionProvider"])
            for _ in range(warmup):
                session.run(None, feed)
            elapsed = []
            for _ in range(runs):
                start = perf_counter_ns()
                prediction = session.run(None, feed)[0]
                elapsed.append((perf_counter_ns() - start) / 1e6)
            assert prediction.shape == (1, 1, 2, k, 14)
            assert np.isfinite(prediction).all()
            if reference is None:
                reference = prediction.copy()
            else:
                np.testing.assert_allclose(prediction, reference, atol=1e-5, rtol=1e-4)
            variants[name] = {"threads": threads, "p50_ms": float(np.median(elapsed)),
                              "p95_ms": float(np.percentile(elapsed, 95)),
                              "max_abs_drift": float(np.max(np.abs(prediction - reference)))}
            del session
        physical = prediction * packed.scale.numpy()[..., None]
        complex_output = physical[:, :, 0] + 1j * physical[:, :, 1]
        outputs[mode] = complex_output
        report["modes"][mode] = {"normalized_output_shape": list(prediction.shape),
                                 "complex_output_shape": list(complex_output.shape),
                                 "first_5_subcarriers_symbol0": [
                                     [float(v.real), float(v.imag)] for v in complex_output[0, 0, :5, 0]],
                                 "timings": variants,
                                 "speedup": variants[configurations[0][0]]["p50_ms"] / variants[configurations[1][0]]["p50_ms"]}
    destination = ROOT / "artifacts/results" / (
        "optional_srs_threads_demo" if args.compare_threads else "optional_srs_cpu_demo")
    destination.mkdir(parents=True, exist_ok=True)
    np.savez(destination / "channel_outputs.npz", **outputs)
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
