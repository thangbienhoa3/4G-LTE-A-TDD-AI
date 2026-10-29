"""Light main-runner latency screen on LTE 25/50/75/100 RB grids.

K=12*RB at 15 kHz SCS (TS 36.211 5.2.3); channel bandwidth mapping from
TS 36.101 table 5.6-1. Synthetic receiver observations test latency/parity,
not waveform compliance, channel accuracy, or measured SRS allocations.
"""
from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gc
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns, sleep

import numpy as np
import onnxruntime as ort

from deployment.optional_srs_ort import OptionalSrsOrt

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ((5, 25), (10, 50), (15, 75), (20, 100))


def observations(k, missing, seed):
    """Return contiguous complex64 physical observations without padding/tiling."""
    rng = np.random.default_rng(seed)
    dmrs = (rng.normal(size=(1,1,2,k)) + 1j*rng.normal(size=(1,1,2,k))).astype(np.complex64)
    srs = (rng.normal(size=(1,1,k)) + 1j*rng.normal(size=(1,1,k))).astype(np.complex64)
    return dmrs, .01, srs, float(not missing), .02, np.array([[150]], np.float32)


def main():
    """Measure three short rounds, two inputs and eight calls per round/config/mode."""
    source = ROOT / "artifacts/models/best_optional_student.onnx"
    report = {
        "model": str(source.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "environment": {"ort": ort.__version__, "python": platform.python_version(),
                        "cpu": platform.processor(), "platform": platform.platform()},
        "protocol": {"batch": 1, "receivers": 1, "precision": "FP32", "threads": 1,
                     "provider": "CPUExecutionProvider", "spinning": False,
                     "rounds": 3, "inputs_per_mode": 2, "warmup_per_input": 3,
                     "calls_per_round_input": 8, "calls_per_config_mode": 48,
                     "rest_seconds_between_modes": .2,
                     "scope": "ORT calls only; excludes prepare/restore, copies, setup, parity",
                     "input": "Seeded synthetic physical observations; no padding or tiling",
                     "limits": "Short latency screen; p95 uncertain; no accuracy/full-test/thermal claim"},
        "standards": {
            "bandwidth": "https://etsi.org/deliver/etsi_ts/136100_136199/136101/08.10.00_60/ts_136101v081000p.pdf",
            "resource_block": "https://www.etsi.org/deliver/etsi_ts/136200_136299/136211/19.01.00_60/ts_136211v190100p.pdf"},
        "results": []}
    for mhz, rb in CONFIGS:
        k = rb * 12
        runner = OptionalSrsOrt(source)
        entry = runner.workspace(1, k)
        route = runner.optimization_mode if entry.session is not runner.session else "dynamic_bound"
        result = {"channel_mhz": mhz, "rb": rb, "subcarriers": k, "route": route,
                  "output_shape": [1,1,2,k,14], "modes": {}}
        for missing, mode in ((False, "with_srs"), (True, "no_srs")):
            inputs = [observations(k, missing, 400+i) for i in range(2)]
            samples = {"dynamic_run": [], "main_bound": []}
            round_medians = {name: [] for name in samples}
            max_drift = 0.
            exact = True
            for round_id in range(3):
                round_samples = {name: [] for name in samples}
                for obs in inputs:
                    feed = entry.io.prepare(*obs)
                    expected = runner.session.run(None, feed)[0]
                    actual = entry.run()
                    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
                    exact = exact and np.array_equal(actual, expected)
                    max_drift = max(max_drift, float(np.max(np.abs(actual-expected))))
                    functions = [("dynamic_run", lambda: runner.session.run(None, feed)),
                                 ("main_bound", entry.run)]
                    if round_id % 2:
                        functions.reverse()
                    for name, fn in functions:
                        for _ in range(3):
                            fn()
                        for _ in range(8):
                            tick = perf_counter_ns()
                            fn()
                            round_samples[name].append((perf_counter_ns()-tick)/1000)
                for name, values in round_samples.items():
                    samples[name].extend(values)
                    round_medians[name].append(float(np.median(values)))
                sleep(.1)
            timings = {name: {"p50_us": float(np.median(v)),
                              "p95_us": float(np.percentile(v,95)),
                              "round_p50_us": round_medians[name], "raw_us": v}
                       for name, v in samples.items()}
            result["modes"][mode] = {"exact_output_parity": bool(exact),
                "max_abs_drift": max_drift, "timings": timings,
                "speedup_p50": timings["dynamic_run"]["p50_us"] / timings["main_bound"]["p50_us"]}
            sleep(.2)
        report["results"].append(result)
        print(f"{rb} RB / K={k}: {route}; " + "; ".join(
            f'{m} p50={v["timings"]["main_bound"]["p50_us"]:.2f} us'
            for m, v in result["modes"].items()), flush=True)
        del entry, runner
        gc.collect()
        sleep(.3)
    output = ROOT / "artifacts/results/optional_student_rb_light.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
