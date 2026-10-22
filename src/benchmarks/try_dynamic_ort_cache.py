"""Small paced ORT-only screen; synthetic inputs, no accuracy/thermal claim."""
from pathlib import Path
from time import perf_counter_ns, sleep
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deployment.optional_srs_ort import OptionalSrsOrt


def main():
    """Compare run and cached binding, excluding packing, restoration and setup."""
    folder = ROOT / "artifacts/results/dynamic_ort_cache"
    folder.mkdir(parents=True, exist_ok=True)
    runner = OptionalSrsOrt(ROOT / "artifacts/models/best_optional_srs.onnx", max_workspaces=5)
    rng = np.random.default_rng(22)
    report = {"scope": "ORT call only, synthetic FP32 prepared inputs; no NMSE claim",
              "threads": 1, "spinning": False, "warmups_per_path": 2,
              "rounds": 3, "calls_per_round_per_path": 6,
              "pause_between_calls_s": .03, "pause_between_rounds_s": .3,
              "limitations": "Short paced screen, not a stable throughput or thermal measurement",
              "session_count": 1, "cases": []}
    saved = {}
    for r, k in ((1,12), (2,48), (1,300), (1,600), (1,1200)):
        entry = runner.workspace(r, k)
        for missing in (False, True):
            dmrs = (rng.normal(size=(1,r,2,k)) + 1j*rng.normal(size=(1,r,2,k))).astype(np.complex64)
            srs = np.ones((1,r,k), np.complex64)
            entry.io.prepare(dmrs, .01, srs, np.float32(not missing), .02, np.array([[50]],np.float32))
            paths = {"session_run": lambda: runner.session.run(None, entry.io.feed)[0],
                     "cached_binding": entry.run}
            expected = paths["session_run"]()
            actual = entry.run()
            np.testing.assert_array_equal(actual, expected)
            pointers = [a.ctypes.data for a in (*entry.io.feed.values(), entry.io.output)]
            times = {name: [] for name in paths}
            for function in paths.values():
                for _ in range(2):
                    function()
                    sleep(.03)
            for round_index in range(3):
                for _ in range(6):
                    order = list(paths) if round_index % 2 == 0 else list(reversed(paths))
                    for name in order:
                        tick = perf_counter_ns()
                        paths[name]()
                        times[name].append((perf_counter_ns()-tick)/1000)
                        sleep(.03)
                sleep(.3)
            assert pointers == [a.ctypes.data for a in (*entry.io.feed.values(), entry.io.output)]
            case = {"R": r, "K": k, "with_srs": not missing,
                    "exact_output_parity": True, "stable_buffer_addresses": True,
                    "latency_us": {name: {"p50": float(np.median(values)),
                                          "p95": float(np.percentile(values,95))}
                                   for name, values in times.items()}}
            report["cases"].append(case)
            saved[f"r{r}_k{k}_srs{int(not missing)}"] = actual.copy()
        sleep(.5)
    report["cached_shapes"] = [list(key) for key in runner._workspaces]
    np.savez(folder / "outputs.npz", **saved)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
