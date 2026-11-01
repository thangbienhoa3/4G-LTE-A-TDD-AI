"""Reproducible physical-input accuracy and CPU latency on LTE pilot-only sweeps.

Accept only the validated MATLAB benchmark generator and its completed plan.
No waveform reconstruction, model training, or synthetic accuracy data is used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort

from data.lte_benchmark import inspect_benchmark
from data.legacy_history_adapter import ABSOLUTE_COMB
from deployment.optional_srs_ort import OptionalSrsOrt
from estimation.channel_contract import PILOT_SYMBOL_INDICES


def sha256(path: Path) -> str:
    """Hash the exact file used, in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_nmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Sum over Rx, subcarrier and symbol; reject zero-energy physical targets."""
    if estimate.shape != truth.shape or estimate.ndim != 4 or estimate.shape[0] != 1:
        raise ValueError("Expected matching complex [1,R,K,14] arrays")
    if not np.isfinite(estimate).all() or not np.isfinite(truth).all():
        raise ValueError("Non-finite channel")
    power = float(np.sum(np.abs(truth.astype(np.complex128)) ** 2))
    if power == 0:
        raise ValueError("Zero-energy target: NMSE is undefined")
    return float(np.sum(np.abs(estimate.astype(np.complex128) - truth) ** 2) / power)


def ls_grid(h_dmrs: np.ndarray) -> np.ndarray:
    """Linearly interpolate LS at DMRS symbols 3/10, clamping outside them."""
    first, last = PILOT_SYMBOL_INDICES
    weight = np.clip((np.arange(14, dtype=np.float32) - first) / (last - first), 0, 1)
    return (h_dmrs[:, :, 0, :, None] * (1 - weight)
            + h_dmrs[:, :, 1, :, None] * weight).astype(np.complex64)


def physical_row(x: np.ndarray, y: np.ndarray, metadata: dict, comb: np.ndarray):
    """Undo stored input-only RMS scaling; retain measured SRS REs only."""
    rms = np.float32(metadata["rms_scale"])
    k = x.shape[1]
    dmrs = np.ascontiguousarray((x[0] + 1j * x[1]).T[None, None] * rms, dtype=np.complex64)
    srs = np.zeros((1, 1, k), np.complex64)
    mask = np.zeros((1, 1, k), np.float32)
    srs[0, 0, comb] = (x[2, comb, 0] + 1j * x[3, comb, 0]) * rms
    mask[0, 0, comb] = 1
    noise = np.float32(metadata["noise_variance_scaled"]) * rms * rms
    doppler = np.array([[metadata["doppler_hz"]]], np.float32)
    truth = np.ascontiguousarray((y[0] + 1j * y[1])[None, None] * rms, dtype=np.complex64)
    return (dmrs, noise, srs, mask, noise, doppler), truth


def validate_pilot_batch(x: np.ndarray, metadata: dict, comb: np.ndarray) -> None:
    """Verify pilot-only feature order, scale and measured-comb interpolation."""
    if x.dtype != np.float32 or x.ndim != 4 or x.shape[1:] != (7, 1200, 2):
        raise ValueError("Expected pilot-only float32 [B,7,1200,2]")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite observations")
    np.testing.assert_array_equal(x[:, 2:4, :, 0], x[:, 2:4, :, 1])
    np.testing.assert_allclose(x[:, 4], np.broadcast_to(((metadata["snr_db"] + 5) / 35)[:, None, None], x[:, 4].shape),
                               rtol=0, atol=1e-6)
    np.testing.assert_allclose(x[:, 5], np.broadcast_to((metadata["doppler_hz"] / 300)[:, None, None], x[:, 5].shape),
                               rtol=0, atol=1e-6)
    np.testing.assert_allclose(x[:, 6], np.broadcast_to(((metadata["srs_age_ms"] - 1) / 9)[:, None, None], x[:, 6].shape),
                               rtol=0, atol=1e-6)
    mid = comb[:-1] + 1
    np.testing.assert_allclose(x[:, 2:4, mid, 0],
                               (x[:, 2:4, comb[:-1], 0] + x[:, 2:4, comb[1:], 0]) / 2,
                               rtol=3e-6, atol=1e-6)
    power = np.mean(x[:, 0] ** 2 + x[:, 1] ** 2, axis=(1, 2))
    np.testing.assert_allclose(power, 1, rtol=0, atol=1e-4)


def checked_shards(data: Path, limit: int | None):
    """Validate every selected shard before creating benchmark output."""
    if not data.is_dir():
        raise FileNotFoundError(f"Required benchmark directory is absent: {data}")
    plan_path = data / "benchmark_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if (plan.get("complete") is not True or plan.get("plan", {}).get("kind") != "lte_siso_ce_balanced_snr_sweep"
            or plan.get("waveform_kind") != "pilot_only"):
        raise ValueError("Incomplete or unsupported LTE benchmark plan")
    declared = [data / Path(name.replace("\\", "/")) for name in plan["files"]]
    actual = sorted(data.rglob("test_*.h5"))
    if not declared or set(declared) != set(actual):
        raise ValueError("Benchmark plan/file inventory mismatch")
    result = []
    for path in sorted(declared):
        metadata = inspect_benchmark(path)
        info = {"metadata": metadata, "count": len(metadata["snr_db"]),
                "width": 1200, "local_comb": ABSOLUTE_COMB,
                "source": "pilot_only LTE benchmark generator"}
        with h5py.File(path, "r") as source:
            scenario = json.loads(source.attrs["benchmark_scenario"])
        declared_scenario = next((item for item in plan["plan"]["scenarios"]
                                  if item["relative_directory"] == path.parent.name), None)
        if (declared_scenario is None or scenario["Profile"] != declared_scenario["profile"]
                or float(scenario["DopplerHz"]) != float(declared_scenario["doppler_hz"])
                or not np.isin(metadata["snr_db"], plan["plan"]["options"]["SNRdB"]).all()):
            raise ValueError(f"Scenario/plan mismatch: {path}")
        result.append((path, info))
        if limit is not None:
            break
    return result


def benchmark_call(entry, observations):
    """Time prepare, ORT and restore separately and the whole call directly."""
    start = perf_counter_ns()
    entry.io.prepare(*observations)
    prepared = perf_counter_ns()
    entry.run()
    inferred = perf_counter_ns()
    entry.io.restore()
    restored = perf_counter_ns()
    return {"prepare_us": (prepared - start) / 1000,
            "inference_us": (inferred - prepared) / 1000,
            "restore_us": (restored - inferred) / 1000,
            "total_us": (restored - start) / 1000}


def summarize(values: list[dict]) -> dict:
    return {key: {"p50_us": float(np.percentile([v[key] for v in values], 50)),
                  "p95_us": float(np.percentile([v[key] for v in values], 95))}
            for key in ("prepare_us", "inference_us", "restore_us", "total_us")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("matlab/data/lte_benchmark"))
    parser.add_argument("--teacher", type=Path, default=Path("artifacts/models/best_optional_srs.onnx"))
    parser.add_argument("--student", type=Path, default=Path("artifacts/models/best_optional_student.onnx"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/results/optional_srs_physical"))
    parser.add_argument("--rows", type=int, default=None, help="Smoke limit; omit for all rows")
    parser.add_argument("--timing-rows-per-scenario", type=int, default=16,
                        help="Physical rows timed in each scenario; all rows still scored")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if (args.rows is not None and args.rows < 1 or args.rounds < 1
            or args.warmup < 0 or args.timing_rows_per_scenario < 1):
        parser.error("rows/rounds/timing rows must be positive; warmup must be nonnegative")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    shards = checked_shards(args.data, args.rows)
    for model in (args.teacher, args.student):
        if not model.is_file():
            raise FileNotFoundError(model)
    teacher = OptionalSrsOrt(args.teacher, optimize_student=False)
    student = OptionalSrsOrt(args.student, optimize_student=False)
    optimized = OptionalSrsOrt(args.student)
    runners = {"teacher_onnx": teacher, "student_onnx": student}
    records, timings = [], defaultdict(list)
    provenance, routes, seen = [], {}, set()
    timed_rows = defaultdict(int)
    total = 0
    for path, info in shards:
        provenance.append({"path": str(path.resolve()), "sha256": sha256(path),
                           "rows": info["count"], "K": info["width"],
                           "source": info["source"]})
        k = info["width"]
        entries = {name: runner.workspace(1, k) for name, runner in runners.items()}
        fast_entry = optimized.workspace(1, k)
        executor = (optimized.optimization_mode == "static_avx2_executor_bound"
                    and fast_entry.session is optimized._static_session)
        route = "executor" if executor else "fallback_excluded"
        routes[str(k)] = {"route": route, "workspace_mode": optimized.optimization_mode if executor else "dynamic_bound",
                          "runner_capability": optimized.optimization_mode,
                          "reason": optimized.optimization_reason}
        if executor:
            entries["student_executor"] = fast_entry
        with h5py.File(path, "r") as source:
            for start in range(0, info["count"], 32):
                stop = min(start + 32, info["count"])
                if args.rows is not None:
                    stop = min(stop, start + args.rows - total)
                if stop <= start:
                    break
                xs = source["X_input"][start:stop]
                ys = source["Y_target"][start:stop]
                block_metadata = {name: values[start:stop] for name, values in info["metadata"].items()}
                validate_pilot_batch(xs, block_metadata, info["local_comb"])
                if not np.isfinite(ys).all():
                    raise ValueError("Non-finite target")
                for offset, x in enumerate(xs):
                    index = start + offset
                    metadata = {name: values[index] for name, values in info["metadata"].items()}
                    identity = (path.parent.name, int(metadata["seed_id"]),
                                int(metadata["sample_in_seed"]))
                    if identity in seen:
                        raise ValueError(f"Duplicate seed/sample: {identity}")
                    seen.add(identity)
                    observation, truth = physical_row(x, ys[offset],
                                                      metadata, info["local_comb"])
                    if truth.shape != (1, 1, k, 14):
                        raise ValueError(f"Unsupported target shape: {truth.shape}")
                    scenario = path.parent.name
                    for mode in ("with_srs", "without_srs"):
                        row = observation if mode == "with_srs" else (
                            observation[0], observation[1], np.zeros_like(observation[2]),
                            np.zeros_like(observation[3]), observation[4], observation[5])
                        errors = {"ls": sample_nmse(ls_grid(row[0]), truth)}
                        predictions = {}
                        for name, entry in entries.items():
                            predictions[name] = entry.infer(*row).copy()
                            errors[name] = sample_nmse(predictions[name], truth)
                        if executor:
                            drift = float(np.max(np.abs(predictions["student_executor"]
                                                        - predictions["student_onnx"])))
                        else:
                            drift = None
                        records.append({"scenario": scenario, "mode": mode,
                                        "snr_db": float(metadata["snr_db"]), "K": k,
                                        "seed_id": identity[1], "sample_in_seed": identity[2],
                                        **{f"nmse_{name}": value for name, value in errors.items()},
                                        "executor_max_abs_drift": drift})
                        if timed_rows[scenario] < args.timing_rows_per_scenario:
                            for _ in range(args.warmup):
                                for entry in entries.values():
                                    entry.infer(*row)
                            names = list(entries)
                            for round_index in range(args.rounds):
                                for name in names[round_index % len(names):] + names[:round_index % len(names)]:
                                    timings[(scenario, mode, k, name)].append(benchmark_call(entries[name], row))
                    timed_rows[scenario] += 1
                    total += 1
        if args.rows is not None and total >= args.rows:
            break
    if not records:
        raise ValueError("No samples were evaluated")
    args.output.mkdir(parents=True)
    with (args.output / "samples.csv").open("w", newline="", encoding="utf-8") as dest:
        fields = list(dict.fromkeys(key for record in records for key in record))
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    points = []
    for (scenario, mode, k, snr), group in sorted(_groups(records).items()):
        for name in ("ls", "teacher_onnx", "student_onnx"):
            mean = float(np.mean([row[f"nmse_{name}"] for row in group]))
            points.append({"scenario": scenario, "mode": mode, "K": k,
                           "snr_db": snr, "method": name, "samples": len(group),
                           "mean_nmse": mean, "nmse_db": float(10 * np.log10(mean)) if mean > 0 else None})
    with (args.output / "accuracy.csv").open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    latency = [{"scenario": scenario, "mode": mode, "K": k, "method": name,
                "measurements": len(values), "statistics": summarize(values)}
               for (scenario, mode, k, name), values in sorted(timings.items())]
    for scenario, mode, k in sorted({(r["scenario"], r["mode"], r["K"]) for r in records}):
        selected = [p for p in points if (p["scenario"], p["mode"], p["K"]) == (scenario, mode, k)]
        fig, ax = plt.subplots(layout="constrained")
        for name in ("ls", "teacher_onnx", "student_onnx"):
            curve = [p for p in selected if p["method"] == name]
            ax.plot([p["snr_db"] for p in curve], [p["nmse_db"] for p in curve], marker="o", label=name)
        ax.set(xlabel="SNR (dB)", ylabel="NMSE (dB)", title=f"{scenario} | {mode} | K={k}")
        ax.legend(); ax.grid(alpha=.3)
        for extension in ("png", "svg"):
            fig.savefig(args.output / f"accuracy_{scenario}_{mode}_K{k}.{extension}", dpi=160)
        plt.close(fig)
        selected_latency = [r for r in latency if (r["scenario"], r["mode"], r["K"]) == (scenario, mode, k)]
        fig, ax = plt.subplots(layout="constrained")
        ax.bar([r["method"] for r in selected_latency],
               [r["statistics"]["total_us"]["p50_us"] for r in selected_latency])
        ax.set(ylabel="End-to-end p50 (µs)", title=f"{scenario} | {mode} | K={k}")
        ax.tick_params(axis="x", labelrotation=15)
        for extension in ("png", "svg"):
            fig.savefig(args.output / f"latency_{scenario}_{mode}_K{k}.{extension}", dpi=160)
        plt.close(fig)
    report = {"command": " ".join(sys.argv), "data": provenance,
              "models": {"teacher": {"path": str(args.teacher.resolve()), "sha256": sha256(args.teacher)},
                         "student": {"path": str(args.student.resolve()), "sha256": sha256(args.student)}},
              "bundle": {p.name: sha256(p) for p in sorted((args.student.parent / "student_cpu").glob("*")) if p.is_file()},
              "routes": routes, "environment": {"cpu": platform.processor(), "os": platform.platform(),
                  "python": platform.python_version(), "numpy": np.__version__, "onnxruntime": ort.__version__},
              "measurement": {"boundary": "contiguous physical arrays already in Python memory through restored physical complex64 output",
                              "excludes": "file I/O, MATLAB transfer, session setup, warmup, receiver LS formation",
                              "row_limit": args.rows,
                              "timing_rows_per_scenario": args.timing_rows_per_scenario,
                              "rounds_per_row_mode": args.rounds, "warmup_per_row_mode": args.warmup,
                              "threads": 1, "spinning": False, "output_buffers": "reused, caller consumes before next call"},
              "latency": latency, "raw_latency_us": {"|".join(map(str, key)): values for key, values in timings.items()},
              "accuracy": {"definition": "mean of per-sample linear NMSE, then 10 log10; sum over Rx,K,14; zero target rejected",
                           "points": points,
                           "max_executor_drift": max((r["executor_max_abs_drift"] for r in records if r["executor_max_abs_drift"] is not None), default=None),
                           "max_executor_nmse_delta": max((abs(r["nmse_student_executor"] - r["nmse_student_onnx"])
                                for r in records if "nmse_student_executor" in r), default=None)},
              "limitations": ["Only validated LTE pilot-only benchmark shards accepted", "Oracle simulation noise and Doppler",
                              "Missing SRS is a mask ablation", "No accuracy claim for fallback as executor"]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (args.output / "README.md").write_text(
        "# Optional-SRS physical benchmark\n\nRun: `" + report["command"] + "`\n\n"
        "See `report.json`, `samples.csv`, `accuracy.csv` and PNG/SVG figures. "
        "Latency is prepare + ORT + restore measured end to end; p50/p95 use raw calls. "
        "NMSE sums over Rx, subcarrier and symbol per sample, averages linear ratios by SNR, then converts to dB. "
        "LS is linear in time between DMRS symbols 3 and 10, clamped outside. "
        "Input is audited pilot-divided physical LS; SRS uses measured comb only.\n", encoding="utf-8")
    print(f"Wrote {args.output}: {total} rows, {len(points)} accuracy points, {len(latency)} latency groups")


def _groups(records: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in records:
        groups[(row["scenario"], row["mode"], row["K"], row["snr_db"])].append(row)
    return groups


if __name__ == "__main__":
    main()
