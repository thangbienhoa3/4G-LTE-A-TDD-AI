"""Replay saved LTE metrics and render the report's selected summary figure.

Run with the project Python environment. This does not rerun inference or timing.
Hashes bind the saved run to current models and all 120 test shards. NMSE is
averaged in linear units; pooled latency percentiles use individual raw calls.
"""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORT = Path(__file__).resolve().parents[1]
REPO = REPORT.parent
RUN = REPO / "artifacts/results/optional_srs_lte_full_20261101"
METHODS = ("ls", "teacher_onnx", "student_onnx")


def sha256(path):
    """Hash a file without loading full HDF5 shards into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(rows):
    """Return mean per-sample linear NMSE, dB and student/teacher change."""
    means = {name: float(np.mean([float(r[f"nmse_{name}"]) for r in rows]))
             for name in METHODS}
    assert all(np.isfinite(v) and v > 0 for v in means.values())
    return {"samples": len(rows), "linear": means,
            "db": {name: float(10 * np.log10(v)) for name, v in means.items()},
            "relative_percent": 100 * (means["student_onnx"] / means["teacher_onnx"] - 1)}


def main():
    """Check provenance, replay all accuracy points and audit raw latency."""
    saved = json.loads((RUN / "report.json").read_text(encoding="utf-8"))
    plan_path = REPO / "matlab/data/lte_benchmark/benchmark_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["complete"] and plan["total_samples"] == 54000
    assert saved["measurement"]["row_limit"] is None
    assert saved["routes"]["1200"]["workspace_mode"] == "dynamic_bound"
    assert saved["measurement"]["rounds_per_row_mode"] == 5
    assert saved["measurement"]["timing_rows_per_scenario"] == 16
    checked = []
    for entry in [*saved["data"], *saved["models"].values()]:
        path = Path(entry["path"])
        assert sha256(path) == entry["sha256"], path
        checked.append({"path": str(path.relative_to(REPO)), "sha256": entry["sha256"]})
    assert len(saved["data"]) == 120
    declared = {str((plan_path.parent / p.replace("\\", "/")).resolve()) for p in plan["files"]}
    assert declared == {str(Path(p["path"]).resolve()) for p in saved["data"]}
    assert sum(p["rows"] for p in saved["data"]) == 54000

    with (RUN / "samples.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 108000
    assert {r["K"] for r in rows} == {"1200"}
    assert len({(r["scenario"], r["mode"], r["seed_id"], r["sample_in_seed"])
                for r in rows}) == len(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scenario"], row["mode"], float(row["snr_db"])].append(row)
    assert len(grouped) == 1080 and {len(g) for g in grouped.values()} == {100}
    with (RUN / "accuracy.csv").open(encoding="utf-8", newline="") as stream:
        points = list(csv.DictReader(stream))
    assert len(points) == len(saved["accuracy"]["points"]) == 3240
    for point, recorded in zip(points, saved["accuracy"]["points"]):
        key = point["scenario"], point["mode"], float(point["snr_db"])
        value = metrics(grouped[key])
        name = point["method"]
        assert int(point["samples"]) == value["samples"]
        for field, expected in (("mean_nmse", value["linear"][name]), ("nmse_db", value["db"][name])):
            np.testing.assert_allclose(float(point[field]), expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(recorded[field], expected, rtol=1e-12, atol=1e-12)

    summary = {"run": str(RUN.relative_to(REPO)), "command": saved["command"],
               "environment": saved["environment"], "measurement": saved["measurement"],
               "routes": saved["routes"], "verified_files": checked,
               "plan_sha256": sha256(plan_path), "sources": [], "modes": {}}
    for name in ("report.json", "samples.csv", "accuracy.csv"):
        summary["sources"].append({"path": str((RUN / name).relative_to(REPO)), "sha256": sha256(RUN / name)})
    # Keep the retained 25-PRB results tied to their original per-sample errors.
    old_dir = REPO / "artifacts/results/best_optional"
    old_test = json.loads((old_dir / "distill_final_test.json").read_text(encoding="utf-8"))
    assert old_test["student_onnx_sha256"] == saved["models"]["student"]["sha256"]
    with np.load(old_dir / "distill_final_test_errors.npz") as errors:
        assert len(errors["trajectory_id"]) == 1200
        assert len(np.unique(errors["trajectory_id"])) == 150
        for model in ("teacher", "student"):
            for mode in ("with_srs", "no_srs", "mixed_srs"):
                mean = float(np.mean(errors[f"{model}/{mode}"], dtype=np.float64))
                np.testing.assert_allclose(mean, old_test["metrics"][model][mode]["mean_nmse"], rtol=1e-12)
    confirmation_path = REPO / "artifacts/results/student_fast/confirmation.json"
    confirmation = json.loads(confirmation_path.read_text(encoding="utf-8"))
    assert confirmation["source_sha256"] == saved["models"]["student"]["sha256"]
    for modes in confirmation["results"].values():
        for values in modes.values():
            assert len(values["raw_us"]) == 896
            np.testing.assert_allclose(np.percentile(values["raw_us"], [50, 95]),
                                       [values["p50_us"], values["p95_us"]], atol=1e-9)
    summary["retained_25prb"] = {"metrics": old_test["metrics"],
                                  "accuracy_gates": old_test["accuracy_gates"],
                                  "confidence_intervals_recomputed": False}
    for path in (old_dir / "distill_final_test.json", old_dir / "distill_final_test_errors.npz", confirmation_path):
        summary["sources"].append({"path": str(path.relative_to(REPO)), "sha256": sha256(path)})
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 12, "xtick.labelsize": 11, "ytick.labelsize": 11})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True, layout="constrained")
    for ax, mode, title in zip(axes, ("with_srs", "without_srs"), ("Dùng SRS", "Không dùng SRS")):
        selected = [r for r in rows if r["mode"] == mode]
        assert len(selected) == 54000
        by_scenario = {s: metrics([r for r in selected if r["scenario"] == s])
                       for s in sorted({r["scenario"] for r in selected})}
        by_snr = {snr: metrics([r for r in selected if float(r["snr_db"]) == snr])
                  for snr in range(-5, 31)}
        latency = {}
        for name in METHODS[1:]:
            raw = []
            for group in saved["latency"]:
                if group["mode"] != mode or group["method"] != name:
                    continue
                key = f"{group['scenario']}|{mode}|1200|{name}"
                calls = saved["raw_latency_us"][key]
                assert len(calls) == group["measurements"] == 80
                for field, stats in group["statistics"].items():
                    values = [call[field] for call in calls]
                    np.testing.assert_allclose(np.percentile(values, [50, 95]),
                                               [stats["p50_us"], stats["p95_us"]], atol=1e-9)
                raw.extend(call["total_us"] for call in calls)
            assert len(raw) == 1200
            p50, p95 = np.percentile(raw, [50, 95])
            latency[name] = {"calls": len(raw), "p50_us": float(p50), "p95_us": float(p95)}
        summary["modes"][mode] = {"overall": metrics(selected), "by_scenario": by_scenario,
                                  "by_snr": by_snr, "latency": latency,
                                  "scenarios_over_one_percent": sum(v["relative_percent"] > 1 for v in by_scenario.values()),
                                  "student_p50_reduction_percent": 100 * (1 - latency["student_onnx"]["p50_us"] / latency["teacher_onnx"]["p50_us"])}
        for name, label, style in zip(METHODS, ("LS + nội suy", "Teacher", "Student"), ("k--", "C0-", "C1-")):
            ax.plot(list(by_snr), [v["db"][name] for v in by_snr.values()], style,
                    label=label, linewidth=1.6)
        ax.set(title=title, xlabel="SNR (dB)", xlim=(-5, 30))
        ax.grid(alpha=.25)
        ax.legend(fontsize=11, loc="lower left")
    axes[0].set_ylabel("NMSE (dB)")
    fig.savefig(REPORT / "figures/lte_accuracy_summary.pdf")
    plt.close(fig)
    summary["checks"] = {"test_shards_hashed": 120, "model_files_hashed": 2,
                         "sample_rows": len(rows), "accuracy_points_replayed": len(points),
                         "latency_groups_replayed": len(saved["latency"]),
                         "inference_or_timing_rerun": False}
    (REPORT / "evidence/lte_results_verification.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["checks"]))
    for mode, result in summary["modes"].items():
        print(mode, result["overall"], result["latency"])


if __name__ == "__main__":
    main()
