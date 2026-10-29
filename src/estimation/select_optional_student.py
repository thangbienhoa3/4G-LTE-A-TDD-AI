"""Seal one candidate from all validation-only KD searches before test evaluation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from data.legacy_history_adapter import load_waveform_split
from estimation.distill_optional_srs import mode_errors, paired_benchmark, relative_gate, write_json
from estimation.experiment_srs_history import cpu_session, run_history, sha256


class OnnxEstimator(torch.nn.Module):
    """CPU V3 callable for scoring the deployed graph, with boundary validation."""

    def __init__(self, session):
        super().__init__()
        self.session = session

    def forward(self, dmrs, srs, doppler):
        return run_history(self.session, (dmrs, srs, doppler))


def main():
    """Require validation cluster CI plus same-host p50/p95 >=2x before selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=Path("artifacts/models/best_optional_srs.pt"))
    parser.add_argument("--teacher-onnx", type=Path, default=Path("artifacts/models/best_optional_srs.onnx"))
    parser.add_argument("--timing-runs", type=int, default=1000)
    args = parser.parse_args()
    output = Path(str(args.prefix) + "_search.json")
    if (not output.parent.is_dir() or output.exists()
            or "drive" in [p.lower() for p in output.resolve().parts]):
        parser.error("Use a fresh prefix inside an existing local directory outside Drive.")
    torch.set_num_threads(1)
    reports = [json.loads(p.read_text()) for p in args.reports]
    teacher_hash, onnx_hash = sha256(args.teacher), sha256(args.teacher_onnx)
    for report in reports:
        if (report["teacher_sha256"] != teacher_hash or report["teacher_onnx_sha256"] != onnx_hash
                or report["test_used"]):
            raise ValueError("Search teacher/export mismatch or test-selected search.")
        for name, expected in report["data_sha256"].items():
            if sha256(args.data_dir / Path(name).name) != expected:
                raise ValueError("Search data changed before sealing.")
    val = load_waveform_split(sorted(args.data_dir.glob("val_*.h5")), "val")
    teacher_session = cpu_session(args.teacher_onnx)
    reference = mode_errors(OnnxEstimator(teacher_session), val.inputs.model_args(), val.target, 32)
    candidates = [dict(candidate) for report in reports for candidate in report["candidates"]]
    seen = set()
    for candidate in candidates:
        prefix = candidate["prefix"]
        if prefix in seen:
            raise ValueError("Duplicate candidate prefix across searches.")
        seen.add(prefix)
        path = Path(prefix + ".onnx")
        if sha256(path) != candidate["onnx_sha256"]:
            raise ValueError("Candidate ONNX changed before sealing.")
        # Remeasure potentially qualifying candidates only; do not spend extra
        # CPU scoring candidates already rejected by their truth validation.
        candidate["sealed_eligible"] = False
        if candidate["training"]["best_worst_val_ratio"] > 1.01:
            continue
        session = cpu_session(path)
        errors = mode_errors(OnnxEstimator(session), val.inputs.model_args(), val.target, 32)
        gates = {key: relative_gate(errors[key], reference[key], seeds=val.trajectory_ids) for key in errors}
        feed = {key: value[:1].contiguous().numpy() for key, value in
                zip(("dmrs", "srs", "doppler"), val.inputs.model_args())}
        timings = {}
        for mode in ("with_srs", "no_srs"):
            available = dict(feed)
            if mode == "no_srs":
                available["srs"] = feed["srs"].copy()
                available["srs"].fill(0)
            timings[mode] = paired_benchmark({"teacher": teacher_session, "student": session},
                {"teacher": available, "student": available}, args.timing_runs)
        speed_pass = all(t["teacher"][key] / t["student"][key] >= 2
                         for t in timings.values() for key in ("p50_us", "p95_us"))
        candidate.update(validation_ci=gates, sealed_timing_by_mode=timings,
                         sealed_eligible=all(g["passed"] for g in gates.values()) and speed_pass)
        print(json.dumps({"candidate": prefix, "validation_ci": gates, "timing": timings}), flush=True)
    eligible = [v for v in candidates if v["sealed_eligible"]]
    selected = min(eligible, key=lambda v: max(t["student"]["p50_us"] for t in v["sealed_timing_by_mode"].values())) if eligible else min(
        candidates, key=lambda v: v["training"]["best_worst_val_ratio"])
    result = {"selected": selected["prefix"], "selection_passed": bool(eligible), "test_used": False,
              "criterion": "fastest candidate passing paired seed validation CI <=1% in all modes and >=2x p50/p95 CPU speed",
              "candidates": candidates, "teacher_sha256": teacher_hash, "teacher_onnx_sha256": onnx_hash,
              "data_sha256": reports[0]["data_sha256"], "source_search_sha256": {str(p): sha256(p) for p in args.reports}}
    write_json(output, result)
    print(json.dumps({"SEALED": selected["prefix"], "validation_pass": bool(eligible)}), flush=True)


if __name__ == "__main__":
    main()
