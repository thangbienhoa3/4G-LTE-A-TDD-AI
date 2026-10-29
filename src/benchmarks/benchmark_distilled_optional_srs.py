"""Fair host replay of sealed student latency, including shared NumPy receiver I/O."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnxruntime as ort
import torch

from data.legacy_history_adapter import load_waveform_split
from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO
from estimation.distill_optional_srs import paired_benchmark
from estimation.experiment_srs_history import cpu_session, sha256


def receiver_rows(data, missing):
    """Recover contiguous receiver observations in the current normalized units.

    Both models start from the exact same boundary. A fresh input-only RMS is
    calculated by the shared receiver workspace and restored after inference.
    These are validation observations, never training or model selection by test.
    """
    rows = []
    for index in range(len(data.target)):
        d, s, f = (v[index:index + 1].numpy() for v in data.inputs.model_args())
        rows.append((np.ascontiguousarray(d[:, :, 0] + 1j * d[:, :, 1]), d[:, :, 2].copy(),
                     np.ascontiguousarray(s[:, :, 0] + 1j * s[:, :, 1]),
                     np.zeros_like(s[:, :, 2]) if missing else s[:, :, 2].copy(),
                     s[:, :, 3].copy(), f.copy()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=Path("artifacts/models/best_optional_srs.onnx"))
    parser.add_argument("--legacy-student", type=Path, default=Path("artifacts/models/best_student.onnx"))
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/data/pusch_payload_rb025"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=1000)
    args = parser.parse_args()
    if not args.output.parent.is_dir() or args.runs < 100:
        parser.error("Use an existing output directory and at least 100 timing repetitions.")
    torch.set_num_threads(1)
    data = load_waveform_split(sorted(args.data_dir.glob("val_*.h5")), "val", limit=32)
    paths = {"teacher": args.teacher, "student": args.student, "legacy_best_student": args.legacy_student}
    sessions = {name: cpu_session(path) for name, path in paths.items()}
    report = {"environment": {"platform": platform.platform(), "processor": platform.processor(), "ort": ort.__version__,
        "provider": "CPUExecutionProvider", "threads": {"intra": 1, "inter": 1}, "dtype": "float32",
        "batch": 1, "rx": 1, "K": int(data.inputs.dmrs.shape[-1])},
        "sha256": {name: sha256(path) for name, path in paths.items()}, "modes": {},
        "scope": "32 validation observations; latency only. No test selection or accuracy claim from timing rows."}
    for missing in (False, True):
        mode = "no_srs" if missing else "with_srs"
        d, s, f = (v[:1].contiguous().numpy() for v in data.inputs.model_args())
        feed = {"dmrs": d, "srs": np.zeros_like(s) if missing else s, "doppler": f}
        legacy = data.legacy[:1].contiguous().numpy().copy()
        if missing:
            legacy[:, 2:4] = 0
            legacy[:, 6] = 0
        feeds = {"teacher": feed, "student": feed,
                 "legacy_best_student": {sessions["legacy_best_student"].get_inputs()[0].name: legacy}}
        backend = paired_benchmark(sessions, feeds, args.runs)
        rows = receiver_rows(data, missing)
        names = ("teacher", "student")
        workspaces = {name: OptionalSrsNumpyIO(data.inputs.dmrs.shape[-1]) for name in names}

        def pipeline(name, row):
            workspace = workspaces[name]
            prediction = sessions[name].run(None, workspace.prepare(*row))[0]
            return workspace.restore(prediction)

        # Validate this receiver boundary against each model's original feed.
        drift = {}
        for name in names:
            expected = sessions[name].run(None, feed)[0]
            actual = pipeline(name, rows[0]).copy()
            expected_complex = expected[:, :, 0] + 1j * expected[:, :, 1]
            drift[name] = float(np.max(np.abs(actual - expected_complex)))
            np.testing.assert_allclose(actual, expected_complex, atol=1e-5, rtol=1e-4)
            for row in rows[:10]:
                pipeline(name, row)
        values, round_medians = {name: [] for name in names}, {name: [] for name in names}
        for round_index in range(9):
            for name in names[round_index % 2:] + names[:round_index % 2]:
                samples = []
                for row in rows:
                    start = time.perf_counter_ns()
                    pipeline(name, row)
                    samples.append((time.perf_counter_ns() - start) / 1000)
                values[name].extend(samples)
                round_medians[name].append(float(np.median(samples)))
        total = {name: {"p50_us": float(np.median(v)), "p95_us": float(np.percentile(v, 95)),
                        "round_p50_us": round_medians[name]} for name, v in values.items()}
        report["modes"][mode] = {"session_run": backend, "prepare_run_restore": total,
            "receiver_boundary_max_abs_drift": drift,
            "session_speedup_p50": backend["teacher"]["p50_us"] / backend["student"]["p50_us"],
            "session_speedup_p95": backend["teacher"]["p95_us"] / backend["student"]["p95_us"],
            "pipeline_speedup_p50": total["teacher"]["p50_us"] / total["student"]["p50_us"],
            "pipeline_round_wins": sum(a < b for a, b in zip(round_medians["student"], round_medians["teacher"]))}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
