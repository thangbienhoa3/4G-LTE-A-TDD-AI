"""Full available 25-RB test regression for the unchanged-weight executor.

Inputs never include targets; targets are used only after inference for scoring.
This previously examined simulation dataset is not a blind holdout or OTA test.
"""
import hashlib
import json
import numpy as np
import onnxruntime as ort
import torch

from benchmark_student_fast import DEST, LIBRARY, SOURCE, real_inputs, session
from data.legacy_history_adapter import inspect_shard
from deployment.optional_srs_ort import BoundOptionalSrsWorkspace
from benchmarks.optional_student_support import options


def main():
    """Require exact normalized/physical output and identical per-row NMSE."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    feeds, scales, truth = real_inputs(1200)
    info = inspect_shard(SOURCE.parents[1] / "data/pusch_payload_rb025/test_rb025_part0001.h5", "test")
    reference = ort.InferenceSession(str(SOURCE), options(), providers=["CPUExecutionProvider"])
    candidate = session(DEST / "executor.onnx", LIBRARY)
    entry = BoundOptionalSrsWorkspace(candidate, 1, 300)
    report = {"source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "model_sha256": hashlib.sha256((DEST / "executor.onnx").read_bytes()).hexdigest(),
              "library_sha256": hashlib.sha256(LIBRARY.read_bytes()).hexdigest(),
              "ort": ort.__version__, "rows_per_mode": len(truth), "modes": {},
              "scope": "Full available previously examined 25-RB simulation test; no training or checkpoint selection"}
    for mode, rows in feeds.items():
        errors = []
        for i, feed in enumerate(rows):
            for name, array in feed.items():
                np.copyto(entry.io.feed[name], array)
            expected = reference.run(None, feed)[0]
            candidate.run_with_iobinding(entry.binding)
            actual = entry.io.output
            np.testing.assert_array_equal(actual, expected, err_msg=f"{mode}, row {i}")
            normalized = actual * scales[mode][i][..., None]
            expected_physical = expected * scales[mode][i][..., None]
            np.testing.assert_array_equal(normalized, expected_physical)
            channel = (normalized[:, :, 0] + 1j * normalized[:, :, 1]).astype(np.complex128)
            target = truth[i:i+1].astype(np.complex128)
            errors.append(float(np.sum(np.abs(channel-target)**2) / max(np.sum(np.abs(target)**2), 1e-12)))
        errors = np.array(errors)
        masks = {"all": np.ones(len(errors), bool),
                 "snr_below_0": info["metadata"]["snr_db"][:len(errors)] < 0,
                 "doppler_at_least_200": info["metadata"]["doppler_hz"][:len(errors)] >= 200}
        report["modes"][mode] = {"exact_normalized_output": True, "exact_physical_output": True,
            "max_abs_drift": 0., "per_row_nmse_change": 0.,
            "cohorts": {name: {"rows": int(mask.sum()), "mean_nmse": float(errors[mask].mean()),
                               "relative_nmse_change": 0.} for name, mask in masks.items() if mask.any()}}
        print(mode, len(errors), float(errors.mean()), "exact", flush=True)
    (DEST / "full_parity.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
