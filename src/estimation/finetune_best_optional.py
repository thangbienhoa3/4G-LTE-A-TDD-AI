"""Bounded fine-tuning of best with optional SRS; test only after selection."""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from data.legacy_history_adapter import load_waveform_split, split_seed_ids
from data.srs_history_data import synthetic_split
from estimation.best_optional_srs import BestOptionalSRS, load_best_optional
from estimation.channel_ops import build_model_from_checkpoint
from estimation.experiment_srs_history import (
    export_history, nmse, paired_interval, sha256, train, validate_seed_splits,
    cpu_session, run_history,
)
from estimation.srs_history import CONTRACT_FINGERPRINT


@torch.inference_mode()
def errors(model, data, batch_size, missing=False):
    """Return CPU per-row FP32 NMSE for paired seed-cluster comparisons."""
    device = next(model.parameters()).device
    model.eval()
    result = []
    for start in range(0, len(data.target), batch_size):
        d, s, f = (v[start:start + batch_size].to(device) for v in data.inputs.model_args())
        result.append(nmse(model(d, torch.zeros_like(s) if missing else s, f),
                           data.target[start:start + batch_size].to(device)).cpu())
    return torch.cat(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/models/best.pt"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--initial-checkpoint", type=Path, help="Continue adapted weights with a fresh optimizer.")
    parser.add_argument("--noise-jitter-db-max", type=float, default=0.)
    parser.add_argument("--phase-augmentation", action="store_true")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-train-seconds", type=float, default=600)
    parser.add_argument("--srs-dropout", type=float, default=.75)
    parser.add_argument("--missing-validation-weight", type=float, default=.75)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--smoke", action="store_true", help="Small synthetic feasibility run; no accuracy claim.")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a fresh output directory to preserve prior evidence.")
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.freeze_epochs < 0:
        parser.error("Invalid epoch/batch/patience/freeze configuration.")
    if any(not np.isfinite(v) or v <= 0 for v in (args.learning_rate, args.max_train_seconds)):
        parser.error("Learning rate and budget must be finite and positive.")
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in (args.srs_dropout, args.missing_validation_weight)):
        parser.error("Dropout and validation weight must lie in [0,1].")
    if not np.isfinite(args.noise_jitter_db_max) or args.noise_jitter_db_max < 0:
        parser.error("Noise degradation bound must be finite and nonnegative.")
    if not args.smoke and not args.data_dir:
        parser.error("Supply --data-dir for audited waveform training or explicit --smoke.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; refusing CPU fallback.")
    wall = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    best, _ = build_model_from_checkpoint(checkpoint)
    model = BestOptionalSRS(best)
    if args.initial_checkpoint:
        model = load_best_optional(args.initial_checkpoint)
    initial = copy.deepcopy(model).eval()
    paths = {s: sorted(args.data_dir.glob(f"{s}_*.h5")) for s in ("train", "val", "test")} if args.data_dir else {}
    if args.smoke:
        training, validation = synthetic_split(32, 72, 1000000), synthetic_split(16, 72, 2000000)
        test_ids = list(range(3000000, 3000016))
    else:
        if any(not p for p in paths.values()):
            raise ValueError("Missing waveform split shards.")
        training, validation = (load_waveform_split(paths[s], s) for s in ("train", "val"))
        test_ids = split_seed_ids(paths["test"], "test")
    validate_seed_splits(training.trajectory_ids, validation.trajectory_ids, test_ids)
    args.output_dir.mkdir(parents=True)
    model.to(args.device)
    stats, _ = train(model, training, validation, args)
    model.cpu().eval()
    # Architecture metadata is separate from the V3 compact checkpoint schema.
    backbone_checkpoint = {k: v for k, v in checkpoint.items() if k in (
        "model", "config", "input_contract", "feature_spec", "feature_names", "feature_spec_fingerprint")}
    out = args.output_dir
    torch.save({"model_variant": "best_optional_srs", "contract_fingerprint": CONTRACT_FINGERPRINT,
                "model": model.state_dict(), "backbone_checkpoint": backbone_checkpoint,
                "source_sha256": sha256(args.checkpoint), "resume_supported": False}, out / "best_optional.pt")
    restored = load_best_optional(out / "best_optional.pt")
    example = tuple(v[:2] for v in validation.inputs.model_args())
    with torch.inference_mode():
        torch.testing.assert_close(model(*example), restored(*example), rtol=0, atol=0)
    export_history(model, example, out / "best_optional.onnx")
    session = cpu_session(out / "best_optional.onnx")
    with torch.inference_mode():
        parity = max(float((model(d, s, f) - run_history(session, (d, s, f))).abs().max())
                     for d, s, f in (example, (example[0], torch.zeros_like(example[1]), example[2])))
    if parity > 1e-5:
        raise ValueError(f"ONNX parity failed: {parity}")
    test = synthetic_split(16, 72, 3000000) if args.smoke else load_waveform_split(paths["test"], "test")
    all_errors, metrics, intervals = {}, {}, {}
    for missing in (False, True):
        mode = "no_srs" if missing else "with_srs"
        before = errors(initial, test, args.batch_size, missing)
        after = errors(model, test, args.batch_size, missing)
        baseline = []
        for start in range(0, len(test.target), args.batch_size):
            x = test.legacy[start:start + args.batch_size].clone()
            if missing:
                x[:, 2:4], x[:, 6] = 0, 0
            with torch.inference_mode():
                prediction = best.eval()(x)[:, None]
                if test.provenance["kind"] == "audited_waveform_v2":
                    prediction = prediction / test.inputs.scale[start:start + args.batch_size, :, None]
                baseline.append(nmse(prediction, test.target[start:start + args.batch_size]))
        baseline = torch.cat(baseline)
        for name, values in (("best_original", baseline), ("adapted_initial", before), ("finetuned", after)):
            key = f"{name}/{mode}"
            all_errors[key] = values.numpy()
            metrics[key] = {"mean_nmse": float(values.mean()), "nmse_db": float(10 * values.mean().log10())}
        intervals[mode] = paired_interval(after - baseline, test.trajectory_ids)
    np.savez_compressed(out / "errors.npz", trajectory_id=np.asarray(test.trajectory_ids, dtype=np.int64),
                        **all_errors)
    report = {"training": stats, "metrics": metrics, "paired_linear_delta_ci95_vs_best": intervals,
              "onnx_max_abs_drift": parity, "parameters": sum(p.numel() for p in model.parameters()),
              "source_checkpoint_sha256": sha256(args.checkpoint), "onnx_sha256": sha256(out / "best_optional.onnx"),
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "data": {"train": training.provenance, "val": validation.provenance, "test": test.provenance},
              "samples": {"train": len(training.target), "val": len(validation.target), "test": len(test.target),
                          "independent_test_seeds": len(set(test.trajectory_ids))},
              "initial_checkpoint_sha256": sha256(args.initial_checkpoint) if args.initial_checkpoint else None,
              "source_sha256": {str(p): sha256(p) for p in sorted(Path('src').rglob('*.py'))},
              "data_sha256": {str(p): sha256(p) for ps in paths.values() for p in ps},
              "environment": {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None},
              "wall_seconds": time.perf_counter() - wall,
              "limitations": ["Synthetic smoke is not waveform accuracy" if args.smoke else "Previously examined test; not blind holdout",
                              "No BLER or real missing-SRS capture", "Oracle simulated Doppler/noise", "No billing or energy measurement",
                              "Warm-start changes features; initial output is not equivalent to best", "One seed; no promotion claim"]}
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
