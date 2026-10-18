"""Train a bounded v3 smoke experiment and compare the actual legacy ONNX.

Run from the repository root. Test data is used only after checkpoint selection
on validation. Synthetic results are feasibility evidence, not LTE conformance.
"""

from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import copy
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from data.srs_history_data import ExperimentData, load_legacy_holdout, load_raw_archive, synthetic_split
from data.legacy_history_adapter import load_waveform_split, split_seed_ids
from estimation.channel_model import sample_nmse
from estimation.channel_ops import build_model_from_checkpoint, save_checkpoint
from estimation.history_channel_model import HistoryChannelEstimator, load_history_checkpoint
from estimation.srs_history import CONTRACT, CONTRACT_FINGERPRINT, validate_inputs


def sha256(path: Path) -> str:
    """Fingerprint source checkpoints and exports without loading entire files."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cpu_session(path: Path) -> ort.InferenceSession:
    """Use one CPU thread for comparable, warmed inference measurements."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def export_history(model: HistoryChannelEstimator, args: tuple, path: Path) -> None:
    """Export a separate v3 model; never replace the deployed student file."""
    model.eval()
    torch.onnx.export(
        model, args, str(path), input_names=["dmrs", "srs", "doppler"], output_names=["channel"],
        dynamic_axes={"dmrs": {0: "batch", 1: "rx", 4: "subcarriers"},
                      "srs": {0: "batch", 1: "rx", 2: "history", 4: "subcarriers"},
                      "doppler": {0: "batch"}, "channel": {0: "batch", 1: "rx", 3: "subcarriers"}},
        opset_version=17, dynamo=False,
    )
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {"contract_fingerprint": CONTRACT_FINGERPRINT,
                                        "input_contract": CONTRACT["name"]})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


def run_history(session: ort.InferenceSession, args: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Validate the Python boundary and execute the versioned ONNX inputs."""
    validate_inputs(*args)
    if session.get_modelmeta().custom_metadata_map.get("contract_fingerprint") != CONTRACT_FINGERPRINT:
        raise ValueError("ONNX history contract fingerprint mismatch.")
    feeds = {name: value.contiguous().numpy() for name, value in zip(("dmrs", "srs", "doppler"), args)}
    output = session.run(None, feeds)[0]
    if not np.isfinite(output).all():
        raise ValueError("Non-finite history ONNX output.")
    return torch.from_numpy(output)


def nmse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Average Rx branches within each trajectory; retain per-trajectory errors."""
    b, r = target.shape[:2]
    return sample_nmse(prediction.reshape(b * r, *target.shape[2:]),
                       target.reshape(b * r, *target.shape[2:])).reshape(b, r).mean(1)


@torch.inference_mode()
def validation_score(model: HistoryChannelEstimator, data: ExperimentData, batch_size: int) -> float:
    """Compute validation NMSE without modifying BatchNorm statistics."""
    model.eval()
    device = next(model.parameters()).device
    errors = []
    for start in range(0, len(data.target), batch_size):
        args = tuple(v[start:start + batch_size].to(device) for v in data.inputs.model_args())
        errors.append(nmse(model(*args), data.target[start:start + batch_size].to(device)))
    return float(torch.cat(errors).mean())


def train(model: HistoryChannelEstimator, train_data: ExperimentData, val_data: ExperimentData,
          args: argparse.Namespace) -> tuple[dict, dict]:
    """Warm the new input interface, then fine-tune with early stopping/time cap."""
    if set(train_data.trajectory_ids) & set(val_data.trajectory_ids):
        raise ValueError("Training and validation trajectory seeds overlap.")
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)
    best = validation_score(model, val_data, args.batch_size)
    initial = best
    best_state, best_optimizer = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())
    rows, stale, best_epoch = [], 0, -1
    timer = time.perf_counter()
    for epoch in range(args.epochs):
        frozen = epoch < args.freeze_epochs
        for parameter in model.blocks.parameters():
            parameter.requires_grad_(not frozen)
        model.train()
        if frozen:
            model.blocks.eval()  # Frozen parameters also require frozen BN statistics.
        epoch_timer, losses = time.perf_counter(), []
        for ids in torch.randperm(len(train_data.target), generator=generator).split(args.batch_size):
            dmrs, srs, fd = (v[ids].clone().to(device) for v in train_data.inputs.model_args())
            # Whole-history dropout teaches a real missing-SRS fallback.
            drop = torch.rand(len(ids), generator=generator) < .2
            srs[drop.to(device)] = 0
            optimizer.zero_grad(set_to_none=True)
            loss = nmse(model(dmrs, srs, fd), train_data.target[ids].to(device)).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        score = validation_score(model, val_data, args.batch_size)
        row = {"epoch": epoch + 1, "frozen_blocks": frozen,
               "train_nmse": float(np.mean(losses)), "val_nmse": score,
               "seconds": time.perf_counter() - epoch_timer}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if score < best:
            best, best_epoch, stale = score, epoch, 0
            best_state, best_optimizer = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())
        else:
            stale += 1
        if stale >= args.patience or time.perf_counter() - timer >= args.max_train_seconds:
            break
    model.load_state_dict(best_state, strict=True)
    model.eval()
    return {"initial_val_nmse": initial, "best_val_nmse": best, "best_epoch_zero_based": best_epoch,
            "epochs_completed": len(rows), "training_seconds": time.perf_counter() - timer,
            "history": rows, "optimizer_steps": len(rows) * ((len(train_data.target) + args.batch_size - 1) // args.batch_size),
            "device": str(device),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "budget_note": "time cap checked at epoch boundaries; FP32 training; CPU ONNX evaluation"}, best_optimizer


def _summary(errors: torch.Tensor) -> dict:
    mean = float(errors.mean())
    return {"mean_nmse": mean, "nmse_db_of_mean": float(10 * np.log10(max(mean, 1e-12))),
            "samples": len(errors)}


def paired_interval(delta: torch.Tensor, trajectory_ids: list[int]) -> list[float]:
    """Bootstrap independent trajectory clusters, preserving within-seed pairing."""
    ids = np.asarray(trajectory_ids)
    values = delta.numpy()
    unique = np.unique(ids)
    sums = np.array([values[ids == key].sum() for key in unique])
    counts = np.array([(ids == key).sum() for key in unique])
    draws = np.random.default_rng(2718).integers(len(unique), size=(1000, len(unique)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return np.quantile(means, [.025, .975]).tolist()


def validate_seed_splits(train_ids: list[int], val_ids: list[int], test_ids: list[int]) -> None:
    """Reject trajectory reuse across all split pairs before any optimization."""
    groups = {"train": set(train_ids), "val": set(val_ids), "test": set(test_ids)}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if not groups[left] or not groups[right] or groups[left] & groups[right]:
            raise ValueError(f"Empty or overlapping trajectory seeds: {left}/{right}.")


@torch.inference_mode()
def compare(data: ExperimentData, initial: HistoryChannelEstimator, trained: HistoryChannelEstimator,
            legacy_session: ort.InferenceSession, new_session: ort.InferenceSession,
            batch_size: int, output: Path) -> dict:
    """Score identical trajectories and save per-sample errors plus group results."""
    results = {key: [] for key in ("linear_ls", "best_student_onnx", "best_student_no_srs",
                                  "v3_initial", "v3_trained", "v3_no_srs", "v3_latest_only")}
    max_drift = 0.0
    initial.eval()
    trained.eval()
    for start in range(0, len(data.target), batch_size):
        stop = start + batch_size
        args = tuple(v[start:stop] for v in data.inputs.model_args())
        target = data.target[start:stop]
        legacy_input = data.legacy[start:stop].numpy()
        legacy_output = torch.from_numpy(legacy_session.run(None, {
            legacy_session.get_inputs()[0].name: legacy_input})[0])[:, None]
        no_srs_legacy = legacy_input.copy()
        no_srs_legacy[:, 2:4] = 0
        legacy_no_srs_output = torch.from_numpy(legacy_session.run(None, {
            legacy_session.get_inputs()[0].name: no_srs_legacy})[0])[:, None]
        if data.provenance["kind"] in ("historical_test_only", "audited_waveform_v2"):
            legacy_output = legacy_output / data.inputs.scale[start:stop, :, None]
            legacy_no_srs_output = legacy_no_srs_output / data.inputs.scale[start:stop, :, None]
        prediction = trained(*args)
        exported = run_history(new_session, args)
        max_drift = max(max_drift, float((prediction - exported).abs().max()))
        pilots = args[0][:, :, :2].transpose(-1, -2)
        baseline = pilots[..., :1] * (1 - trained.alpha) + pilots[..., 1:] * trained.alpha
        latest = args[1].clone()
        # Keep the minimum-age nonempty event per sample/Rx, independent of order.
        available = latest[:, :, :, 2].sum(-1) > 0
        ages = latest[:, :, :, 3].amax(-1).masked_fill(~available, float("inf"))
        chosen = ages.argmin(-1)
        keep = torch.arange(latest.shape[2])[None, None] == chosen[:, :, None]
        latest *= keep[:, :, :, None, None]
        predictions = {"linear_ls": baseline, "best_student_onnx": legacy_output,
                       "best_student_no_srs": legacy_no_srs_output,
                       "v3_initial": initial(*args), "v3_trained": exported,
                       "v3_no_srs": trained(args[0], torch.zeros_like(args[1]), args[2]),
                       "v3_latest_only": trained(args[0], latest, args[2])}
        for key, value in predictions.items():
            results[key].append(nmse(value, target))
    errors = {key: torch.cat(value) for key, value in results.items()}
    delta = errors["v3_trained"] - errors["best_student_onnx"]
    summary = {key: _summary(value) for key, value in errors.items()}
    groups = {group: {key: _summary(value[torch.tensor([g == group for g in data.groups])])
                       for key, value in errors.items()} for group in sorted(set(data.groups))}
    np.savez_compressed(output, **{key: value.numpy() for key, value in errors.items()},
                        trajectory_id=np.asarray(data.trajectory_ids), group=np.asarray(data.groups))
    if max_drift > 1e-5:
        raise ValueError(f"ONNX parity failed: max absolute drift {max_drift}.")
    return {"provenance": data.provenance, "metrics": summary, "by_group": groups,
            "paired_delta_nmse_v3_minus_legacy": float(delta.mean()),
            "paired_trajectory_bootstrap_95_ci": paired_interval(delta, data.trajectory_ids) if len(set(data.trajectory_ids)) > 1 else None,
            "independent_trajectory_count": len(set(data.trajectory_ids)),
            "onnx_max_abs_drift": max_drift, "onnx_parity_tolerance": 1e-5,
            "per_sample_errors": str(output)}


def timing(session: ort.InferenceSession, feeds: dict, runs: int = 60) -> dict:
    """Measure warmed session.run only; excludes feature construction/validation."""
    for _ in range(10):
        session.run(None, feeds)
    samples = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        session.run(None, feeds)
        samples.append((time.perf_counter_ns() - start) / 1000)
    return {"p50_us": float(np.median(samples)), "p95_us": float(np.percentile(samples, 95)), "runs": runs}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/models/best_student.pt"))
    parser.add_argument("--legacy-onnx", type=Path, default=Path("artifacts/models/best_student.onnx"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/results/dmrs_srs_v3/run1"))
    parser.add_argument("--legacy-test", type=Path, default=Path("data/siso_h5/test_part0001.h5"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--raw-train", type=Path)
    parser.add_argument("--raw-val", type=Path)
    parser.add_argument("--raw-test", type=Path)
    parser.add_argument("--h5-train", type=Path, nargs="+")
    parser.add_argument("--h5-val", type=Path, nargs="+")
    parser.add_argument("--h5-test", type=Path, nargs="+")
    parser.add_argument("--history-checkpoint", type=Path, help="Continue v3 weights with a fresh optimizer.")
    parser.add_argument("--benchmark-root", type=Path, help="Evaluate first shard of every scenario, test-only.")
    parser.add_argument("--benchmark-samples", type=int, default=64)
    for name, default in (("train-samples", 1024), ("val-samples", 256), ("test-samples", 512),
                          ("legacy-samples", 128), ("width", 300), ("epochs", 20),
                          ("batch-size", 32), ("patience", 5), ("threads", 2), ("seed", 20261018)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-train-seconds", type=float, default=180)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, (int, float)) and (not np.isfinite(value) or value < (0 if key == "freeze_epochs" else 1e-12)):
            parser.error(f"{key} must be finite and positive (freeze_epochs may be zero).")
    if max(args.train_samples, args.val_samples, args.test_samples) > 100000:
        parser.error("Each synthetic split must fit its 100000-seed namespace.")
    if any((args.raw_train, args.raw_val, args.raw_test)) and not all((args.raw_train, args.raw_val, args.raw_test)):
        parser.error("Supply all three --raw-train/--raw-val/--raw-test files together.")
    if any((args.h5_train, args.h5_val, args.h5_test)):
        if not all((args.h5_train, args.h5_val, args.h5_test)) or args.raw_train:
            parser.error("Supply all three --h5-train/--h5-val/--h5-test lists, without raw archives.")
    if (args.output_dir / "report.json").exists():
        parser.error("Output report exists; choose a new --output-dir to preserve evidence.")
    return args


def main() -> None:
    """Execute a reproducible bounded experiment and persist its measured evidence."""
    args = parse_args()
    wall = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but no CUDA GPU is available; refusing CPU fallback.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    student, _ = build_model_from_checkpoint(checkpoint)
    student.eval()
    model = HistoryChannelEstimator(student.channels, student.num_blocks)
    transfer = model.initialize_from_student(student)
    if args.history_checkpoint:
        model = load_history_checkpoint(args.history_checkpoint)
        transfer = {"continued_history_checkpoint_sha256": sha256(args.history_checkpoint),
                    "optimizer": "fresh AdamW; model weights and BN buffers continued"}
    initial = copy.deepcopy(model).eval()
    train_data = (load_waveform_split(args.h5_train, "train") if args.h5_train else
                  load_raw_archive(args.raw_train, "train") if args.raw_train else synthetic_split(args.train_samples, args.width, 1000000))
    val_data = (load_waveform_split(args.h5_val, "val") if args.h5_val else
                load_raw_archive(args.raw_val, "val") if args.raw_val else synthetic_split(args.val_samples, args.width, 2000000))
    if train_data.inputs.dmrs.shape[-1] != val_data.inputs.dmrs.shape[-1]:
        raise ValueError("This in-memory experiment requires one bandwidth across train/validation.")
    if args.h5_test:
        test_ids = split_seed_ids(args.h5_test, "test")
    elif args.raw_test:
        with np.load(args.raw_test, allow_pickle=False) as archive:
            test_ids = archive["trajectory_id"].astype(int).tolist()
    else:
        test_ids = list(range(3000000, 3000000 + args.test_samples))
    validate_seed_splits(train_data.trajectory_ids, val_data.trajectory_ids, test_ids)
    model.to(args.device)
    training, optimizer_state = train(model, train_data, val_data, args)
    model.cpu()
    model_path = args.output_dir / "history_student.onnx"
    export_history(model, tuple(v[:1] for v in val_data.inputs.model_args()), model_path)
    save_checkpoint(args.output_dir / "history_student.pt", {
        "model": model.state_dict(), "config": {"channels": model.channels, "blocks": model.num_blocks,
        "model_variant": "srs_history_v3", "input_contract": CONTRACT["name"]},
        "contract": CONTRACT, "contract_fingerprint": CONTRACT_FINGERPRINT,
        "source_checkpoint_sha256": sha256(args.checkpoint), "optimizer": optimizer_state,
        "seed": args.seed, "torch_rng_after_training": torch.get_rng_state(),
        "best_epoch_zero_based": training["best_epoch_zero_based"],
        "train_provenance": train_data.provenance, "val_provenance": val_data.provenance,
        "resume_supported": False,
    })
    legacy_session, new_session = cpu_session(args.legacy_onnx), cpu_session(model_path)
    # Test trajectories are created only after training and model selection finish.
    test_data = (load_waveform_split(args.h5_test, "test") if args.h5_test else
                 load_raw_archive(args.raw_test, "test") if args.raw_test else synthetic_split(args.test_samples, args.width, 3000000))
    if test_data.inputs.dmrs.shape[-1] != train_data.inputs.dmrs.shape[-1]:
        raise ValueError("Test allocation width differs from training.")
    for ids in (train_data.trajectory_ids, val_data.trajectory_ids):
        if set(ids) & set(test_data.trajectory_ids):
            raise ValueError("Test trajectory leakage.")
    report = {"contract": CONTRACT, "contract_fingerprint": CONTRACT_FINGERPRINT,
              "command_config": {key: [str(v) for v in value] if isinstance(value, list) else
                                 str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "onnxruntime": ort.__version__, "platform": platform.platform(),
                              "device": args.device, "training_threads": args.threads, "inference_threads": 1,
                              "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" else None},
              "source_checkpoint_sha256": sha256(args.checkpoint), "legacy_onnx_sha256": sha256(args.legacy_onnx),
              "new_onnx_sha256": sha256(model_path), "transfer": transfer, "training": training,
              "parameters": {"legacy": sum(p.numel() for p in student.parameters()),
                             "v3": sum(p.numel() for p in model.parameters())},
              "primary_test": compare(test_data, initial, model, legacy_session, new_session,
                                      args.batch_size, args.output_dir / "primary_errors.npz")}
    report["train_provenance"], report["val_provenance"] = train_data.provenance, val_data.provenance
    if args.legacy_test.exists():
        historical = load_legacy_holdout(args.legacy_test, args.legacy_samples)
        report["historical_test"] = compare(historical, initial, model, legacy_session, new_session,
                                            8, args.output_dir / "historical_errors.npz")
        report["historical_test"]["dataset_sha256"] = sha256(args.legacy_test)
    if args.benchmark_root:
        paths = sorted(args.benchmark_root.glob("*/test*_part0001.h5"))
        if not paths:
            raise ValueError("No benchmark scenario shards found.")
        report["external_scenarios"] = {}
        for path in paths:
            scenario = path.parent.name
            data = load_legacy_holdout(path, args.benchmark_samples)
            report["external_scenarios"][scenario] = compare(
                data, initial, model, legacy_session, new_session, 8,
                args.output_dir / f"external_{scenario}_errors.npz")
            report["external_scenarios"][scenario]["dataset_sha256"] = sha256(path)
            print(f"Evaluated {scenario}: {len(data.target)} historical samples (v3 SRS unavailable)", flush=True)
    report["latency"] = {}
    report["export_parity_by_width"] = {}
    for width in (72, 144, 300, 600, 1200):
        # Wider ONNX smoke inputs repeat measured tensors; accuracy is not scored here.
        example = synthetic_split(1, min(width, 600), 4000000 + width)
        dmrs, srs, fd = example.inputs.model_args()
        if width == 1200:
            dmrs, srs = dmrs.repeat(1, 1, 1, 1, 2), srs.repeat(1, 1, 1, 1, 2)
        feeds = {"dmrs": dmrs.numpy(), "srs": srs.numpy(), "doppler": fd.numpy()}
        old = example.legacy if width != 1200 else example.legacy.repeat(1, 1, 2, 1)
        with torch.inference_mode():
            drift = float((model(dmrs, srs, fd) - run_history(new_session, (dmrs, srs, fd))).abs().max())
        if drift > 1e-5:
            raise ValueError(f"ONNX parity failed at K={width}: {drift}.")
        report["export_parity_by_width"][str(width)] = drift
        report["latency"][str(width)] = {
            "legacy": timing(legacy_session, {legacy_session.get_inputs()[0].name: old.numpy()}),
            "v3": timing(new_session, feeds)}
    report["input_dataset_bytes"] = sum(v.numel() * v.element_size() for data in (train_data, val_data, test_data)
                                        for v in (*data.inputs.model_args(), data.target, data.legacy))
    report["wall_seconds"] = time.perf_counter() - wall
    report["limitations"] = ["No full LTE waveform/BLER evaluation of v3", "Synthetic training; no raw SRS history dataset available",
                             "Historical v3 SRS disabled; legacy retains interpolated SRS: not an equal-information ablation",
                             "Pretrained training lineage unverified", "One training seed and bounded run; no promotion decision",
                             "No energy or cloud billing measurement; timing applies only to the recorded device"]
    if args.raw_train:
        report["limitations"][1] = "Raw archive lineage is supplied by caller; independent waveform validation still required"
        report["raw_archive_sha256"] = {name: sha256(getattr(args, name)) for name in ("raw_train", "raw_val", "raw_test")}
    if args.h5_train:
        report["limitations"] = ["Recovered history is spaced 20 ms; dense periodic/hopping SRS remains unvalidated",
                                 "Noise variance and Doppler are simulation metadata, not receiver estimates",
                                 "One allocation width, one training seed; no BLER evaluation or promotion decision",
                                 "Pretrained model data lineage unverified; declared new splits are seed-disjoint",
                                 "No energy or billing measurement; time cap checked at epoch boundaries"]
        report["waveform_shards_sha256"] = {str(p): sha256(p) for paths in
                                            (args.h5_train, args.h5_val, args.h5_test) for p in paths}
    for source in (Path(__file__), Path("src/estimation/srs_history.py"),
                   Path("src/estimation/history_channel_model.py"), Path("src/data/srs_history_data.py"),
                   Path("src/data/legacy_history_adapter.py")):
        report.setdefault("source_sha256", {})[str(source)] = sha256(source)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"report": str(args.output_dir / "report.json"), "training_seconds": training["training_seconds"],
                      "primary_metrics": report["primary_test"]["metrics"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
