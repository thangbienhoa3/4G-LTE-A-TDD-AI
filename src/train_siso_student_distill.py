"""Train a compact 16x3 SISO estimator by regression distillation.

The data pipeline, physical interpolation baseline, sub-band reconstruction,
checkpoint metadata and early stopping follow ``train_siso_channel_estimator``.
The default student uses 16 channels, three residual blocks, BatchNorm, ReLU,
and one shared FiLM projection. ``best.pt`` from the original trainer is the
teacher.

Example:
    python src/train_siso_student_distill.py \
        --teacher artifacts/models/best.pt \
        --train "data/siso_h5/train_part*.h5" \
        --val "data/siso_h5/val_part*.h5" \
        --device cuda --amp
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from channel_contract import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    NORMALIZED_FEATURE_SPEC,
    NUM_PILOTS,
    NUM_SUBCARRIERS,
    NUM_SYMBOLS,
    PILOT_SYMBOL_INDICES,
    PRB_SUBCARRIERS,
    FeatureSpec,
    feature_spec_from_checkpoint,
    validate_checkpoint_contract,
)
from channel_data import SISOChannelDataset, load_splits
from channel_model import SISOChannelEstimator, rotate_channels, sample_nmse
from channel_ops import (
    benchmark,
    build_model_from_checkpoint,
    checkpoint_window,
    evaluate,
    save_checkpoint,
)
from compact_channel_model import (
    COMPACT_MODEL_VARIANT,
    SUPPORTED_ACTIVATIONS,
    SUPPORTED_NORMALIZATIONS,
    CompactSISOChannelEstimator,
)
from dataset_manifest import PROJECT_ROOT, verify_manifest
from subband import (
    ChunkShuffleSampler,
    RandomSubbandDataset,
    preferred_io_block_size,
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def _requested_feature_spec(args: argparse.Namespace) -> FeatureSpec:
    if args.feature_spec is not None:
        return FeatureSpec.from_json_file(args.feature_spec)
    source = args.resume if args.resume is not None else args.teacher
    return feature_spec_from_checkpoint(_load_checkpoint(source))


def _verify_training_manifest(
    manifest_path: Path | None, train_data, validation_data
) -> dict | None:
    if manifest_path is None:
        return None
    manifest = verify_manifest(manifest_path)
    manifest_paths = set()
    for shard in manifest["shards"]:
        path = Path(shard["path"])
        manifest_paths.add(
            (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
        )
    selected_paths = {
        dataset.path.resolve()
        for group in (train_data.datasets, validation_data.datasets)
        for dataset in group
    }
    if not selected_paths <= manifest_paths:
        missing = sorted(map(str, selected_paths - manifest_paths))
        raise ValueError(
            f"Training shards are absent from the verified manifest: {missing}."
        )
    return manifest


def _create_data_loaders(
    args: argparse.Namespace, train_data, validation_data, device: torch.device
) -> tuple[DataLoader, DataLoader, torch.Generator]:
    training_patches = RandomSubbandDataset(
        train_data,
        chunk_size=args.chunk_size,
        num_subcarriers=NUM_SUBCARRIERS,
        alignment=PRB_SUBCARRIERS,
    )
    loader_generator = torch.Generator().manual_seed(args.seed)
    storage_block = preferred_io_block_size(train_data)
    io_block_size = args.io_block_size or storage_block
    options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    if args.shuffle_mode == "chunk":
        sampler = ChunkShuffleSampler(
            training_patches,
            block_size=io_block_size,
            generator=loader_generator,
        )
        train_loader = DataLoader(training_patches, sampler=sampler, **options)
    else:
        train_loader = DataLoader(
            training_patches,
            shuffle=args.shuffle_mode == "sample",
            generator=loader_generator,
            **options,
        )
    validation_loader = DataLoader(validation_data, **options)
    train_loader.io_block_size = io_block_size
    train_loader.storage_block_size = storage_block
    return train_loader, validation_loader, loader_generator


def _restore_training_state(
    args: argparse.Namespace,
    model: CompactSISOChannelEstimator,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    scaler: torch.amp.GradScaler,
    loader_generator: torch.Generator,
    device: torch.device,
    feature_spec: FeatureSpec,
    teacher_sha256: str,
) -> tuple[int, float, int]:
    if args.resume is None:
        return 0, float("inf"), 0

    checkpoint = _load_checkpoint(args.resume)
    validate_checkpoint_contract(checkpoint, feature_spec)
    saved = checkpoint["config"]
    required = {
        "model_variant": COMPACT_MODEL_VARIANT,
        "channels": args.channels,
        "blocks": args.blocks,
        "film": args.film,
        "normalization": args.normalization,
        "activation": args.activation,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
    }
    for key, value in required.items():
        if saved.get(key) != value:
            raise ValueError(f"Resume requires matching {key!r}: {value!r}.")
    if not math.isclose(
        float(saved.get("distill_weight", -1)), args.distill_weight
    ):
        raise ValueError("Resume requires the same --distill-weight.")
    if checkpoint.get("teacher", {}).get("sha256") != teacher_sha256:
        raise ValueError("Resume requires the exact same teacher checkpoint.")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    torch.set_rng_state(checkpoint["rng"])
    loader_generator.set_state(checkpoint["loader_rng"])
    if device.type == "cuda" and checkpoint["cuda_rng"]:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return (
        int(checkpoint["epoch"]) + 1,
        float(checkpoint["best_nmse"]),
        int(checkpoint["stale_epochs"]),
    )


def _checkpoint_payload(
    *,
    model: CompactSISOChannelEstimator,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_nmse: float,
    stale_epochs: int,
    config: dict,
    feature_spec: FeatureSpec,
    loader_generator: torch.Generator,
    device: torch.device,
    teacher_path: Path,
    teacher_sha256: str,
    teacher_val_nmse: float | None,
    teacher_val_source: str | None,
) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best_nmse": best_nmse,
        "stale_epochs": stale_epochs,
        "config": config,
        "input_contract": feature_spec.contract,
        "feature_names": feature_spec.feature_names,
        "feature_spec": feature_spec.to_dict(),
        "feature_spec_fingerprint": feature_spec.fingerprint,
        "teacher": {
            "path": str(teacher_path),
            "sha256": teacher_sha256,
            "feature_spec_fingerprint": feature_spec.fingerprint,
            "validation_nmse": teacher_val_nmse,
            "validation_source": teacher_val_source,
        },
        "pilot_indices": PILOT_SYMBOL_INDICES,
        "rng": torch.get_rng_state(),
        "loader_rng": loader_generator.get_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all() if device.type == "cuda" else []
        ),
    }


def _distillation_losses(
    prediction: Tensor,
    target: Tensor,
    teacher_prediction: Tensor,
    distill_weight: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return combined, ground-truth and teacher-output sample losses."""

    target_loss = sample_nmse(prediction, target)
    teacher_loss = sample_nmse(prediction, teacher_prediction)
    combined = (1 - distill_weight) * target_loss + distill_weight * teacher_loss
    return combined, target_loss, teacher_loss


def _train_one_epoch(
    *,
    runner: nn.Module,
    model: CompactSISOChannelEstimator,
    teacher: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp: bool,
    phase_augmentation: bool,
    feature_spec: FeatureSpec,
    distill_weight: float,
    epoch: int,
    epochs: int,
    log_every: int,
) -> tuple[float, float, float]:
    runner.train()
    teacher.eval()
    totals = torch.zeros(3, device=device)
    sample_count = 0
    started = time.perf_counter()
    for batch_index, (inputs, target) in enumerate(loader, start=1):
        inputs = inputs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        if phase_augmentation:
            inputs, target = rotate_channels(inputs, target, feature_spec)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            with torch.no_grad():
                teacher_prediction = teacher(inputs)
            prediction = runner(inputs)
            combined, target_loss, teacher_loss = _distillation_losses(
                prediction, target, teacher_prediction, distill_weight
            )
            loss = combined.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss; inspect data scaling.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        totals += torch.stack(
            (combined.detach().sum(), target_loss.detach().sum(), teacher_loss.detach().sum())
        )
        sample_count += len(inputs)
        if log_every and (
            batch_index == 1
            or batch_index % log_every == 0
            or batch_index == len(loader)
        ):
            elapsed = max(time.perf_counter() - started, 1e-9)
            progress = {
                "event": "train_progress",
                "epoch": epoch,
                "epochs": epochs,
                "batch": batch_index,
                "batches": len(loader),
                "samples": sample_count,
                "loss": float((totals[0] / sample_count).item()),
                "samples_per_second": sample_count / elapsed,
            }
            print(json.dumps(progress), flush=True)
    if sample_count == 0:
        raise ValueError("Cannot train on an empty data loader.")
    return tuple((totals / sample_count).tolist())


def train(args: argparse.Namespace) -> None:
    if args.teacher is None or args.train is None or args.val is None:
        raise ValueError("Provide --teacher, --train, and --val.")

    teacher_checkpoint = _load_checkpoint(args.teacher)
    requested_spec = _requested_feature_spec(args)
    validate_checkpoint_contract(teacher_checkpoint, requested_spec)
    train_data, validation_data, feature_spec = load_splits(
        args.train, args.val, requested_spec
    )
    dataset_manifest = _verify_training_manifest(
        args.dataset_manifest, train_data, validation_data
    )

    device = torch.device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("--amp is supported only on CUDA in this trainer.")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_loader, validation_loader, loader_generator = _create_data_loaders(
        args, train_data, validation_data, device
    )
    teacher, teacher_spec = build_model_from_checkpoint(teacher_checkpoint, device)
    validate_checkpoint_contract(teacher_checkpoint, feature_spec)
    if teacher_spec.fingerprint != feature_spec.fingerprint:
        raise ValueError("Teacher and student feature contracts must be identical.")
    teacher.eval()
    teacher.requires_grad_(False)

    model = CompactSISOChannelEstimator(
        channels=args.channels,
        blocks=args.blocks,
        input_contract=feature_spec.contract,
        use_film=args.film,
        normalization=args.normalization,
        activation=args.activation,
        feature_spec=feature_spec,
    ).to(device)
    if device.type == "cuda":
        teacher.to(memory_format=torch.channels_last)
        model.to(memory_format=torch.channels_last)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    teacher_sha256 = _file_sha256(args.teacher)
    start_epoch, best_nmse, stale_epochs = _restore_training_state(
        args,
        model,
        optimizer,
        scheduler,
        scaler,
        loader_generator,
        device,
        feature_spec,
        teacher_sha256,
    )

    runner = torch.compile(model) if args.compile else model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    student_parameters = sum(parameter.numel() for parameter in model.parameters())
    teacher_parameters = sum(parameter.numel() for parameter in teacher.parameters())
    teacher_chunk, teacher_overlap = checkpoint_window(teacher_checkpoint["config"])
    teacher_val_nmse: float | None = None
    teacher_val_source: str | None = None
    if args.resume is not None:
        resumed_teacher = _load_checkpoint(args.resume).get("teacher", {})
        cached_value = resumed_teacher.get("validation_nmse")
        if cached_value is not None:
            teacher_val_nmse = float(cached_value)
            teacher_val_source = str(resumed_teacher.get("validation_source", "resume"))
    if teacher_val_nmse is None and not args.recompute_teacher_val:
        saved_teacher_nmse = teacher_checkpoint.get("best_nmse")
        if saved_teacher_nmse is not None and math.isfinite(float(saved_teacher_nmse)):
            teacher_val_nmse = float(saved_teacher_nmse)
            teacher_val_source = "teacher_checkpoint_best_nmse"
    teacher_reference = (
        f"{10 * math.log10(max(teacher_val_nmse, 1e-12)):.4f} dB "
        f"({teacher_val_source})"
        if teacher_val_nmse is not None
        else "pending first validation"
    )
    print(
        f"Device={device}; contract={feature_spec.contract}; "
        f"train={len(train_data)}, val={len(validation_data)}; "
        f"student={args.channels}x{args.blocks}/{args.normalization}/{args.activation}; "
        f"parameters={student_parameters:,} ({student_parameters / teacher_parameters:.1%} "
        f"of teacher {teacher_parameters:,}); FiLM GEMMs={1 if args.film else 0}; "
        f"shuffle={args.shuffle_mode}, io_block={train_loader.io_block_size} "
        f"(HDF5={train_loader.storage_block_size}); workers={args.workers}; "
        f"teacher_reference={teacher_reference}",
        flush=True,
    )

    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config["model_variant"] = COMPACT_MODEL_VARIANT
    config["input_contract"] = feature_spec.contract
    config["dataset_id"] = (
        dataset_manifest["dataset_id"] if dataset_manifest is not None else None
    )
    config["train"] = [str(dataset.path) for dataset in train_data.datasets]
    config["val"] = [str(dataset.path) for dataset in validation_data.datasets]

    for epoch in range(start_epoch, args.epochs):
        epoch_number = epoch + 1
        train_loss, train_target_nmse, train_teacher_nmse = _train_one_epoch(
            runner=runner,
            model=model,
            teacher=teacher,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp=args.amp,
            phase_augmentation=args.phase_augmentation,
            feature_spec=feature_spec,
            distill_weight=args.distill_weight,
            epoch=epoch_number,
            epochs=args.epochs,
            log_every=args.log_every,
        )
        should_validate = (
            epoch_number % args.validate_every == 0
            or epoch_number == args.epochs
        )
        improved = False
        metrics = {
            "event": "epoch",
            "epoch": epoch_number,
            "train_loss": train_loss,
            "train_target_nmse": train_target_nmse,
            "train_teacher_nmse": train_teacher_nmse,
            "validated": should_validate,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        if should_validate:
            if teacher_val_nmse is None:
                print("Computing teacher validation reference once...", flush=True)
                teacher_val_nmse, _ = evaluate(
                    teacher,
                    teacher,
                    validation_loader,
                    device,
                    args.amp,
                    teacher_chunk,
                    teacher_overlap,
                    args.validation_window_batch_size,
                )
                teacher_val_source = "recomputed_current_validation"
            validation_nmse, ls_nmse = evaluate(
                runner,
                model,
                validation_loader,
                device,
                args.amp,
                args.chunk_size,
                args.chunk_overlap,
                args.validation_window_batch_size,
            )
            if not math.isfinite(validation_nmse):
                raise FloatingPointError("Non-finite validation NMSE.")
            scheduler.step(validation_nmse)
            improved = validation_nmse < best_nmse
            stale_epochs = 0 if improved else stale_epochs + 1
            best_nmse = min(best_nmse, validation_nmse)
            validation_db = 10 * math.log10(max(validation_nmse, 1e-12))
            teacher_val_db = 10 * math.log10(max(teacher_val_nmse, 1e-12))
            metrics.update(
                val_nmse=validation_nmse,
                val_nmse_db=validation_db,
                teacher_val_nmse_db=teacher_val_db,
                teacher_val_source=teacher_val_source,
                student_teacher_gap_db=validation_db - teacher_val_db,
                ls_nmse_db=10 * math.log10(max(ls_nmse, 1e-12)),
            )
        print(json.dumps(metrics), flush=True)

        payload = _checkpoint_payload(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_nmse=best_nmse,
            stale_epochs=stale_epochs,
            config=config,
            feature_spec=feature_spec,
            loader_generator=loader_generator,
            device=device,
            teacher_path=args.teacher,
            teacher_sha256=teacher_sha256,
            teacher_val_nmse=teacher_val_nmse,
            teacher_val_source=teacher_val_source,
        )
        save_checkpoint(args.output_dir / "latest.pt", payload)
        if improved:
            save_checkpoint(args.output_dir / "best.pt", payload)
        with (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")
        if should_validate and stale_epochs >= args.patience:
            print(
                "Early stopping: validation NMSE stopped improving across "
                "validation checks."
            )
            break

    if args.benchmark:
        inputs, _ = next(iter(validation_loader))
        inputs = inputs[:, :, : args.chunk_size].to(device)
        benchmark(runner, inputs, args.amp)


def smoke_test() -> None:
    torch.manual_seed(7)
    torch.set_num_threads(2)
    width = 48
    inputs = torch.randn(2, len(NORMALIZED_FEATURE_SPEC.features), width, NUM_PILOTS)
    inputs[:, NORMALIZED_FEATURE_SPEC.context_indices] = torch.rand(
        2, len(NORMALIZED_FEATURE_SPEC.context_indices), 1, 1
    )
    teacher = SISOChannelEstimator(
        channels=8,
        blocks=2,
        input_contract=NORMALIZED_FEATURE_SPEC.contract,
        feature_spec=NORMALIZED_FEATURE_SPEC,
    ).eval()
    student = CompactSISOChannelEstimator(
        channels=4,
        blocks=2,
        feature_spec=NORMALIZED_FEATURE_SPEC,
    )
    target = teacher(inputs).detach() * 0.9
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        prediction = student(inputs)
        losses = _distillation_losses(prediction, target, teacher(inputs), 0.3)
        loss = losses[0].mean()
        loss.backward()
        optimizer.step()
    student.eval()
    original = student(inputs)
    fused = student.fused_for_inference()
    torch.testing.assert_close(fused(inputs), original, rtol=1e-4, atol=1e-5)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "student.pt"
        checkpoint = {
            "model": student.state_dict(),
            "config": {
                "model_variant": COMPACT_MODEL_VARIANT,
                "channels": 4,
                "blocks": 2,
                "film": True,
                "normalization": "batch",
                "activation": "relu",
            },
            "feature_spec": NORMALIZED_FEATURE_SPEC.to_dict(),
            "feature_spec_fingerprint": NORMALIZED_FEATURE_SPEC.fingerprint,
        }
        torch.save(checkpoint, path)
        clone, _ = build_model_from_checkpoint(_load_checkpoint(path))
        clone.eval()
        torch.testing.assert_close(clone(inputs), original)
    print("Compact student smoke test passed: distillation, fusion, and reload.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--teacher", type=Path, help="Original best.pt checkpoint.")
    parser.add_argument("--train", nargs="+", help="Files or quoted patterns.")
    parser.add_argument("--val", nargs="+", help="Files or quoted patterns.")
    parser.add_argument("--feature-spec", type=Path)
    parser.add_argument("--dataset-manifest", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/checkpoints/siso_student_16x3"),
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument(
        "--normalization", choices=SUPPORTED_NORMALIZATIONS, default="batch"
    )
    parser.add_argument("--activation", choices=SUPPORTED_ACTIVATIONS, default="relu")
    parser.add_argument(
        "--film", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--distill-weight",
        type=float,
        default=0.3,
        help="Weight of teacher-output NMSE; target NMSE receives 1-weight.",
    )
    parser.add_argument(
        "--shuffle-mode",
        choices=("chunk", "sample", "none"),
        default="chunk",
        help="Chunk keeps gzip/HDF5 locality while shuffling every sample.",
    )
    parser.add_argument(
        "--io-block-size",
        type=int,
        default=0,
        help="Samples per shuffled I/O block; 0 detects the HDF5 chunk size.",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Print training progress every N batches; 0 disables it.",
    )
    parser.add_argument(
        "--validate-every",
        type=int,
        default=2,
        help="Run full-band validation every N epochs and on the final epoch.",
    )
    parser.add_argument(
        "--validation-window-batch-size",
        type=int,
        default=5,
        help="Evaluate this many frequency windows in one model call.",
    )
    parser.add_argument(
        "--recompute-teacher-val",
        action="store_true",
        help="Re-evaluate teacher once instead of using checkpoint best_nmse.",
    )
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--phase-augmentation", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if (
        not PRB_SUBCARRIERS <= args.chunk_size <= NUM_SUBCARRIERS
        or args.chunk_size % PRB_SUBCARRIERS
    ):
        parser.error(
            f"chunk-size must be a multiple of {PRB_SUBCARRIERS} between "
            f"{PRB_SUBCARRIERS} and {NUM_SUBCARRIERS}."
        )
    if (
        not 0 <= args.chunk_overlap < args.chunk_size
        or args.chunk_overlap % PRB_SUBCARRIERS
    ):
        parser.error(
            f"chunk-overlap must be a multiple of {PRB_SUBCARRIERS} in "
            "[0, chunk-size)."
        )
    for key in (
        "epochs",
        "batch_size",
        "channels",
        "blocks",
        "patience",
        "validate_every",
        "validation_window_batch_size",
    ):
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive.")
    if not 0 <= args.distill_weight <= 1:
        parser.error("distill-weight must be in [0, 1].")
    if (
        args.workers < 0
        or args.io_block_size < 0
        or args.log_every < 0
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        parser.error(
            "workers, io-block-size, and log-every must be >= 0; "
            "learning-rate must be finite and > 0."
        )
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.smoke_test:
        smoke_test()
    else:
        train(arguments)

