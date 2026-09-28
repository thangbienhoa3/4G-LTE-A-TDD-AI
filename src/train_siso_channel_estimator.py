"""Train a compact PUSCH SISO channel estimator with versioned features.

The MATLAB schema-v2 dataset stores ``X_input`` as ``[N,F,1200,2]`` and
``Y_target`` as ``[N,2,1200,14]``. Feature order is read from HDF5 metadata;
the model contract selects fields by name, so additive fields do not break old
checkpoints. A custom JSON feature spec can source packed or scalar metadata
features without changing this training loop.

Examples:
    python src/train_siso_channel_estimator.py `
        --train "data/siso_h5/train_part*.h5" `
        --val "data/siso_h5/val_part*.h5" --device cuda --amp
    python src/train_siso_channel_estimator.py `
        --train "data/siso_h5/train_part*.h5" `
        --val "data/siso_h5/val_part*.h5" `
        --feature-spec configs/feature_spec_with_cfo.example.json
    python src/train_siso_channel_estimator.py --smoke-test

Training and validation shards must contain independent channel trajectories.
The target is a clean channel grid, not a noisy LS estimate. CUDA AMP and
channels-last are optional; benchmark latency excludes data transfer and other
receiver stages.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile

import torch
from torch import nn
from torch.utils.data import DataLoader

from channel_contract import (
    COMPLEX_COMPONENTS,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MODEL_CHANNELS,
    DEFAULT_RESIDUAL_BLOCKS,
    LEGACY_CONTRACT,
    NORMALIZED_CONTRACT,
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
from channel_ops import benchmark, evaluate, save_checkpoint
from dataset_manifest import PROJECT_ROOT, verify_manifest
from subband import RandomSubbandDataset


def _requested_feature_spec(args: argparse.Namespace) -> FeatureSpec | None:
    """Resolve an explicit spec or inherit the contract of a resumed run."""

    if args.feature_spec is not None:
        return FeatureSpec.from_json_file(args.feature_spec)
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        return feature_spec_from_checkpoint(checkpoint)
    return None


def _restore_training_state(
    args: argparse.Namespace,
    model: SISOChannelEstimator,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    scaler: torch.amp.GradScaler,
    loader_generator: torch.Generator,
    device: torch.device,
    feature_spec: FeatureSpec,
) -> tuple[int, float, int]:
    """Restore a compatible run and return epoch, best score, and patience state."""

    if args.resume is None:
        return 0, float("inf"), 0

    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
    validate_checkpoint_contract(checkpoint, feature_spec)
    saved_config = checkpoint["config"]
    legacy_defaults = {"chunk_size": NUM_SUBCARRIERS, "chunk_overlap": 0}
    for key, old_default in legacy_defaults.items():
        if saved_config.get(key, old_default) != getattr(args, key):
            option = key.replace("_", "-")
            raise ValueError(
                f"Resume requires matching --{option}; use a new run when "
                "changing patch settings."
            )
    for key in ("channels", "blocks"):
        if int(saved_config[key]) != getattr(args, key):
            raise ValueError(f"Resume requires matching --{key}.")
    if bool(saved_config.get("film", False)) != args.film:
        raise ValueError("Resume requires the same --film/--no-film setting.")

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
    model: SISOChannelEstimator,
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
) -> dict:
    """Build the complete, reproducible checkpoint mapping."""

    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best_nmse": best_nmse,
        "stale_epochs": stale_epochs,
        "config": config,
        # Retain the two legacy keys for older consumers while making the full
        # transform semantics available to new loaders.
        "input_contract": feature_spec.contract,
        "feature_names": feature_spec.feature_names,
        "feature_spec": feature_spec.to_dict(),
        "feature_spec_fingerprint": feature_spec.fingerprint,
        "pilot_indices": PILOT_SYMBOL_INDICES,
        "rng": torch.get_rng_state(),
        "loader_rng": loader_generator.get_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all() if device.type == "cuda" else []
        ),
    }


def _verify_training_manifest(
    manifest_path: Path | None, train_data, validation_data
) -> dict | None:
    """Verify an optional manifest and ensure it contains every selected shard."""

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
    """Create deterministic train and validation loaders."""

    training_patches = RandomSubbandDataset(
        train_data,
        chunk_size=args.chunk_size,
        num_subcarriers=NUM_SUBCARRIERS,
        alignment=PRB_SUBCARRIERS,
    )
    loader_generator = torch.Generator().manual_seed(args.seed)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(
        training_patches,
        shuffle=True,
        generator=loader_generator,
        **loader_options,
    )
    validation_loader = DataLoader(validation_data, **loader_options)
    return train_loader, validation_loader, loader_generator


def _train_one_epoch(
    *,
    runner: nn.Module,
    model: SISOChannelEstimator,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp: bool,
    phase_augmentation: bool,
    feature_spec: FeatureSpec,
) -> float:
    """Run one training epoch and return sample-weighted mean NMSE."""

    runner.train()
    total_loss = torch.zeros((), device=device)
    sample_count = 0
    for inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        if phase_augmentation:
            inputs, target = rotate_channels(inputs, target, feature_spec)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            prediction = runner(inputs)
            loss = sample_nmse(prediction, target).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss; inspect data scaling.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.detach() * len(inputs)
        sample_count += len(inputs)
    if sample_count == 0:
        raise ValueError("Cannot train on an empty data loader.")
    return (total_loss / sample_count).item()


def train(args: argparse.Namespace) -> None:
    """Train, validate, and save latest and best-validation checkpoints."""

    if args.train is None or args.val is None:
        raise ValueError("Provide separate --train and --val files or patterns.")

    requested_spec = _requested_feature_spec(args)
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

    model = SISOChannelEstimator(
        channels=args.channels,
        blocks=args.blocks,
        input_contract=feature_spec.contract,
        use_film=args.film,
        feature_spec=feature_spec,
    ).to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    start_epoch, best_nmse, stale_epochs = _restore_training_state(
        args,
        model,
        optimizer,
        scheduler,
        scaler,
        loader_generator,
        device,
        feature_spec,
    )

    # Save unwrapped weights so inference does not depend on a compiler backend.
    runner = torch.compile(model) if args.compile else model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Device={device}; contract={feature_spec.contract}; "
        f"features={feature_spec.feature_names}; train={len(train_data)}, "
        f"val={len(validation_data)}; chunk={args.chunk_size}, "
        f"overlap={args.chunk_overlap}; "
        f"parameters={sum(parameter.numel() for parameter in model.parameters()):,}"
    )

    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config["input_contract"] = feature_spec.contract
    config["dataset_id"] = (
        dataset_manifest["dataset_id"] if dataset_manifest is not None else None
    )
    config["train"] = [str(dataset.path) for dataset in train_data.datasets]
    config["val"] = [str(dataset.path) for dataset in validation_data.datasets]

    for epoch in range(start_epoch, args.epochs):
        train_nmse = _train_one_epoch(
            runner=runner,
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp=args.amp,
            phase_augmentation=args.phase_augmentation,
            feature_spec=feature_spec,
        )

        validation_nmse, ls_nmse = evaluate(
            runner,
            model,
            validation_loader,
            device,
            args.amp,
            args.chunk_size,
            args.chunk_overlap,
        )
        if not math.isfinite(validation_nmse):
            raise FloatingPointError("Non-finite validation NMSE.")
        scheduler.step(validation_nmse)
        improved = validation_nmse < best_nmse
        stale_epochs = 0 if improved else stale_epochs + 1
        best_nmse = min(best_nmse, validation_nmse)
        metrics = {
            "epoch": epoch + 1,
            "train_nmse": train_nmse,
            "val_nmse": validation_nmse,
            "val_nmse_db": 10 * math.log10(max(validation_nmse, 1e-12)),
            "ls_nmse_db": 10 * math.log10(max(ls_nmse, 1e-12)),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        print(json.dumps(metrics))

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
        )
        save_checkpoint(args.output_dir / "latest.pt", payload)
        if improved:
            save_checkpoint(args.output_dir / "best.pt", payload)
        with (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")
        if stale_epochs >= args.patience:
            print("Early stopping: validation NMSE stopped improving.")
            break

    if args.benchmark:
        inputs, _ = next(iter(validation_loader))
        print(f"Benchmark input: one {args.chunk_size}-subcarrier patch.")
        benchmark(runner, inputs[:, :, : args.chunk_size].to(device), args.amp)


def _smoke_film_ablation() -> tuple[float, float]:
    """Compare short deterministic fits on a metadata-conditioned toy task."""

    torch.manual_seed(7)
    width, batch_size = 48, 12
    feature_count = len(NORMALIZED_FEATURE_SPEC.features)
    inputs = torch.randn(batch_size, feature_count, width, NUM_PILOTS)
    context_indices = NORMALIZED_FEATURE_SPEC.context_indices
    context = torch.rand(batch_size, len(context_indices))
    inputs[:, context_indices] = context[:, :, None, None]

    reference = SISOChannelEstimator(
        channels=8,
        blocks=2,
        input_contract=NORMALIZED_CONTRACT,
        use_film=False,
    )
    baseline = reference.baseline(inputs).detach()
    frequency = torch.linspace(-1, 1, width)[None, None, :, None]
    time_axis = torch.linspace(-1, 1, NUM_SYMBOLS)[None, None, None, :]
    gain = (
        0.15 * context[:, 0] - 0.10 * context[:, 1] + 0.20 * context[:, 2]
    )[:, None, None, None]
    target = baseline + gain * (frequency + 0.5 * time_axis)

    results = []
    for use_film in (False, True):
        torch.manual_seed(11)
        candidate = SISOChannelEstimator(
            channels=8,
            blocks=2,
            input_contract=NORMALIZED_CONTRACT,
            use_film=use_film,
        )
        optimizer = torch.optim.AdamW(candidate.parameters(), lr=3e-3)
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            loss = sample_nmse(candidate(inputs), target).mean()
            loss.backward()
            optimizer.step()
        results.append(sample_nmse(candidate(inputs), target).mean().item())
    return results[0], results[1]


def smoke_test() -> None:
    """Check adapters, interpolation, gradients, augmentation, and persistence."""

    torch.manual_seed(42)
    torch.set_num_threads(2)
    legacy_spec = feature_spec_from_checkpoint({"input_contract": LEGACY_CONTRACT})
    inputs = torch.randn(
        2, len(legacy_spec.features), NUM_SUBCARRIERS, NUM_PILOTS
    )
    inputs[:, legacy_spec.index("noise_variance")] = 0.01
    inputs[:, legacy_spec.index("doppler_hz")] = 100
    inputs[:, legacy_spec.index("srs_age_ms")] = 2
    model = SISOChannelEstimator(input_contract=LEGACY_CONTRACT)
    target = model.baseline(inputs).detach() * 0.8

    with tempfile.TemporaryDirectory() as directory:
        data_path = Path(directory) / "samples.pt"
        torch.save({"X_input": inputs, "Y_target": target}, data_path)
        dataset = SISOChannelDataset(data_path, legacy_spec)
        batch, truth = next(iter(DataLoader(dataset, batch_size=2)))
        prediction = model(batch)
        assert prediction.shape == (
            2,
            COMPLEX_COMPONENTS,
            NUM_SUBCARRIERS,
            NUM_SYMBOLS,
        )
        torch.testing.assert_close(prediction, model.baseline(batch))
        ls_indices = (
            legacy_spec.index("h_ls_real"),
            legacy_spec.index("h_ls_imag"),
        )
        for pilot_column, symbol_index in enumerate(PILOT_SYMBOL_INDICES):
            torch.testing.assert_close(
                prediction[..., symbol_index],
                batch[:, ls_indices, :, pilot_column],
            )

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        initial = sample_nmse(prediction, truth).mean()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            loss = sample_nmse(model(batch), truth).mean()
            loss.backward()
            assert all(
                parameter.grad is not None
                and torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            )
            optimizer.step()
        final = sample_nmse(model(batch), truth).mean()
        assert final < initial, "Failed to learn the smoke-test correction."

        model_path = Path(directory) / "model.pt"
        save_checkpoint(model_path, {"model": model.state_dict()})
        clone = SISOChannelEstimator(input_contract=LEGACY_CONTRACT)
        clone.load_state_dict(torch.load(model_path, weights_only=True)["model"])
        torch.testing.assert_close(clone(batch), model(batch))
        rotated, rotated_target = rotate_channels(batch, truth, legacy_spec)
        torch.testing.assert_close(
            rotated[:, ls_indices].square().sum(1),
            batch[:, ls_indices].square().sum(1),
        )
        assert rotated_target.shape == truth.shape
        dataset.close()

    plain_nmse, film_nmse = _smoke_film_ablation()
    print(
        "Smoke test passed: adapters, shapes, pilot alignment, gradients, "
        f"learning, augmentation, and checkpoint; NMSE {initial.item():.5f} "
        f"-> {final.item():.5f}. Toy 40-step A/B: plain={plain_nmse:.6f}, "
        f"FiLM={film_nmse:.6f}."
    )


def parse_args() -> argparse.Namespace:
    """Parse and validate command-line training configuration."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", nargs="+", help="Files or quoted patterns.")
    parser.add_argument("--val", nargs="+", help="Files or quoted patterns.")
    parser.add_argument(
        "--feature-spec",
        type=Path,
        help="JSON feature contract; defaults to the dataset's built-in contract.",
    )
    parser.add_argument(
        "--dataset-manifest",
        type=Path,
        help="Verified dataset manifest whose dataset_id is saved in checkpoints.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/checkpoints/siso"),
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Training/inference patch width aligned to one PRB.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Validation/inference overlap aligned to one PRB.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--channels", type=int, default=DEFAULT_MODEL_CHANNELS)
    parser.add_argument("--blocks", type=int, default=DEFAULT_RESIDUAL_BLOCKS)
    parser.add_argument(
        "--film",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Condition residual features on context fields.",
    )
    parser.add_argument("--workers", type=int, default=0)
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
    for key in ("epochs", "batch_size", "channels", "blocks", "patience"):
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive.")
    if (
        args.workers < 0
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        parser.error(
            "workers must be >= 0 and learning-rate must be finite and > 0."
        )
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.smoke_test:
        smoke_test()
    else:
        train(arguments)
