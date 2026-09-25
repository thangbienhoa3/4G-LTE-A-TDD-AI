"""Train a compact PUSCH SISO channel estimator using PyTorch.

Dataset contract (float32, saved with torch.save):
    {"X_input": tensor[N, 7, 1200, 2],
     "Y_target": tensor[N, 2, 1200, 14]}

Feature order: Re(H_LS), Im(H_LS), Re(H_SRS), Im(H_SRS), noise
variance, Doppler in Hz, and SRS age in ms. Noise is E[|n|^2] in
channel-estimate units after LS
division, NOT SNR in dB. Convert SNR using the known reference power.
Broadcast scalar metadata over frequency/pilots. Align SRS to the same 1200
allocated carriers and phase/amplitude reference as LS; repeat the latest SRS
in both columns.
LS must already be divided by the actual transmitted DM-RS sequence.
Targets are clean channel coefficients, never noisy LS estimates.

Pilot indices are zero-based 3 and 10. These tensors describe a full-band,
14-symbol allocation; other allocations require an explicit mask/design.
Split independent channel trajectories/UE sessions into train and validation
files BEFORE export to prevent adjacent-subframe leakage. Normalize Sionna
channels consistently across LS, SRS, noise and target; do not independently
normalize an old SRS and the current channel. No simulator is imported here.

Ideas adapted from Neural_Receiver.ipynb and neural_receiver_core.py:
complex real/imaginary features, log noise conditioning, residual CNNs,
and separate validation baselines. Unlike that LLR receiver, the objective
here is supervised channel NMSE. Separable dilated convolutions run at the
two-pilot resolution; a small head predicts all 14 symbols as LS corrections.
SRS aging is learned from data, without an assumed deterministic phase fix.

Examples:
    python train_siso_channel_estimator.py --train train.pt --val val.pt
    python train_siso_channel_estimator.py --train train.pt --val val.pt \
        --device cuda --amp --benchmark --epochs 50
    python train_siso_channel_estimator.py --train train.pt --val val.pt \
        --resume checkpoints_siso/latest.pt --epochs 100
    python train_siso_channel_estimator.py --smoke-test

CUDA AMP and channels-last are optional. Compilation is opt-in because the
existing notebook encountered missing compiler support. Latency is measured,
not guaranteed; benchmark excludes data transfer and receiver processing.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset


NUM_SUBCARRIERS = 1200
NUM_SYMBOLS = 14
FEATURE_NAMES = (
    "h_ls_real", "h_ls_imag", "h_srs_real", "h_srs_imag",
    "noise_variance", "doppler_hz", "srs_age_ms",
)
NUM_INPUT_FEATURES = len(FEATURE_NAMES)
PILOT_SYMBOL_INDICES = (3, 10)
NUM_PILOTS = len(PILOT_SYMBOL_INDICES)
COMPLEX_COMPONENTS = 2

# Named slices keep the tensor contract visible where features are transformed.
LS_FEATURES = slice(0, 2)
CHANNEL_FEATURES = slice(0, 4)
METADATA_FEATURES = slice(4, NUM_INPUT_FEATURES)
NOISE_VARIANCE_INDEX = FEATURE_NAMES.index("noise_variance")
DOPPLER_INDEX = FEATURE_NAMES.index("doppler_hz")
SRS_AGE_INDEX = FEATURE_NAMES.index("srs_age_ms")
NOISE_VARIANCE_FEATURE = slice(NOISE_VARIANCE_INDEX, NOISE_VARIANCE_INDEX + 1)
DOPPLER_FEATURE = slice(DOPPLER_INDEX, DOPPLER_INDEX + 1)
SRS_AGE_FEATURE = slice(SRS_AGE_INDEX, SRS_AGE_INDEX + 1)


class SISOChannelDataset(Dataset):
    """Memory-map a tensor dictionary and validate each accessed sample."""

    def __init__(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        self.inputs = payload["X_input"]
        self.targets = payload["Y_target"]
        for name, value, shape in (
            (
                "X_input",
                self.inputs,
                (NUM_INPUT_FEATURES, NUM_SUBCARRIERS, NUM_PILOTS),
            ),
            (
                "Y_target",
                self.targets,
                (COMPLEX_COMPONENTS, NUM_SUBCARRIERS, NUM_SYMBOLS),
            ),
        ):
            if not isinstance(value, Tensor) or value.dtype != torch.float32:
                raise ValueError(f"{name} must be a float32 tensor.")
            if value.ndim != 4 or tuple(value.shape[1:]) != shape:
                raise ValueError(f"{name} must have shape [N, {shape}].")
        if len(self.inputs) == 0 or len(self.inputs) != len(self.targets):
            raise ValueError("Input and target counts must match and be nonzero.")

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        inputs, target = self.inputs[index], self.targets[index]
        if not torch.isfinite(inputs).all() or not torch.isfinite(target).all():
            raise ValueError(f"Sample {index} contains NaN or infinity.")
        if (inputs[METADATA_FEATURES] < 0).any():
            raise ValueError("Noise variance, Doppler and SRS age must be >= 0.")
        return inputs, target


class SeparableResidualBlock(nn.Module):
    """Mix frequency neighbors and both pilots with a low-cost residual block."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(1, channels),
            nn.SiLU(),
            nn.Conv2d(
                channels, channels, 3, padding=(dilation, 1),
                dilation=(dilation, 1), groups=channels,
            ),
            nn.Conv2d(channels, channels * 2, 1),
            nn.SiLU(),
            nn.Conv2d(channels * 2, channels, 1),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs + self.layers(inputs)


class SISOChannelEstimator(nn.Module):
    """Estimate a full SISO channel grid from two pilot observations."""

    def __init__(self, channels: int = 32, blocks: int = 4) -> None:
        super().__init__()
        if channels < 1 or blocks < 1:
            raise ValueError("channels and blocks must be positive.")
        first_pilot, last_pilot = PILOT_SYMBOL_INDICES
        pilot_span = last_pilot - first_pilot
        # Linear interpolation supplies a physically meaningful initial estimate;
        # clamping extends the nearest pilot outside the observed symbol interval.
        alpha = (
            (torch.arange(NUM_SYMBOLS).float() - first_pilot) / pilot_span
        ).clamp(0, 1)
        self.register_buffer("alpha", alpha.view(1, 1, 1, -1))
        self.stem = nn.Conv2d(NUM_INPUT_FEATURES, channels, 1)
        self.blocks = nn.Sequential(*(
            SeparableResidualBlock(channels, 2 ** (index % 4))
            for index in range(blocks)
        ))
        self.head = nn.Conv2d(2 * channels, 2 * NUM_SYMBOLS, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def baseline(self, inputs: Tensor) -> Tensor:
        """Return linear LS interpolation with constant boundary extension."""
        pilots = inputs[:, LS_FEATURES]
        return pilots[..., :1] * (1 - self.alpha) + pilots[..., 1:] * self.alpha

    def forward(self, inputs: Tensor) -> Tensor:
        expected_shape = (NUM_INPUT_FEATURES, NUM_SUBCARRIERS, NUM_PILOTS)
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != expected_shape:
            raise ValueError(f"Expected input shape [B, {expected_shape}].")

        inputs = inputs.float()
        # Derive scale only from LS observations to avoid leaking target data and
        # to make the network insensitive to a common channel-amplitude factor.
        power = (
            inputs[:, LS_FEATURES]
            .square()
            .sum(1, keepdim=True)
            .mean((2, 3), True)
        )
        scale = power.clamp_min(1e-8).sqrt()
        noise = inputs[:, NOISE_VARIANCE_FEATURE].clamp_min(0) / scale.square()
        # Log compression keeps wide-ranging physical metadata numerically close
        # to the normalized complex-channel features seen by the CNN.
        features = torch.cat((
            inputs[:, CHANNEL_FEATURES] / scale,
            noise.clamp_min(1e-10).log10() / 10,
            torch.log1p(inputs[:, DOPPLER_FEATURE].clamp_min(0)) / math.log(1001),
            torch.log1p(inputs[:, SRS_AGE_FEATURE].clamp_min(0)) / math.log(101),
        ), dim=1)
        hidden = self.blocks(self.stem(features))
        # Fold the two pilot positions into channels so the output head can infer
        # all symbols without running the main CNN on the full time dimension.
        hidden = torch.cat((hidden[..., :1], hidden[..., 1:]), dim=1)
        correction = self.head(hidden).squeeze(-1)
        correction = correction.reshape(
            -1, COMPLEX_COMPONENTS, NUM_SYMBOLS, NUM_SUBCARRIERS,
        )
        correction = correction.transpose(2, 3).float()
        # Zero-initialized corrections make the model start exactly at the LS
        # interpolation baseline and learn only the residual estimation error.
        return self.baseline(inputs) + correction * scale


def sample_nmse(prediction: Tensor, target: Tensor) -> Tensor:
    """Compute per-example complex NMSE in FP32, with a deep-fade floor."""
    # Averaging real and imaginary squared errors differs from complex MSE only
    # by a common factor, which cancels in the normalized ratio.
    error = (prediction.float() - target.float()).square().mean((1, 2, 3))
    power = target.float().square().mean((1, 2, 3)).clamp_min(1e-8)
    return error / power


def rotate_channels(inputs: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Apply the same random complex phase to LS, SRS and clean target."""
    phase = torch.rand(inputs.shape[0], 1, 1, device=inputs.device) * 2 * math.pi
    cosine, sine = phase.cos(), phase.sin()
    inputs, target = inputs.clone(), target.clone()
    # A shared rotation preserves the physical relationship among LS, SRS, and
    # target while discouraging dependence on an arbitrary absolute phase.
    for value, pairs in ((inputs, (0, 2)), (target, (0,))):
        for index in pairs:
            real, imag = value[:, index].clone(), value[:, index + 1].clone()
            value[:, index] = real * cosine - imag * sine
            value[:, index + 1] = real * sine + imag * cosine
    return inputs, target


@torch.inference_mode()
def evaluate(
    model: nn.Module, baseline: SISOChannelEstimator, loader: DataLoader,
    device: torch.device, amp: bool,
) -> tuple[float, float]:
    """Average per-example NMSE, including a comparable LS baseline."""
    model.eval()
    totals = torch.zeros(2, device=device)
    count = 0
    for inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            prediction = model(inputs)
        totals[0] += sample_nmse(prediction, target).sum()
        totals[1] += sample_nmse(baseline.baseline(inputs), target).sum()
        count += len(inputs)
    return tuple((totals / count).tolist())


@torch.inference_mode()
def benchmark(model: nn.Module, inputs: Tensor, amp: bool, runs: int = 100) -> None:
    """Report warmed batch-one latency, including input preprocessing."""
    model.eval()
    inputs = inputs[:1].contiguous()
    device = inputs.device
    timings = []
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        for _ in range(20):
            model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for _ in range(runs):
            start = time.perf_counter()
            model(inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start) * 1000)
    values = torch.tensor(timings)
    print(f"Batch=1 model latency ({device}, AMP={amp}): "
          f"p50={values.median():.3f} ms, p95={values.quantile(0.95):.3f} ms; "
          "excludes host/device transfers and other receiver stages.")


def save_checkpoint(path: Path, payload: dict) -> None:
    """Replace an epoch checkpoint atomically after serialization succeeds."""
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args: argparse.Namespace) -> None:
    """Train, validate and save both latest and best validation checkpoints."""
    if args.train is None or args.val is None:
        raise ValueError("Provide separate --train and --val tensor files.")
    if args.train.resolve() == args.val.resolve():
        raise ValueError("Training and validation must use different files.")
    device = torch.device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("--amp is supported only on CUDA in this trainer.")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = dict(
        batch_size=args.batch_size, num_workers=args.workers,
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(
        SISOChannelDataset(args.train), shuffle=True, generator=generator,
        **loader_options,
    )
    val_loader = DataLoader(SISOChannelDataset(args.val), **loader_options)
    model = SISOChannelEstimator(args.channels, args.blocks).to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    start_epoch, best_nmse, stale_epochs = 0, float("inf"), 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        for key in ("channels", "blocks"):
            if checkpoint["config"][key] != getattr(args, key):
                raise ValueError(f"Resume requires matching --{key}.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_nmse = checkpoint["best_nmse"]
        stale_epochs = checkpoint["stale_epochs"]
        torch.set_rng_state(checkpoint["rng"])
        generator.set_state(checkpoint["loader_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    # Save unwrapped weights so inference does not require a compiler.
    runner = torch.compile(model) if args.compile else model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device={device}; parameters={sum(p.numel() for p in model.parameters()):,}")
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    for epoch in range(start_epoch, args.epochs):
        runner.train()
        total, count = torch.zeros((), device=device), 0
        for inputs, target in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            if args.phase_augmentation:
                inputs, target = rotate_channels(inputs, target)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=args.amp):
                prediction = runner(inputs)
                loss = sample_nmse(prediction, target).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss; inspect data scaling.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach() * len(inputs)
            count += len(inputs)
        val_nmse, ls_nmse = evaluate(runner, model, val_loader, device, args.amp)
        if not math.isfinite(val_nmse):
            raise FloatingPointError("Non-finite validation NMSE.")
        scheduler.step(val_nmse)
        improved = val_nmse < best_nmse
        stale_epochs = 0 if improved else stale_epochs + 1
        best_nmse = min(best_nmse, val_nmse)
        metrics = dict(
            epoch=epoch + 1, train_nmse=(total / count).item(),
            val_nmse=val_nmse, val_nmse_db=10 * math.log10(max(val_nmse, 1e-12)),
            ls_nmse_db=10 * math.log10(max(ls_nmse, 1e-12)),
            learning_rate=optimizer.param_groups[0]["lr"],
        )
        print(json.dumps(metrics))
        payload = dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
            epoch=epoch, best_nmse=best_nmse, stale_epochs=stale_epochs,
            config=config, feature_names=FEATURE_NAMES,
            pilot_indices=PILOT_SYMBOL_INDICES,
            rng=torch.get_rng_state(), loader_rng=generator.get_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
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
        inputs, _ = next(iter(val_loader))
        benchmark(runner, inputs.to(device), args.amp)


def smoke_test() -> None:
    """Check data loading, interpolation, gradients and one update on CPU.

    Synthetic tensors are plumbing checks, not evidence of channel accuracy.
    """
    torch.manual_seed(42)
    torch.set_num_threads(2)
    inputs = torch.randn(2, NUM_INPUT_FEATURES, NUM_SUBCARRIERS, NUM_PILOTS)
    inputs[:, 4] = 0.01
    inputs[:, 5] = 100
    inputs[:, 6] = 2
    model = SISOChannelEstimator()
    target = model.baseline(inputs).detach() * 0.8
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "samples.pt"
        torch.save({"X_input": inputs, "Y_target": target}, path)
        batch, truth = next(iter(DataLoader(SISOChannelDataset(path), batch_size=2)))
        prediction = model(batch)
        assert prediction.shape == (
            2, COMPLEX_COMPONENTS, NUM_SUBCARRIERS, NUM_SYMBOLS,
        )
        torch.testing.assert_close(prediction, model.baseline(batch))
        torch.testing.assert_close(
            prediction[..., PILOT_SYMBOL_INDICES[0]], batch[:, LS_FEATURES, :, 0],
        )
        torch.testing.assert_close(
            prediction[..., PILOT_SYMBOL_INDICES[1]], batch[:, LS_FEATURES, :, 1],
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        initial = sample_nmse(prediction, truth).mean()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            loss = sample_nmse(model(batch), truth).mean()
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all()
                       for p in model.parameters())
            optimizer.step()
        final = sample_nmse(model(batch), truth).mean()
        assert final < initial, "Failed to learn the simple smoke-test correction."
        save_checkpoint(Path(directory) / "model.pt", {"model": model.state_dict()})
        clone = SISOChannelEstimator()
        clone.load_state_dict(torch.load(
            Path(directory) / "model.pt", weights_only=True,
        )["model"])
        torch.testing.assert_close(clone(batch), model(batch))
        rotated, rotated_target = rotate_channels(batch, truth)
        torch.testing.assert_close(
            rotated[:, :2].square().sum(1), batch[:, :2].square().sum(1),
        )
        assert rotated_target.shape == truth.shape
    print(f"Smoke test passed: shapes, pilot alignment, gradients, learning, "
          f"phase augmentation and checkpoint; NMSE {initial.item():.5f} "
          f"-> {final.item():.5f}.")


def parse_args() -> argparse.Namespace:
    """Parse training configuration and reject invalid numeric options."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints_siso"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--phase-augmentation", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    for key in ("epochs", "batch_size", "channels", "blocks", "patience"):
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive.")
    if args.workers < 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("workers must be >= 0 and learning-rate must be finite and > 0.")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.smoke_test:
        smoke_test()
    else:
        train(arguments)
