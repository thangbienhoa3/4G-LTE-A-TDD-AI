"""Train the neural receiver on a CUDA GPU with resumable checkpoints.

Example in a notebook:
    %run src/train_neural_receiver.py --checkpoint-dir /content/checkpoints

Example in a terminal:
    python src/train_neural_receiver.py --checkpoint-dir artifacts/checkpoints/neural_receiver
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from neural_receiver_core import E2ESystem, device, ebno_db_max, ebno_db_min


def parse_args() -> argparse.Namespace:
    """Parse and validate neural-receiver training options."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("artifacts/checkpoints/neural_receiver"),
        help="Use a persistent path such as Google Drive.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore an existing latest checkpoint and start from iteration zero.",
    )
    args = parser.parse_args()
    for name in ("iterations", "batch_size", "checkpoint_every", "log_every"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")
    return args


def save_checkpoint(
    path: Path,
    model: E2ESystem,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    args: argparse.Namespace,
) -> None:
    """Atomically save enough state to resume one training run."""

    payload = {
        "iteration": iteration,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": {
            "iterations": args.iterations,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "ebno_db_min": ebno_db_min,
            "ebno_db_max": ebno_db_max,
            "seed": args.seed,
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_evaluation_weights(path: Path, model: E2ESystem) -> None:
    """Atomically save only the neural receiver's evaluation weights."""

    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(model.neural_receiver.state_dict(), temporary)
    temporary.replace(path)


def main(args: argparse.Namespace) -> None:
    """Train on simulated OFDM batches until completion or interruption."""

    if not torch.cuda.is_available() or device.type != "cuda":
        raise RuntimeError(
            "Training requires an A100/CUDA session. Current device: " f"{device}"
        )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    latest_path = args.checkpoint_dir / "latest.pt"
    weights_path = args.checkpoint_dir / "neural_receiver_weights.pt"

    print("Device:", device)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Checkpoint directory:", args.checkpoint_dir.resolve())

    # Eager mode is intentional: the original notebook failed because the
    # torch.compile C++ compiler was unavailable in its runtime.
    model = E2ESystem("neural-receiver", training=True)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    start_iteration = 0

    if latest_path.exists() and not args.fresh:
        checkpoint = torch.load(
            latest_path, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_iteration = int(checkpoint["iteration"]) + 1
        print(f"Resuming from iteration {start_iteration:,}")

    last_completed = start_iteration - 1
    try:
        for iteration in range(start_iteration, args.iterations):
            sampled_ebno = torch.empty(1, device=device).uniform_(
                ebno_db_min, ebno_db_max
            )
            rate = model(args.batch_size, sampled_ebno)
            loss = -rate

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            last_completed = iteration

            if iteration % args.log_every == 0:
                print(
                    f"Iteration {iteration:>6}/{args.iterations}  "
                    f"Rate: {rate.item():.4f} bit"
                )

            if (iteration + 1) % args.checkpoint_every == 0:
                save_checkpoint(latest_path, model, optimizer, iteration, args)
                save_evaluation_weights(weights_path, model)
                print(f"Saved checkpoint at iteration {iteration:,}")
    except KeyboardInterrupt:
        print("Training interrupted; saving progress before exit.")
    finally:
        if last_completed >= 0:
            save_checkpoint(latest_path, model, optimizer, last_completed, args)
            save_evaluation_weights(weights_path, model)
            print(f"Latest checkpoint: {latest_path}")
            print(f"Evaluation weights: {weights_path}")


if __name__ == "__main__":
    main(parse_args())
