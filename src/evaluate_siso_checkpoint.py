"""Evaluate a SISO checkpoint on contract-compatible held-out shards.

Example:
    python src/evaluate_siso_checkpoint.py \
        --checkpoint artifacts/models/best.pt \
        --test "data/siso_h5/test_part*.h5"
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from channel_data import SISOChannelDataset, resolve_dataset_paths
from channel_ops import build_model_from_checkpoint, checkpoint_window, evaluate


def parse_args() -> argparse.Namespace:
    """Parse and validate evaluation options."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--test", required=True, nargs="+")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size must be positive and workers must be >= 0.")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive.")
    if args.amp and args.device != "cuda":
        parser.error("--amp requires --device cuda.")
    return args


def main(args: argparse.Namespace) -> None:
    """Load the model contract, validate test shards, and report NMSE."""

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = torch.device(args.device)
    model, feature_spec = build_model_from_checkpoint(checkpoint, device)

    paths = resolve_dataset_paths(args.test)
    # Passing the checkpoint spec into each adapter is the critical compatibility
    # check: a legacy checkpoint can no longer silently consume schema-v2 data.
    datasets = [SISOChannelDataset(path, feature_spec) for path in paths]
    if any(dataset.split is not None and dataset.split != "test" for dataset in datasets):
        raise ValueError("Every versioned --test shard must declare split='test'.")

    test_data = ConcatDataset(datasets)
    if args.max_samples is not None and args.max_samples < len(test_data):
        test_data = Subset(test_data, range(args.max_samples))
    loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    model = model.eval()
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    chunk_size, chunk_overlap = checkpoint_window(checkpoint["config"])
    model_nmse, ls_nmse = evaluate(
        model,
        model,
        loader,
        device,
        args.amp,
        chunk_size,
        chunk_overlap,
    )
    model_db = 10 * math.log10(max(model_nmse, 1e-12))
    ls_db = 10 * math.log10(max(ls_nmse, 1e-12))
    result = {
        "split": "test",
        "samples": len(test_data),
        "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
        "dataset_id": checkpoint["config"].get("dataset_id"),
        "input_contract": feature_spec.contract,
        "feature_spec_fingerprint": feature_spec.fingerprint,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "model_nmse": model_nmse,
        "model_nmse_db": model_db,
        "python_linear_ls_nmse": ls_nmse,
        "python_linear_ls_nmse_db": ls_db,
        "gain_over_python_linear_ls_db": ls_db - model_db,
        "checkpoint": str(args.checkpoint),
        "test_files": [str(path) for path in paths],
    }
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main(parse_args())
