"""Export a SISO checkpoint as native MATLAB inference weights.

The artifact includes the complete feature specification plus one reference
input and PyTorch outputs. MATLAB consumers must verify the specification and
numerical reference before benchmarking or evaluation.
"""

from __future__ import annotations

# Support direct script execution as well as package imports.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat

from estimation.channel_contract import (
    COMPLEX_COMPONENTS,
    IDENTITY_TRANSFORM,
    NORMALIZED_CONTRACT,
    NUM_PILOTS,
    NUM_SYMBOLS,
    PILOT_SYMBOL_INDICES,
    RESIDUAL_DILATIONS,
    SIGNAL_ROLE,
)
from data.channel_data import SISOChannelDataset
from estimation.channel_ops import build_model_from_checkpoint, checkpoint_window
from estimation.subband import predict_subbands


def conv_weight(value: torch.Tensor) -> np.ndarray:
    """Convert PyTorch ``[out,in,H,W]`` filters to MATLAB axis order."""

    return value.detach().cpu().numpy().transpose(2, 3, 1, 0)


def tensor_array(value: torch.Tensor) -> np.ndarray:
    """Return a detached CPU NumPy view of a tensor."""

    return value.detach().cpu().numpy()


def matlab_grid(value: torch.Tensor) -> np.ndarray:
    """Convert a batched PyTorch grid from NCHW to MATLAB SSCB order."""

    return tensor_array(value).transpose(2, 3, 1, 0)


def parse_args() -> argparse.Namespace:
    """Parse MATLAB export paths."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--test",
        required=True,
        type=Path,
        help="A contract-compatible test shard used for equivalence checks.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/models/best_pt_matlab.mat"),
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Serialize model weights, semantics, and parity reference tensors."""

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model, feature_spec = build_model_from_checkpoint(checkpoint)
    if feature_spec.contract != NORMALIZED_CONTRACT:
        raise ValueError("Native MATLAB export supports normalized LTE contracts only.")
    if feature_spec.output_scale != IDENTITY_TRANSFORM or any(
        feature.transform != IDENTITY_TRANSFORM
        for feature in feature_spec.features
        if feature.role == SIGNAL_ROLE
    ):
        raise ValueError(
            "MATLAB export requires identity-scaled signal features and output."
        )
    model.eval()

    dataset = SISOChannelDataset(args.test, feature_spec)
    inputs = dataset[0][0].unsqueeze(0)
    dataset.close()
    chunk_size, chunk_overlap = checkpoint_window(checkpoint["config"])
    # MATLAB exports use a concrete full-band reference width, not the CLI's
    # zero sentinel for native-band training.
    chunk_size = chunk_size or inputs.shape[-2]

    patch_input = inputs[..., :chunk_size, :]
    intermediate = model.forward_with_intermediates(patch_input)
    full_output = predict_subbands(model, inputs, chunk_size, chunk_overlap)
    deployment_inputs, _ = model.preprocessor(inputs)

    config = checkpoint["config"]
    state = checkpoint["model"]
    context = intermediate["context"]
    payload: dict[str, object] = {
        "schema_version": np.int32(2),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": np.int32(checkpoint["epoch"] + 1),
        "input_contract": feature_spec.contract,
        "feature_spec_json": json.dumps(feature_spec.to_dict(), sort_keys=True),
        "feature_spec_fingerprint": feature_spec.fingerprint,
        "feature_names": ",".join(feature_spec.feature_names),
        "num_subcarriers": np.int32(inputs.shape[-2]),
        "num_symbols": np.int32(NUM_SYMBOLS),
        "num_pilots": np.int32(NUM_PILOTS),
        "complex_components": np.int32(COMPLEX_COMPONENTS),
        "pilot_symbol_indices_zero_based": np.asarray(
            PILOT_SYMBOL_INDICES, dtype=np.int32
        ),
        # MATLAB indices are one-based.
        "context_feature_indices": np.asarray(feature_spec.context_indices) + 1,
        "ls_feature_indices": np.asarray(
            [feature_spec.index("h_ls_real"), feature_spec.index("h_ls_imag")]
        )
        + 1,
        "channels": np.int32(config["channels"]),
        "blocks": np.int32(config["blocks"]),
        "use_film": np.uint8(bool(config.get("film", False))),
        "chunk_size": np.int32(chunk_size),
        "chunk_overlap": np.int32(chunk_overlap),
        "num_parameters": np.int32(sum(p.numel() for p in model.parameters())),
        "stem_weight": conv_weight(state["stem.weight"]),
        "stem_bias": tensor_array(state["stem.bias"]),
        "head_weight": conv_weight(state["head.weight"]),
        "head_bias": tensor_array(state["head.bias"]),
        # MATLAB consumes the canonical post-transform feature tensor. Raw
        # metadata are retained separately for adapter parity diagnostics.
        "reference_input": matlab_grid(deployment_inputs),
        "reference_raw_input": matlab_grid(inputs),
        "reference_preprocessed_input": matlab_grid(
            intermediate["preprocessed_input"]
        ),
        "reference_patch_output": matlab_grid(intermediate["output"]),
        "reference_full_output": matlab_grid(full_output),
        "reference_context": tensor_array(context).T.reshape(
            1, 1, len(feature_spec.context_indices), -1
        ),
        "reference_folded_output": matlab_grid(intermediate["folded_output"]),
        "reference_head_output": matlab_grid(intermediate["head_output"]),
        "reference_correction": matlab_grid(intermediate["correction"]),
        "reference_baseline": matlab_grid(intermediate["baseline"]),
        "reference_stem_output": matlab_grid(intermediate["stem_output"]),
    }
    for index in range(int(config["blocks"])):
        payload[f"reference_block{index + 1}_output"] = matlab_grid(
            intermediate[f"block{index + 1}_output"]
        )

        prefix = f"blocks.{index}.layers"
        matlab_prefix = f"block{index + 1}"
        payload[f"{matlab_prefix}_dilation"] = np.int32(
            RESIDUAL_DILATIONS[index % len(RESIDUAL_DILATIONS)]
        )
        payload[f"{matlab_prefix}_norm_scale"] = tensor_array(
            state[f"{prefix}.0.weight"]
        )
        payload[f"{matlab_prefix}_norm_offset"] = tensor_array(
            state[f"{prefix}.0.bias"]
        )
        payload[f"{matlab_prefix}_depthwise_weight"] = conv_weight(
            state[f"{prefix}.2.weight"]
        )
        payload[f"{matlab_prefix}_depthwise_bias"] = tensor_array(
            state[f"{prefix}.2.bias"]
        )
        payload[f"{matlab_prefix}_expand_weight"] = conv_weight(
            state[f"{prefix}.3.weight"]
        )
        payload[f"{matlab_prefix}_expand_bias"] = tensor_array(
            state[f"{prefix}.3.bias"]
        )
        payload[f"{matlab_prefix}_project_weight"] = conv_weight(
            state[f"{prefix}.5.weight"]
        )
        payload[f"{matlab_prefix}_project_bias"] = tensor_array(
            state[f"{prefix}.5.bias"]
        )
        if model.use_film:
            weight = state[f"film_generators.{index}.weight"]
            payload[f"{matlab_prefix}_film_weight"] = tensor_array(weight).T.reshape(
                1, 1, len(feature_spec.context_indices), -1
            )
            payload[f"{matlab_prefix}_film_bias"] = tensor_array(
                state[f"film_generators.{index}.bias"]
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    savemat(args.output, payload, do_compression=True, long_field_names=True)
    print(f"Saved MATLAB weights and references: {args.output}")
    print(
        f"epoch={checkpoint['epoch'] + 1}; parameters={payload['num_parameters']}; "
        f"chunk={chunk_size}; overlap={chunk_overlap}; "
        f"feature_spec={feature_spec.fingerprint}"
    )


if __name__ == "__main__":
    main(parse_args())
