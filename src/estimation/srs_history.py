"""Versioned inputs for DMRS plus one optional associated SRS observation.

Physical inputs use complex channel units, total complex noise variance after
pilot division, channel power (not received power), and Hz. One
input-only RMS scale is shared by every observation of a sample/receive branch.
This module does not infer an LTE transmission schedule from RRC parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch
from torch import Tensor

from estimation.channel_contract import NUM_SYMBOLS, PILOT_SYMBOL_INDICES


CONTRACT = {
    "name": "lte_dmrs_optional_srs_v3",
    "revision": "no_age_single_associated_srs",
    "dmrs_shape": "B,R,4,2,K",
    "dmrs_features": ["h_ls_real", "h_ls_imag", "noise_variance", "channel_power_est"],
    "srs_shape": "B,R,5,K",
    "srs_features": ["h_srs_real", "h_srs_imag", "mask", "noise_variance", "channel_power_est"],
    "srs_association": "one receiver-associated observation for this PUSCH; no temporal history or age feature",
    "missing_srs": "mask=0; all SRS features gated to zero; DMRS input retained",
    "doppler_shape": "B,1",
    "doppler_unit": "Hz; supplied estimate, not inferred by this model",
    "output_shape": "B,R,2,K,14",
    "pilot_symbols_zero_based": list(PILOT_SYMBOL_INDICES),
    "normalization": "shared noisy-DMRS RMS per sample/Rx; powers divided by RMS squared",
    "noise_convention": "total complex variance in channel-estimate domain",
    "scope": "one UE, one unprecoded transmit port; contiguous PUSCH allocation",
    "power_estimator": "max(mean_K(abs(H_LS)**2)-mean_K(noise_variance),0), per pilot/Rx",
}
CONTRACT_FINGERPRINT = hashlib.sha256(
    json.dumps(CONTRACT, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()


@dataclass
class HistoryInputs:
    """Keep normalized model tensors and physical amplitude restoration scale."""

    dmrs: Tensor
    srs: Tensor
    doppler: Tensor
    scale: Tensor

    def model_args(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return arguments in the versioned ONNX input order."""
        return self.dmrs, self.srs, self.doppler


def validate_inputs(dmrs: Tensor, srs: Tensor, doppler: Tensor) -> None:
    """Reject invalid shapes/units at the Python boundary, before inference."""
    if dmrs.ndim != 5 or dmrs.shape[2:4] != (4, 2) or min(dmrs.shape[:2]) < 1 or dmrs.shape[-1] < 1:
        raise ValueError("DMRS must have shape [B,R,4,2,K] with positive B,R,K.")
    if (srs.ndim != 4 or srs.shape[:2] != dmrs.shape[:2]
            or srs.shape[2] != 5 or srs.shape[-1] != dmrs.shape[-1]):
        raise ValueError("SRS must have shape [B,R,5,K] matching DMRS; old age/history inputs are rejected.")
    if doppler.shape != (dmrs.shape[0], 1):
        raise ValueError("Doppler must have shape [B,1].")
    for value in (dmrs, srs, doppler):
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError("Inputs must be finite float32.")
        if value.device != dmrs.device:
            raise ValueError("Inputs must use the same device.")
    mask = srs[:, :, 2]
    if ((mask != 0) & (mask != 1)).any():
        raise ValueError("SRS mask must be binary.")
    if (dmrs[:, :, 2:] < 0).any() or (srs[:, :, 3:] < 0).any() or (doppler < 0).any():
        raise ValueError("Noise/power/Doppler must be nonnegative.")


def pack_observations(
    h_dmrs: np.ndarray,
    noise_dmrs: np.ndarray,
    h_srs: np.ndarray,
    srs_mask: np.ndarray,
    noise_srs: np.ndarray,
    doppler_hz: np.ndarray,
) -> HistoryInputs:
    """Pack measured channels, without reading targets or RRC configuration.

    h_dmrs: complex [B,R,2,K]; h_srs: complex [B,R,K]. Noise arrays
    broadcast to the corresponding channel shape; mask has the SRS shape and
    marks actual pilot measurements only. No SRS age or temporal join is used.
    Return float32 CPU tensors. Statistics use only observed REs.
    """
    h_dmrs, h_srs = np.asarray(h_dmrs), np.asarray(h_srs)
    if (not np.iscomplexobj(h_dmrs) or not np.iscomplexobj(h_srs)
            or h_dmrs.ndim != 4 or h_dmrs.shape[2] != 2 or h_srs.ndim != 3
            or h_srs.shape[:2] != h_dmrs.shape[:2] or h_srs.shape[-1] != h_dmrs.shape[-1]
            or min(h_dmrs.shape) < 1):
        raise ValueError("Expected complex DMRS [B,R,2,K] and associated SRS [B,R,K].")
    noise_dmrs = np.broadcast_to(noise_dmrs, h_dmrs.shape).astype(np.float32)
    noise_srs = np.broadcast_to(noise_srs, h_srs.shape).astype(np.float32)
    mask = np.broadcast_to(srs_mask, h_srs.shape).astype(np.float32)
    if any(not np.isfinite(v).all() for v in (h_dmrs, h_srs, noise_dmrs, noise_srs, mask)):
        raise ValueError("Observations and metadata must be finite.")
    if any((v < 0).any() for v in (noise_dmrs, noise_srs)):
        raise ValueError("Noise must be nonnegative.")
    if ((mask != 0) & (mask != 1)).any():
        raise ValueError("Mask must be binary.")
    dmrs_energy = np.abs(h_dmrs).astype(np.float32) ** 2
    scale_squared = np.maximum(dmrs_energy.mean(axis=(2, 3), keepdims=True), 1e-8)
    power_dmrs = np.maximum((dmrs_energy - noise_dmrs).mean(axis=-1, keepdims=True), 0)
    count = np.maximum(mask.sum(axis=-1, keepdims=True), 1)
    power_srs = np.maximum(
        ((np.abs(h_srs) ** 2 - noise_srs) * mask).sum(axis=-1, keepdims=True) / count, 0
    )
    scale = np.sqrt(scale_squared)
    normalized_dmrs = h_dmrs / scale
    normalized_srs = h_srs / scale[:, :, 0]
    dmrs = np.stack((normalized_dmrs.real, normalized_dmrs.imag,
                     noise_dmrs / scale_squared,
                     np.broadcast_to(power_dmrs / scale_squared, h_dmrs.shape)), axis=2)
    srs_scale_squared = scale_squared[:, :, 0]
    srs = np.stack((normalized_srs.real * mask, normalized_srs.imag * mask, mask,
                    noise_srs / srs_scale_squared * mask,
                    np.broadcast_to(power_srs / srs_scale_squared, h_srs.shape) * mask), axis=2)
    result = HistoryInputs(
        torch.from_numpy(np.ascontiguousarray(dmrs, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(srs, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(doppler_hz, dtype=np.float32)),
        torch.from_numpy(scale.astype(np.float32)),
    )
    validate_inputs(*result.model_args())
    return result


def scatter_srs(
    subcarriers: np.ndarray, values: np.ndarray, allocation_start: int, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Scatter one SRS event on absolute active-UL-grid subcarrier indices.

    Values have shape [...,N_RE]; output and binary mask have shape [...,K].
    Both coordinate systems must use the same origin (not FFT-bin indices).
    Hopping/comb/port separation must already have been resolved by the receiver.
    """
    subcarriers, values = np.asarray(subcarriers), np.asarray(values)
    if (subcarriers.ndim != 1 or not np.issubdtype(subcarriers.dtype, np.integer)
            or values.ndim < 1 or values.shape[-1] != len(subcarriers)
            or not np.iscomplexobj(values) or not np.isfinite(values).all()
            or width < 1 or allocation_start < 0 or (subcarriers < 0).any()
            or len(np.unique(subcarriers)) != len(subcarriers)):
        raise ValueError("Invalid/duplicate SRS coordinates, values or allocation.")
    local = subcarriers - allocation_start
    keep = (local >= 0) & (local < width)
    output = np.zeros((*values.shape[:-1], width), dtype=np.complex64)
    mask = np.zeros(output.shape, dtype=np.float32)
    output[..., local[keep]] = values[..., keep]
    mask[..., local[keep]] = 1
    return output, mask


def normalize_target(target: np.ndarray, scale: Tensor) -> Tensor:
    """Normalize complex truth [B,R,K,14] using the input-only RMS scale."""
    target = np.asarray(target)
    if (target.ndim != 4 or target.shape[-1] != NUM_SYMBOLS
            or not np.iscomplexobj(target) or not np.isfinite(target).all()
            or target.shape[:2] != tuple(scale.shape[:2])):
        raise ValueError("Expected finite complex target [B,R,K,14].")
    normalized = target / scale.numpy()
    return torch.from_numpy(np.stack((normalized.real, normalized.imag), axis=2).astype(np.float32))
