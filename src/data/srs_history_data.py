"""Small reproducible CE experiments; synthetic trajectories are not LTE waveforms.

The simulator evaluates an analytic multipath response with sum-of-sinusoids
time evolution. It omits SC-FDMA, ICI/ISI, decoding and RRC schedule validation.
Legacy HDF5 import explicitly disables SRS: interpolated SRS cannot establish
the original measured-RE mask or a four-event history.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor

from estimation.srs_history import CONTRACT_FINGERPRINT, HISTORY_LENGTH, HistoryInputs, normalize_target, pack_observations, scatter_srs


PROFILES = {
    "EPA": ([0, 30, 70, 90, 110, 190, 410], [0, -1, -2, -3, -8, -17.2, -20.8]),
    "EVA": ([0, 30, 150, 310, 370, 710, 1090, 1730, 2510], [0, -1.5, -1.4, -3.6, -.6, -9.1, -7, -12, -16.9]),
    "ETU": ([0, 50, 120, 200, 230, 500, 1600, 2300, 5000], [-1, -1, -1, 0, 0, 0, -3, -5, -7]),
}


@dataclass
class ExperimentData:
    """Store one fixed split in memory so epochs never reread compressed shards."""

    inputs: HistoryInputs
    target: Tensor
    legacy: Tensor
    groups: list[str]
    trajectory_ids: list[int]
    provenance: dict


def _complex_noise(rng: np.random.Generator, shape: tuple, power: float) -> np.ndarray:
    return ((rng.normal(size=shape) + 1j * rng.normal(size=shape)) * np.sqrt(power / 2)).astype(np.complex64)


def legacy_view(inputs: HistoryInputs, nominal_noise: np.ndarray) -> Tensor:
    """Adapt identical observations to v2, using latest nonempty SRS interpolation.

    SNR is reconstructed only for the frozen v2 baseline, whose input requires
    unit-expected-channel-power reference SNR; v3 never receives this feature.
    nominal_noise is the provided physical (pre-RMS) noise variance [B].
    """
    dmrs, srs = inputs.dmrs.numpy(), inputs.srs.numpy()
    b, r, _, _, k = dmrs.shape
    if r != 1:
        raise ValueError("Legacy comparison supports R=1 only.")
    result = np.zeros((b, 7, k, 2), dtype=np.float32)
    result[:, :2] = dmrs[:, 0, :2].transpose(0, 1, 3, 2)
    for i in range(b):
        nonempty = np.flatnonzero(srs[i, 0, :, 2].sum(-1) > 0)
        age = 10.0
        if len(nonempty):
            j = min(nonempty, key=lambda n: srs[i, 0, n, 3].max())
            observed = np.flatnonzero(srs[i, 0, j, 2])
            age = float(srs[i, 0, j, 3, observed].mean())
            for component in range(2):
                values = np.interp(np.arange(k), observed, srs[i, 0, j, component, observed])
                result[i, 2 + component] = values[:, None]
        result[i, 6] = np.clip((age - 1) / 9, 0, 1)
    result[:, 4] = np.clip((-10 * np.log10(np.maximum(nominal_noise, 1e-12)) + 5) / 35, 0, 1)[:, None, None]
    result[:, 5] = inputs.doppler.numpy()[:, :, None] / 300
    return torch.from_numpy(result)


def synthetic_split(count: int, width: int, seed_start: int, *, history: int = HISTORY_LENGTH) -> ExperimentData:
    """Generate independent seeded trajectories with masked comb/hopping events.

    Each seed owns an entire sample, including all history; splits must use
    disjoint seed intervals. Doppler is supplied exactly (oracle metadata),
    while noise metadata has independent log-normal estimation error.
    """
    if count < 1 or width < 12 or width > 600 or width % 12 or history < 1:
        raise ValueError("Require count/history > 0 and PRB-aligned 12 <= K <= 600.")
    h_dmrs = np.empty((count, 1, 2, width), dtype=np.complex64)
    h_srs = np.zeros((count, 1, history, width), dtype=np.complex64)
    mask = np.zeros(h_srs.shape, dtype=np.float32)
    age = np.empty((count, 1, history, 1), dtype=np.float32)
    noise_dmrs = np.empty((count, 1, 2, 1), dtype=np.float32)
    noise_srs = np.empty((count, 1, history, 1), dtype=np.float32)
    truth = np.empty((count, 1, width, 14), dtype=np.complex64)
    doppler = np.empty((count, 1), dtype=np.float32)
    nominal_noise, groups = [], []
    allocation_start = (600 - width) // 2
    frequency_hz = (np.arange(allocation_start, allocation_start + width) - 300) * 15000
    for i in range(count):
        rng = np.random.default_rng(seed_start + i)
        profile = str(rng.choice(list(PROFILES)))
        fd = float(rng.choice([0, 5, 30, 70, 100, 300]))
        snr_db = float(rng.uniform(-5, 30))
        variance = 10 ** (-snr_db / 10)
        ages = float(rng.choice([1, 2, 5, 10])) + 10 * np.arange(history)
        times_ms = np.concatenate(((np.arange(14) + .5) / 14, 1 - ages))
        delays_ns, gains_db = PROFILES[profile]
        gains = 10 ** (np.asarray(gains_db) / 10)
        gains /= gains.sum()
        # A shared oscillator realization gives coherent current/history channels.
        oscillators = 24
        angles = rng.uniform(-np.pi, np.pi, (len(gains), oscillators))
        phases = rng.uniform(-np.pi, np.pi, (len(gains), oscillators))
        taps = np.exp(1j * (phases[..., None] + 2 * np.pi * fd * np.cos(angles)[..., None]
                           * times_ms[None, None, :] / 1000)).sum(1) / np.sqrt(oscillators)
        taps *= np.sqrt(gains[:, None])
        basis = np.exp(-2j * np.pi * frequency_hz[:, None] * np.asarray(delays_ns)[None] * 1e-9)
        channel = (basis @ taps).astype(np.complex64)
        truth[i, 0] = channel[:, :14]
        h_dmrs[i, 0] = channel[:, [3, 10]].T + _complex_noise(rng, (2, width), variance)
        noise_dmrs[i, 0, :, 0] = variance * np.exp(rng.normal(0, .2, 2))
        for j in range(history):
            span = int(rng.choice([48, 144, 288, 576]))
            start = int(rng.integers(0, (600 - span) // 12 + 1)) * 12
            indices = np.arange(start + int(rng.integers(2)), start + span, 2)
            values = np.zeros(len(indices), dtype=np.complex64)
            overlap = (indices >= allocation_start) & (indices < allocation_start + width)
            values[overlap] = channel[indices[overlap] - allocation_start, 14 + j]
            srs_variance = variance * float(rng.uniform(.7, 1.3))
            values += _complex_noise(rng, values.shape, srs_variance)
            scattered, observed = scatter_srs(indices, values, allocation_start, width)
            if rng.random() < .15:  # Independent dropped opportunities, not scheduled transmission claims.
                observed[:] = 0
            h_srs[i, 0, j], mask[i, 0, j] = scattered, observed
            noise_srs[i, 0, j, 0] = srs_variance * np.exp(rng.normal(0, .2))
        age[i, 0, :, 0], doppler[i, 0] = ages, fd
        nominal_noise.append(float(noise_dmrs[i].mean()))
        groups.append(f"{profile}/fd{fd:g}")
    inputs = pack_observations(h_dmrs, noise_dmrs, h_srs, mask, age, noise_srs, doppler)
    return ExperimentData(inputs, normalize_target(truth, inputs.scale),
                          legacy_view(inputs, np.asarray(nominal_noise)), groups,
                          list(range(seed_start, seed_start + count)),
                          {"kind": "analytic_multipath_surrogate", "seed_start": seed_start,
                           "count": count, "K": width, "doppler": "oracle supplied", "noise": "20% lognormal error",
                           "not_validated_as": "3GPP waveform/BLER or deployment accuracy"})


def load_legacy_holdout(path: Path, count: int) -> ExperimentData:
    """Read a test-only v2 shard; retain original baseline input and disable v3 SRS.

    Reads stored scaled noise metadata, never reconstructs variance from target
    or SNR. Imported Doppler/noise remain simulator metadata, not live estimates.
    """
    from data.channel_data import SISOChannelDataset

    dataset = SISOChannelDataset(path)
    if dataset.split != "test":
        dataset.close()
        raise ValueError("Historical evaluation requires a declared test shard.")
    try:
        n = min(count, len(dataset))
        if n < 1:
            raise ValueError("Holdout sample count must be positive.")
        pairs = [dataset[i] for i in range(n)]
        legacy = torch.stack([v[0] for v in pairs])
        target = torch.stack([v[1] for v in pairs])[:, None]
    finally:
        dataset.close()
    with h5py.File(path, "r") as f:
        noise = np.asarray(f["metadata/noise_variance_scaled"]).reshape(-1)[:n]
        seeds = np.asarray(f["metadata/seed_id"]).reshape(-1)[:n].astype(int).tolist()
    ls = legacy[:, :2].numpy()
    h = (ls[:, 0] + 1j * ls[:, 1]).transpose(0, 2, 1)[:, None]
    k = h.shape[-1]
    inputs = pack_observations(h, noise[:, None, None, None],
                              np.zeros((n, 1, HISTORY_LENGTH, k), np.complex64),
                              np.zeros((n, 1, HISTORY_LENGTH, k), np.float32), 0, 0,
                              legacy[:, 5, 0, 0, None].numpy() * 300)
    # V2 was already normalized. Repacking is reversible with this extra scale.
    target = target / inputs.scale[:, :, None]
    return ExperimentData(inputs, target, legacy, ["legacy_v2/no_raw_SRS"] * n, seeds,
                          {"kind": "historical_test_only", "path": str(path), "count": n,
                           "v3_srs": "disabled; original raw mask/history unavailable",
                           "legacy_srs": "original interpolated input retained",
                           "training_lineage": "pretrained model seed provenance unverified",
                           "paired_scale": "v3 output restored to original v2 units before scoring"})


def load_raw_archive(path: Path, split: str) -> ExperimentData:
    """Load a native v3 NPZ archive without pickle or invented SRS observations.

    Required arrays: h_dmrs [N,1,2,K], noise_dmrs (broadcastable), h_srs
    [N,1,J,K], srs_mask, srs_age_ms, noise_srs, doppler_hz [N,1], target
    complex [N,1,K,14], trajectory_id [N], legacy_reference_noise [N].
    Scalars split and contract_fingerprint must match the requested contract.
    All arrays are physical pre-RMS units; metadata comes from the receiver,
    never channel truth. Each file is one bandwidth; Rx=1 for legacy comparison.
    """
    if split not in ("train", "val", "test"):
        raise ValueError("Expected train/val/test split.")
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["split"].item()) != split or str(archive["contract_fingerprint"].item()) != CONTRACT_FINGERPRINT:
            raise ValueError("Raw archive split or contract fingerprint mismatch.")
        inputs = pack_observations(*(archive[name] for name in (
            "h_dmrs", "noise_dmrs", "h_srs", "srs_mask", "srs_age_ms", "noise_srs", "doppler_hz")))
        n = len(inputs.dmrs)
        ids = archive["trajectory_id"]
        reference_noise = archive["legacy_reference_noise"]
        if (ids.shape != (n,) or not np.issubdtype(ids.dtype, np.integer)
                or reference_noise.shape != (n,) or not np.isfinite(reference_noise).all()
                or (reference_noise <= 0).any() or inputs.dmrs.shape[1] != 1):
            raise ValueError("Invalid trajectory IDs/reference noise, or Rx != 1.")
        target = normalize_target(archive["target"], inputs.scale)
        if target.shape[-2] != inputs.dmrs.shape[-1]:
            raise ValueError("Target and observation frequency dimensions differ.")
        legacy = legacy_view(inputs, reference_noise)
        return ExperimentData(inputs, target, legacy, ["raw_v3"] * n, ids.astype(int).tolist(),
                              {"kind": "raw_v3", "split": split, "path": str(path), "count": n,
                               "lineage": "receiver-provided; seed namespace must be globally consistent"})
