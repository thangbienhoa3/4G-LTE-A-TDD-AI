"""Strict v2 waveform-HDF5 to v3 observation adapter with causal trajectory joins.

Only the audited 100-RB, fixed-comb generator configuration is supported.
Values at original comb REs survive linear interpolation exactly (float32
rounding aside). Other REs are excluded. Past rows can supply measured events
only within a declared seed trajectory; no targets/future rows enter features.
Stored simulation noise/Doppler are oracle metadata, not estimators.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch

from data.channel_data import SISOChannelDataset
from data.srs_history_data import ExperimentData
from estimation.channel_contract import FEATURE_NAMES, parse_feature_names
from estimation.srs_history import HISTORY_LENGTH, HistoryInputs, pack_observations


AUDITED_SOURCE = "440748b7f6c5bf02e1e389d7947307a6c6b73ed1d1f9de2aad35ce2a8a854226"
FIXED_SRS = dict(BWConfig=0, BW=0, HoppingBW=0, FreqPosition=0, TxComb=0,
                 CyclicShift=0, SeqGroup=0, SeqIdx=0, NTxAnts=1, OffsetIdx=0,
                 SubframeConfig=1, ConfigIdx=12)
# TS 36.211 5.5.3.2, table 5.5.3.2-4: m_SRS,0=96, N_0=1.
# k0=(floor(100/2)-96/2)*12+TxComb=24; M_sc=96*12/2=576.
ABSOLUTE_COMB = np.arange(24, 1176, 2)
# Installed lteSCFDMADemodulate: fftStart=fix(cpLength*0.55).
# Last normal-CP symbol: Nfft=2048, CP=144 at Fs=30.72 MHz.
# Inference is at current subframe END; measurement timestamp is FFT centre.
END_TO_SRS_FFT_CENTRE_MS = (2048 + 144 - int(144 * .55) - 2048 / 2) / 30720


def _text(value) -> str:
    value = np.asarray(value).item()
    return value.decode() if isinstance(value, bytes) else str(value)


def inspect_shard(path: Path, split: str) -> dict:
    """Validate schema, generator, allocation and schedule without reading truth.

    Return row metadata and local measured-RE indices. Reject unsupported
    configurations rather than silently guessing a comb or noise convention.
    """
    dataset = SISOChannelDataset(path)
    try:
        if dataset.split != split:
            raise ValueError(f"{path}: expected declared split {split}.")
        width = dataset.num_subcarriers
    finally:
        dataset.close()
    with h5py.File(path, "r") as f:
        if parse_feature_names(f.attrs["feature_names"]) != FEATURE_NAMES:
            raise ValueError("Audited adapter requires canonical v2 feature order.")
        expected = {
            "generator_source_sha256": AUDITED_SOURCE,
            "scaling": "shared RMS of noisy current LS; target never used",
            "srs_interpolation": "linear inside comb; nearest at band edges",
            "srs_age_definition": "subframe-start separation in ms",
            "snr_reference": "unit expected channel power per pilot RE",
        }
        for name, value in expected.items():
            if name not in f.attrs or _text(f.attrs[name]) != value:
                raise ValueError(f"{path}: unaudited {name}.")
        ue = json.loads(_text(f.attrs["ue_config"]))
        srs = json.loads(_text(f.attrs["srs_config"]))
        required_ue = dict(NULRB=100, NTxAnts=1, CyclicPrefixUL="Normal",
                           DuplexMode="TDD", TDDConfig=0, SSC=0, Windowing=0,
                           NSubframe=2)
        if srs != FIXED_SRS or any(ue.get(k) != v for k, v in required_ue.items()):
            raise ValueError(f"{path}: unsupported UE/SRS configuration.")
        payload = _text(f.attrs.get("waveform_kind", "")) == "pusch_payload"
        if not payload:
            raise ValueError("This audited adapter requires PUSCH payload shards.")
        start = int(np.asarray(f.attrs["allocation_start_prb"]).item()) * 12
        local = ABSOLUTE_COMB - start
        local = local[(local >= 0) & (local < width)]
        if not len(local):
            raise ValueError("No measured SRS RE overlaps this allocation.")
        names = ("seed_id", "sample_in_seed", "noise_variance_scaled", "rms_scale",
                 "snr_db", "doppler_hz", "srs_age_ms", "current_subframe",
                 "srs_subframe", "profile_id")
        metadata = {name: np.asarray(f[f"metadata/{name}"]).ravel() for name in names}
        count = len(f["X_input"])
        if any(len(v) != count or not np.isfinite(v).all() for v in metadata.values()):
            raise ValueError("Invalid metadata lengths/finiteness.")
        m = metadata
        if ((m["rms_scale"] <= 0).any() or (m["noise_variance_scaled"] <= 0).any()
                or (m["doppler_hz"] < 0).any() or (m["srs_age_ms"] != 1).any()):
            raise ValueError("Invalid physical metadata.")
        np.testing.assert_allclose(m["noise_variance_scaled"],
                                   10. ** (-m["snr_db"].astype(float) / 10) / m["rms_scale"] ** 2,
                                   rtol=3e-6, atol=1e-8)
        if (not np.array_equal(m["current_subframe"] - m["srs_subframe"], m["srs_age_ms"])
                or (m["srs_subframe"] % 10 != 2).any()
                or not np.isin(m["current_subframe"] % 10, [2, 3, 4, 7, 8, 9]).all()):
            raise ValueError("Inconsistent SRS/DMRS timestamps.")
        return dict(metadata=m, width=width, local_comb=local, count=count,
                    allocation_start=start, source=AUDITED_SOURCE)


def split_seed_ids(paths: list[Path], split: str) -> list[int]:
    """Read audited split seeds before optimization, without loading test targets."""
    return [int(v) for path in paths for v in inspect_shard(path, split)["metadata"]["seed_id"]]


def adapt_batch(x: np.ndarray, metadata: dict, local_comb: np.ndarray) -> HistoryInputs:
    """Convert v2 [B,7,K,2] into v3 FP32 inputs, without accepting a target.

    Channels and noise are already in shared v2 RMS units. pack_observations
    adds a reversible input-only scale, usually within 1e-7 of one. Both
    DMRS symbols use the stored scalar noise. SRS is one measured event.
    """
    if x.ndim != 4 or x.shape[1] != 7 or x.shape[-1] != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite v2 [B,7,K,2].")
    n, _, k, _ = x.shape
    np.testing.assert_allclose(x[:, 2:4, :, 0], x[:, 2:4, :, 1], atol=0, rtol=0)
    np.testing.assert_allclose(x[:, 4], ((metadata["snr_db"] + 5) / 35)[:, None, None] * np.ones((1, k, 2)), atol=1e-6)
    np.testing.assert_allclose(x[:, 5], (metadata["doppler_hz"] / 300)[:, None, None] * np.ones((1, k, 2)), atol=1e-6)
    np.testing.assert_allclose(x[:, 6], ((metadata["srs_age_ms"] - 1) / 9)[:, None, None] * np.ones((1, k, 2)), atol=1e-6)
    # Interior interpolated points must match the audited linear-comb rule.
    mid = local_comb[:-1] + 1
    if len(mid):
        np.testing.assert_allclose(x[:, 2:4, mid, 0],
                                   (x[:, 2:4, local_comb[:-1], 0] + x[:, 2:4, local_comb[1:], 0]) / 2,
                                   atol=1e-6, rtol=3e-6)
    h = (x[:, 0] + 1j * x[:, 1]).transpose(0, 2, 1)[:, None]
    np.testing.assert_allclose((np.abs(h) ** 2).mean((1, 2, 3)), 1, atol=1e-4)
    shape = (n, 1, HISTORY_LENGTH, k)
    raw, mask = np.zeros(shape, np.complex64), np.zeros(shape, np.float32)
    raw[:, 0, 0, local_comb] = x[:, 2, local_comb, 0] + 1j * x[:, 3, local_comb, 0]
    mask[:, 0, 0, local_comb] = 1
    noise = metadata["noise_variance_scaled"][:, None, None, None]
    age = metadata["srs_age_ms"][:, None, None, None] + END_TO_SRS_FFT_CENTRE_MS
    return pack_observations(h, noise, raw, mask, age, noise,
                             metadata["doppler_hz"][:, None])


def _join_past_events(inputs: HistoryInputs, metadata: dict) -> dict:
    """Join up to four real SRS observations per trajectory in current RMS units.

    Generator channel Seed/profile/Doppler are constant within a trajectory;
    InitTime sets its absolute time. Every row has an independent noise stream.
    Joins ignore storage order and never cross splits. The current row is the
    newest observation; future rows cannot alter a row's input. This function
    uses metadata and observations only, and mutates just the packed SRS tensor.
    """
    m = metadata
    counts = []
    rms = m["rms_scale"] * inputs.scale[:, 0, 0, 0].numpy()
    for seed in np.unique(m["seed_id"]):
        members = np.flatnonzero(m["seed_id"] == seed)
        for name in ("profile_id", "doppler_hz"):
            if len(np.unique(m[name][members])) != 1:
                raise ValueError(f"Trajectory {seed} changes {name}.")
        order = members[np.argsort(m["srs_subframe"][members])]
        times = m["srs_subframe"][order].astype(float)
        if len(times) > 1 and (np.diff(times) <= 0).any():
            raise ValueError("Duplicate/non-increasing SRS timestamps within trajectory.")
        for position, row in enumerate(order):
            previous = order[max(0, position - HISTORY_LENGTH + 1):position][::-1]
            for slot, source in enumerate(previous, 1):
                event = inputs.srs[source, 0, 0].clone()
                ratio = float(rms[source] / rms[row])
                event[:2] *= ratio
                event[4:] *= ratio ** 2
                # At fixed symbol timing, age difference is the subframe offset.
                event[3] += float(m["current_subframe"][row]) - float(m["current_subframe"][source])
                event[3] *= event[2]
                if (event[3] < 0).any():
                    raise ValueError("Future SRS cannot enter history.")
                inputs.srs[row, 0, slot] = event
            counts.append(1 + len(previous))
    return {"events_per_row_histogram": {str(n): counts.count(n) for n in sorted(set(counts))},
            "max_age_ms": float(inputs.srs[:, :, :, 3].max())}


def load_waveform_split(paths: list[Path], split: str, *, limit: int | None = None) -> ExperimentData:
    """Read each compressed chunk once, then cache a bounded split in CPU RAM.

    limit is for smoke tests only; the full run uses every row. Preserve the
    original v2 baseline input and adjust only its output amplitude for scoring.
    Duplicate (seed, sample_in_seed) across shards are rejected, while a seed
    spanning consecutive shards is permitted. One K per invocation is required.
    """
    packed, targets, legacy, groups, ids, seen, sources, row_metadata = [], [], [], [], [], set(), [], []
    width, allocation_start = None, None
    for path in paths:
        info = inspect_shard(path, split)
        if width is not None and width != info["width"]:
            raise ValueError("Use one allocation width per in-memory experiment.")
        if allocation_start is not None and allocation_start != info["allocation_start"]:
            raise ValueError("Trajectory joins require the same absolute allocation.")
        width, allocation_start = info["width"], info["allocation_start"]
        sources.append(str(path))
        with h5py.File(path, "r") as f:
            for start in range(0, info["count"], 128):
                stop = min(start + 128, info["count"])
                if limit is not None:
                    stop = min(stop, start + limit - len(ids))
                if stop <= start:
                    break
                m = {key: value[start:stop] for key, value in info["metadata"].items()}
                keys = list(zip(m["seed_id"].tolist(), m["sample_in_seed"].tolist()))
                if len(set(keys)) != len(keys) or seen.intersection(keys):
                    raise ValueError("Duplicate trajectory/sample across shards.")
                seen.update(keys)
                x = f["X_input"][start:stop]
                inputs = adapt_batch(x, m, info["local_comb"])
                y = torch.from_numpy(f["Y_target"][start:stop])[:, None]
                if not torch.isfinite(y).all():
                    raise ValueError("Non-finite target.")
                packed.append(inputs)
                row_metadata.append(m)
                targets.append(y / inputs.scale[:, :, None])
                legacy.append(torch.from_numpy(x))
                ids.extend(map(int, m["seed_id"]))
                groups.extend(f"profile{int(p)}/fd{float(d):g}/snr{float(s):g}"
                              for p, d, s in zip(m["profile_id"], m["doppler_hz"], m["snr_db"]))
    if not ids:
        raise ValueError("No waveform samples selected.")
    inputs = HistoryInputs(*(torch.cat([getattr(v, name) for v in packed])
                              for name in ("dmrs", "srs", "doppler", "scale")))
    joined = _join_past_events(inputs, {name: np.concatenate([m[name] for m in row_metadata])
                                      for name in row_metadata[0]})
    return ExperimentData(inputs, torch.cat(targets), torch.cat(legacy), groups, ids,
                          {"kind": "audited_waveform_v2", "split": split, "paths": sources,
                           "count": len(ids), "K": width, "source": AUDITED_SOURCE,
                           "srs": "up to four measured past combs joined by seed/absolute time; missing slots masked",
                           "history": joined,
                           "noise_doppler": "oracle simulation metadata; channel power estimated from observations",
                           "age": "current subframe end minus SRS demodulation FFT centre",
                           "age_offset_ms": END_TO_SRS_FFT_CENTRE_MS})
