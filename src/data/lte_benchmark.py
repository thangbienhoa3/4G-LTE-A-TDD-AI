"""Validate the audited 100-RB pilot-only MATLAB LTE benchmark shards."""
from pathlib import Path
import json

import h5py
import numpy as np

from data.channel_data import SISOChannelDataset
from data.legacy_history_adapter import FIXED_SRS, _text


BENCHMARK_SOURCE = "c0a85fd43805112d063ec3f502d71f5e15baf53b90af801f95d6b2d96dffc87c"


def inspect_benchmark(path: Path) -> dict:
    """Reject inputs outside the audited 100-RB pilot-only MATLAB contract."""
    dataset = SISOChannelDataset(path)
    try:
        if dataset.split != "test" or dataset.num_subcarriers != 1200:
            raise ValueError("Expected 100-RB test shards.")
    finally:
        dataset.close()
    with h5py.File(path, "r") as f:
        expected = dict(generator_source_sha256=BENCHMARK_SOURCE,
                        waveform_kind="pilot_only",
                        scaling="shared RMS of noisy current LS; target never used",
                        srs_interpolation="linear inside comb; nearest at band edges",
                        snr_reference="unit expected channel power per pilot RE")
        for key, value in expected.items():
            if _text(f.attrs[key]) != value:
                raise ValueError(f"{path}: unsupported {key}")
        ue = json.loads(_text(f.attrs["ue_config"]))
        if json.loads(_text(f.attrs["srs_config"])) != FIXED_SRS or any(
            ue.get(k) != v for k, v in dict(NULRB=100, NTxAnts=1,
                CyclicPrefixUL="Normal", DuplexMode="TDD", TDDConfig=0,
                SSC=0, NSubframe=2, Windowing=0).items()
        ):
            raise ValueError("Unsupported UE/SRS configuration")
        metadata = {k: v[:].ravel() for k, v in f["metadata"].items()}
        if any(len(v) != len(f["X_input"]) or not np.isfinite(v).all()
               for v in metadata.values()):
            raise ValueError("Invalid metadata")
        m = metadata
        if (m["rms_scale"] <= 0).any() or (m["srs_age_ms"] != 1).any():
            raise ValueError("Invalid scale/SRS age")
        np.testing.assert_allclose(m["noise_variance_scaled"],
            10. ** (-m["snr_db"].astype(float) / 10) / m["rms_scale"] ** 2,
            rtol=3e-6, atol=1e-8)
        np.testing.assert_array_equal(m["current_subframe"] - m["srs_subframe"], m["srs_age_ms"])
        return metadata
