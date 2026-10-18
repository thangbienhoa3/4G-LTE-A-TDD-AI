"""Validate MATLAB LTE HDF5 shards in bounded batches.

Run:
    python src/data/sanity_check_siso_h5.py data/siso_h5

NumPy and h5py are required. Matplotlib is optional and used only for the LS
histogram. Validation raises regular exceptions rather than production
``assert`` statements, which Python may remove under optimization.
"""

from __future__ import annotations

# Support direct script execution as well as package imports.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from estimation.channel_contract import (
    COMPLEX_COMPONENTS,
    DOPPLER_BOUNDS_HZ,
    DOPPLER_VALUES_HZ,
    FEATURE_NAMES,
    NUM_PILOTS,
    NUM_SYMBOLS,
    PROFILE_IDS,
    SNR_BOUNDS_DB,
    split_seed_range,
    SRS_AGE_VALUES_MS,
    SRS_AGE_BOUNDS_MS,
    UPLINK_SUBFRAMES,
    VALID_SPLITS,
    parse_feature_names,
)

HISTOGRAM_MIN = -4.0
HISTOGRAM_MAX = 4.0
HISTOGRAM_BINS = 160
EXPECTED_COMPRESSION_LEVEL = 5


def _require(condition: bool, message: str) -> None:
    """Raise a data-quality error when ``condition`` is false."""

    if not condition:
        raise ValueError(message)


def _attribute(file: h5py.File, name: str) -> Any:
    """Read a required scalar HDF5 attribute and decode byte strings."""

    if name not in file.attrs:
        raise ValueError(f"{file.filename}: missing attribute {name!r}.")
    value = np.asarray(file.attrs[name]).item()
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _load_metadata(file: h5py.File, sample_count: int) -> dict[str, np.ndarray]:
    """Load and validate per-sample metadata arrays."""

    _require("metadata" in file, f"{file.filename}: missing metadata group.")
    metadata = {
        name: dataset[:].reshape(-1)
        for name, dataset in file["metadata"].items()
    }
    for name, values in metadata.items():
        _require(
            len(values) == sample_count and np.isfinite(values).all(),
            f"{file.filename}: invalid metadata field {name!r}.",
        )
    return metadata


def _validate_metadata(
    *,
    file: h5py.File,
    split: str,
    metadata: dict[str, np.ndarray],
    split_seeds: dict[str, set[int]],
    seen_samples: set[tuple[int, int]],
    seed_profiles: dict[int, tuple[int, float]],
) -> None:
    """Validate seed isolation and the generated scenario plan."""

    required_fields = {
        "seed_id",
        "sample_in_seed",
        "profile_id",
        "snr_db",
        "doppler_hz",
        "srs_age_ms",
        "current_subframe",
        "srs_subframe",
        "rms_scale",
        "noise_variance_scaled",
    }
    missing = required_fields - metadata.keys()
    _require(not missing, f"{file.filename}: missing metadata fields {sorted(missing)}.")

    seeds = metadata["seed_id"]
    lower, upper = split_seed_range(split, file.attrs)
    _require(
        ((seeds >= lower) & (seeds <= upper)).all(),
        f"{file.filename}: seeds are outside split {split!r}.",
    )
    split_seeds.setdefault(split, set()).update(map(int, seeds))

    rows = zip(
        seeds,
        metadata["sample_in_seed"],
        metadata["profile_id"],
        metadata["doppler_hz"],
    )
    for seed, sample, profile, doppler in rows:
        key = (int(seed), int(sample))
        _require(key not in seen_samples, f"Duplicate trajectory sample: {key}.")
        seen_samples.add(key)
        scenario = (int(profile), float(doppler))
        previous = seed_profiles.setdefault(int(seed), scenario)
        _require(previous == scenario, f"Seed {seed} changes channel scenario.")

    _require(
        np.isin(metadata["profile_id"], PROFILE_IDS).all(),
        f"{file.filename}: invalid profile_id.",
    )
    _require(
        np.isin(metadata["doppler_hz"], file.attrs.get("doppler_values_hz", DOPPLER_VALUES_HZ)).all(),
        f"{file.filename}: invalid Doppler value.",
    )
    _require(
        np.isin(metadata["srs_age_ms"], SRS_AGE_VALUES_MS).all(),
        f"{file.filename}: invalid SRS age.",
    )
    _require(
        np.isin(metadata["current_subframe"] % 10, UPLINK_SUBFRAMES).all(),
        f"{file.filename}: current subframe is not uplink.",
    )
    _require(
        (metadata["srs_subframe"] % 10 == 2).all(),
        f"{file.filename}: SRS subframe is inconsistent.",
    )
    np.testing.assert_equal(
        metadata["current_subframe"] - metadata["srs_subframe"],
        metadata["srs_age_ms"],
    )
    _require(
        (metadata["rms_scale"] > 0).all(),
        f"{file.filename}: RMS scale must be positive.",
    )


def _validate_batches(
    *,
    file: h5py.File,
    metadata: dict[str, np.ndarray],
    feature_indices: dict[str, int],
    batch_size: int,
    histogram: np.ndarray,
    edges: np.ndarray,
) -> tuple[int, int]:
    """Validate tensors and update LS distribution counters."""

    inputs, target = file["X_input"], file["Y_target"]
    sample_count = len(inputs)
    signal_indices = [
        feature_indices[name]
        for name in ("h_ls_real", "h_ls_imag", "h_srs_real", "h_srs_imag")
    ]
    context_indices = [
        feature_indices[name]
        for name in ("snr_norm", "doppler_norm", "srs_age_norm")
    ]
    ls_indices = signal_indices[:2]
    srs_indices = signal_indices[2:]

    outside = 0
    total = 0
    for start in range(0, sample_count, batch_size):
        stop = min(start + batch_size, sample_count)
        batch_inputs = inputs[start:stop]
        batch_target = target[start:stop]
        _require(
            np.isfinite(batch_inputs).all() and np.isfinite(batch_target).all(),
            f"{file.filename}: batch {start}:{stop} contains non-finite values.",
        )

        expected_context = np.stack(
            [
                (
                    metadata["snr_db"][start:stop] - SNR_BOUNDS_DB[0]
                )
                / (SNR_BOUNDS_DB[1] - SNR_BOUNDS_DB[0]),
                (
                    metadata["doppler_hz"][start:stop] - DOPPLER_BOUNDS_HZ[0]
                )
                / (DOPPLER_BOUNDS_HZ[1] - DOPPLER_BOUNDS_HZ[0]),
                (
                    metadata["srs_age_ms"][start:stop] - SRS_AGE_BOUNDS_MS[0]
                )
                / (SRS_AGE_BOUNDS_MS[1] - SRS_AGE_BOUNDS_MS[0]),
            ],
            axis=1,
        )
        context = batch_inputs[:, context_indices]
        _require(
            ((context >= 0) & (context <= 1)).all(),
            f"{file.filename}: normalized context is outside [0,1].",
        )
        np.testing.assert_allclose(
            context,
            np.broadcast_to(expected_context[:, :, None, None], context.shape),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            batch_inputs[:, srs_indices, :, 0],
            batch_inputs[:, srs_indices, :, 1],
        )
        power = (
            batch_inputs[:, ls_indices[0]] ** 2
            + batch_inputs[:, ls_indices[1]] ** 2
        ).mean(axis=(1, 2))
        np.testing.assert_allclose(power, 1, atol=1e-5)

        expected_noise = 10.0 ** (-metadata["snr_db"][start:stop] / 10)
        expected_noise /= metadata["rms_scale"][start:stop] ** 2
        np.testing.assert_allclose(
            metadata["noise_variance_scaled"][start:stop],
            expected_noise,
            rtol=1e-5,
        )

        values = batch_inputs[:, ls_indices].ravel()
        histogram += np.histogram(values, edges)[0]
        outside += np.count_nonzero(np.abs(values) > 2)
        total += values.size
    return outside, total


def check(
    directory: Path,
    batch_size: int = 32,
    histogram_output: Path | None = None,
) -> None:
    """Validate all schema-v2 shards in ``directory`` and report coverage."""

    files = sorted(directory.glob("*_part*.h5"))
    if not files:
        raise ValueError(f"No HDF5 shards in {directory}.")

    split_seeds: dict[str, set[int]] = {}
    seen_samples: set[tuple[int, int]] = set()
    seed_profiles: dict[int, tuple[int, float]] = {}
    histogram = np.zeros(HISTOGRAM_BINS, dtype=np.int64)
    edges = np.linspace(HISTOGRAM_MIN, HISTOGRAM_MAX, HISTOGRAM_BINS + 1)
    outside = 0
    total = 0

    for path in files:
        with h5py.File(path, "r") as file:
            _require(int(_attribute(file, "schema_version")) == 2, f"{path}: schema.")
            _require(int(_attribute(file, "complete")) == 1, f"{path}: incomplete.")
            split = str(_attribute(file, "split"))
            _require(split in VALID_SPLITS, f"{path}: invalid split {split!r}.")
            feature_names = parse_feature_names(_attribute(file, "feature_names"))
            missing_features = set(FEATURE_NAMES) - set(feature_names)
            _require(
                not missing_features,
                f"{path}: missing core features {sorted(missing_features)}.",
            )
            feature_indices = {
                name: index for index, name in enumerate(feature_names)
            }

            inputs, target = file["X_input"], file["Y_target"]
            sample_count = len(inputs)
            width = inputs.shape[2] if inputs.ndim == 4 else 0
            pusch_payload = file.attrs.get("waveform_kind", b"") in ("pusch_payload", b"pusch_payload")
            _require(
                sample_count > 0
                and width in ((72, 180, 300, 600, 900, 1200) if pusch_payload else (300, 600, 1200))
                and inputs.shape
                == (sample_count, len(feature_names), width, NUM_PILOTS),
                f"{path}: invalid X_input shape {inputs.shape}.",
            )
            _require(
                target.shape
                == (
                    sample_count,
                    COMPLEX_COMPONENTS,
                    width,
                    NUM_SYMBOLS,
                ),
                f"{path}: invalid Y_target shape {target.shape}.",
            )
            for name, expected in (("num_subcarriers", width),
                                   ("num_resource_blocks", width // 12),
                                   ("bandwidth_mhz", 20 if pusch_payload else {300: 5, 600: 10, 1200: 20}[width])):
                if name in file.attrs:
                    _require(int(_attribute(file, name)) == expected,
                             f"{path}: inconsistent {name}.")
            for dataset in (inputs, target):
                _require(dataset.dtype == np.float32, f"{path}: expected float32.")
                _require(
                    dataset.compression == "gzip"
                    and dataset.compression_opts == EXPECTED_COMPRESSION_LEVEL,
                    f"{path}: unexpected compression settings.",
                )
                _require(dataset.chunks is not None, f"{path}: dataset is not chunked.")

            metadata = _load_metadata(file, sample_count)
            _validate_metadata(
                file=file,
                split=split,
                metadata=metadata,
                split_seeds=split_seeds,
                seen_samples=seen_samples,
                seed_profiles=seed_profiles,
            )
            shard_outside, shard_total = _validate_batches(
                file=file,
                metadata=metadata,
                feature_indices=feature_indices,
                batch_size=batch_size,
                histogram=histogram,
                edges=edges,
            )
            outside += shard_outside
            total += shard_total
            print(
                f"PASS {path.name}: X={inputs.shape}, Y={target.shape}; "
                f"profiles={np.unique(metadata['profile_id']).tolist()}, "
                f"Doppler={np.unique(metadata['doppler_hz']).tolist()}"
            )

    _require(set(split_seeds) == set(VALID_SPLITS), "Missing dataset split.")
    split_names = list(split_seeds)
    for index, split_name in enumerate(split_names):
        for other_name in split_names[index + 1 :]:
            _require(
                split_seeds[split_name].isdisjoint(split_seeds[other_name]),
                f"Seed leakage between {split_name!r} and {other_name!r}.",
            )
    print(
        f"PASS {len(seen_samples)} samples; disjoint split seeds. "
        f"LS real/imag outside [-2,2]: {outside / total:.3%} (not a failure)."
    )
    _write_histogram(histogram, edges, histogram_output)


def _write_histogram(
    histogram: np.ndarray, edges: np.ndarray, output: Path | None
) -> None:
    """Write the optional LS histogram without making plotting a requirement."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib to export the histogram PNG.")
        return

    output = output or Path("artifacts/results/data_quality/ls_histogram.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.stairs(histogram, edges, fill=True)
    axis.set(
        xlabel="Normalized LS real / imaginary component",
        ylabel="Count",
        title="LS distribution (tails are not clipped)",
    )
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)
    print(f"Saved histogram: {output}")


def parse_args() -> argparse.Namespace:
    """Parse and validate dataset-check options."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--histogram-output",
        type=Path,
        default=Path("artifacts/results/data_quality/ls_histogram.png"),
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    check(arguments.directory, arguments.batch_size, arguments.histogram_output)
