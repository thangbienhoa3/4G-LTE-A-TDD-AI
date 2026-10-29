"""Dataset adapters for versioned LTE channel-estimation features."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import ConcatDataset, Dataset

from estimation.channel_contract import (
    COMPLEX_COMPONENTS,
    DOPPLER_BOUNDS_HZ,
    INPUT_SOURCE,
    LEGACY_CONTRACT,
    LEGACY_FEATURE_NAMES,
    METADATA_SOURCE,
    NORMALIZED_CONTRACT,
    NUM_PILOTS,
    NUM_SUBCARRIERS,
    NUM_SYMBOLS,
    PILOT_SYMBOL_INDICES,
    SNR_BOUNDS_DB,
    split_seed_range,
    SRS_AGE_BOUNDS_MS,
    VALID_SPLITS,
    FeatureSpec,
    feature_spec_for_contract,
    parse_feature_names,
)


def _scalar_attribute(payload: h5py.File, name: str, path: Path) -> Any:
    """Read a required scalar HDF5 attribute and decode byte strings."""

    if name not in payload.attrs:
        raise ValueError(f"{path}: missing attribute {name!r}.")
    value = np.asarray(payload.attrs[name]).item()
    return value.decode("utf-8") if isinstance(value, bytes) else value


class SISOChannelDataset(Dataset[tuple[Tensor, Tensor]]):
    """Stream one HDF5, MATLAB, or PyTorch dataset through a feature adapter.

    Packed features are selected by name rather than position. Unknown fields
    are ignored, so an additive dataset schema change does not break an older
    model. A model can also source scalar features from ``/metadata`` by using
    a custom :class:`FeatureSpec`.

    Args:
        path: Dataset shard path.
        feature_spec: Model input contract. When omitted, the built-in spec for
            the detected historical dataset contract is used.

    Raises:
        ValueError: If the dataset violates its declared tensor or feature
            contract.
    """

    def __init__(self, path: Path, feature_spec: FeatureSpec | None = None) -> None:
        self.path = Path(path)
        self.num_subcarriers = NUM_SUBCARRIERS
        self._mat_file: h5py.File | None = None
        self._x_dataset: h5py.Dataset | None = None
        self._y_dataset: h5py.Dataset | None = None
        self._file_pid: int | None = None
        self.seeds: set[int] = set()
        self.split: str | None = None
        self.is_mat = self.path.suffix.lower() == ".mat"
        self.is_h5 = self.path.suffix.lower() in (".h5", ".hdf5")

        if self.is_mat or self.is_h5:
            self._initialize_hdf5(feature_spec)
        elif self.path.suffix.lower() == ".pt":
            self._initialize_pytorch(feature_spec)
        else:
            raise ValueError(f"Unsupported dataset format: {self.path.suffix}")

    def _initialize_hdf5(self, requested_spec: FeatureSpec | None) -> None:
        """Inspect an HDF5-backed shard without retaining an open handle."""

        with h5py.File(self.path, "r") as payload:
            if "X_input" not in payload or "Y_target" not in payload:
                raise ValueError(f"{self.path}: missing X_input or Y_target.")
            input_shape = tuple(payload["X_input"].shape)
            target_shape = tuple(payload["Y_target"].shape)
            input_dtype = payload["X_input"].dtype
            target_dtype = payload["Y_target"].dtype

            if self.is_h5:
                self.input_contract = self._validate_normalized_attributes(payload)
                self.file_feature_names = parse_feature_names(
                    payload.attrs["feature_names"]
                )
                self.pusch_payload = payload.attrs.get("waveform_kind", b"") in ("pusch_payload", b"pusch_payload")
                if self.pusch_payload:
                    cell_rb = int(_scalar_attribute(payload, "cell_resource_blocks", self.path))
                    start = int(_scalar_attribute(payload, "allocation_start_prb", self.path))
                    rb = int(_scalar_attribute(payload, "num_resource_blocks", self.path))
                    if cell_rb != 100 or start < 0 or start + rb > cell_rb:
                        raise ValueError(f"{self.path}: invalid PUSCH allocation.")
                self._validate_normalized_shapes(input_shape, target_shape)
                for name, expected in (
                    ("num_subcarriers", self.num_subcarriers),
                    ("num_resource_blocks", self.num_subcarriers // 12),
                    ("bandwidth_mhz", 20 if self.pusch_payload else {300: 5, 600: 10, 1200: 20}[self.num_subcarriers]),
                ):
                    if name in payload.attrs and int(payload.attrs[name]) != expected:
                        raise ValueError(f"{self.path}: inconsistent {name}.")
            else:
                self.input_contract = LEGACY_CONTRACT
                self.file_feature_names = LEGACY_FEATURE_NAMES
                self._validate_legacy_shapes(input_shape, target_shape)
                if "seed_id" in payload:
                    self.seeds = set(map(int, payload["seed_id"][:].ravel()))

            if input_dtype != np.float32 or target_dtype != np.float32:
                raise ValueError("X_input and Y_target must be float32 arrays.")

            self.feature_spec = requested_spec or feature_spec_for_contract(
                self.input_contract
            )
            self._validate_requested_contract()
            self._feature_sources = self._resolve_feature_sources(payload)
            input_chunks = payload["X_input"].chunks
            target_chunks = payload["Y_target"].chunks
            self.storage_sample_chunk = (
                int(input_chunks[0])
                if input_chunks
                and target_chunks
                and input_chunks[0] == target_chunks[0]
                else 1
            )

        self.length = input_shape[0] if self.is_h5 else input_shape[-1]

    def _validate_normalized_attributes(self, payload: h5py.File) -> str:
        """Validate schema-v2 attributes and return its semantic contract."""

        if int(_scalar_attribute(payload, "schema_version", self.path)) != 2 or int(
            _scalar_attribute(payload, "complete", self.path)
        ) != 1:
            raise ValueError(f"{self.path}: expected complete schema-v2 HDF5.")
        if "feature_names" not in payload.attrs:
            raise ValueError(f"{self.path}: missing feature_names attribute.")

        expected_attributes = {
            "snr_bounds_db": SNR_BOUNDS_DB,
            "doppler_bounds_hz": DOPPLER_BOUNDS_HZ,
            "srs_age_bounds_ms": SRS_AGE_BOUNDS_MS,
            "dmrs_symbols_zero_based": PILOT_SYMBOL_INDICES,
        }
        for name, expected in expected_attributes.items():
            if name not in payload.attrs or not np.array_equal(
                np.asarray(payload.attrs[name]).ravel(), expected
            ):
                raise ValueError(f"{self.path}: unsupported {name}.")

        self.split = str(_scalar_attribute(payload, "split", self.path))
        if self.split not in VALID_SPLITS:
            raise ValueError(f"{self.path}: invalid split {self.split!r}.")
        if "metadata/seed_id" not in payload:
            raise ValueError(f"{self.path}: missing metadata/seed_id.")
        seed_ids = payload["metadata/seed_id"][:].ravel()
        if len(seed_ids) != payload["X_input"].shape[0]:
            raise ValueError(f"{self.path}: seed count does not match samples.")
        lower, upper = split_seed_range(self.split, payload.attrs)
        if not ((seed_ids >= lower) & (seed_ids <= upper)).all():
            raise ValueError(f"{self.path}: seeds outside the declared split.")
        self.seeds = set(map(int, seed_ids))
        return NORMALIZED_CONTRACT

    def _validate_normalized_shapes(
        self, input_shape: tuple[int, ...], target_shape: tuple[int, ...]
    ) -> None:
        """Validate canonical h5py tensor axes while allowing extra features."""

        width = input_shape[2] if len(input_shape) == 4 else 0
        if (
            len(input_shape) != 4
            or input_shape[0] < 1
            or width not in ((72, 180, 300, 600, 900, 1200) if self.pusch_payload else (300, 600, 1200))
            or input_shape[3] != NUM_PILOTS
            or input_shape[1] != len(self.file_feature_names)
        ):
            raise ValueError(
                f"{self.path}: expected X_input [N,F,K=12*valid_RB,"
                f"{NUM_PILOTS}] matching feature_names, got {input_shape}."
            )
        expected_target = (
            input_shape[0],
            COMPLEX_COMPONENTS,
            width,
            NUM_SYMBOLS,
        )
        if target_shape != expected_target:
            raise ValueError(
                f"{self.path}: expected Y_target {expected_target}, got {target_shape}."
            )
        self.num_subcarriers = width

    def _validate_legacy_shapes(
        self, input_shape: tuple[int, ...], target_shape: tuple[int, ...]
    ) -> None:
        """Validate the historical MATLAB axis order."""

        expected_input = (NUM_PILOTS, NUM_SUBCARRIERS, len(LEGACY_FEATURE_NAMES))
        expected_target = (NUM_SYMBOLS, NUM_SUBCARRIERS, COMPLEX_COMPONENTS)
        if len(input_shape) != 4 or input_shape[:3] != expected_input:
            raise ValueError(
                f"X_input must have MATLAB/HDF5 shape {expected_input + ('N',)}."
            )
        if len(target_shape) != 4 or target_shape[:3] != expected_target:
            raise ValueError(
                f"Y_target must have MATLAB/HDF5 shape {expected_target + ('N',)}."
            )
        if input_shape[-1] < 1 or target_shape[-1] != input_shape[-1]:
            raise ValueError("Input and target counts must match and be nonzero.")

    def _initialize_pytorch(self, requested_spec: FeatureSpec | None) -> None:
        """Initialize the legacy in-memory PyTorch tensor format."""

        payload = torch.load(
            self.path, map_location="cpu", weights_only=True, mmap=True
        )
        self.inputs = payload["X_input"]
        self.targets = payload["Y_target"]
        self.input_contract = LEGACY_CONTRACT
        self.file_feature_names = LEGACY_FEATURE_NAMES
        self.feature_spec = requested_spec or feature_spec_for_contract(
            self.input_contract
        )
        self._validate_requested_contract()
        self._feature_sources = self._resolve_feature_sources(None)
        if "seed_id" in payload:
            seed_ids = torch.as_tensor(payload["seed_id"]).reshape(-1)
            self.seeds = set(map(int, seed_ids.tolist()))

        expected_shapes = {
            "X_input": (
                len(self.file_feature_names),
                NUM_SUBCARRIERS,
                NUM_PILOTS,
            ),
            "Y_target": (COMPLEX_COMPONENTS, NUM_SUBCARRIERS, NUM_SYMBOLS),
        }
        for name, value in (("X_input", self.inputs), ("Y_target", self.targets)):
            if not isinstance(value, Tensor) or value.dtype != torch.float32:
                raise ValueError(f"{name} must be a float32 tensor.")
            if value.ndim != 4 or tuple(value.shape[1:]) != expected_shapes[name]:
                raise ValueError(
                    f"{name} must have shape [N, {expected_shapes[name]}]."
                )
        if len(self.inputs) < 1 or len(self.inputs) != len(self.targets):
            raise ValueError("Input and target counts must match and be nonzero.")
        self.length = len(self.inputs)
        self.storage_sample_chunk = 1

    def _validate_requested_contract(self) -> None:
        """Reject implicit conversion between incompatible semantic schemas."""

        if self.feature_spec.contract != self.input_contract:
            raise ValueError(
                f"{self.path}: dataset contract {self.input_contract!r} does not "
                f"match requested model contract {self.feature_spec.contract!r}."
            )

    def _resolve_feature_sources(
        self, payload: h5py.File | None
    ) -> tuple[tuple[str, int | str | float], ...]:
        """Resolve named model features to packed, metadata, or default sources."""

        packed_indices = {
            name: index for index, name in enumerate(self.file_feature_names)
        }
        resolved: list[tuple[str, int | str | float]] = []
        for feature in self.feature_spec.features:
            if feature.source == INPUT_SOURCE and feature.storage_name in packed_indices:
                resolved.append((INPUT_SOURCE, packed_indices[feature.storage_name]))
                continue
            metadata_path = f"metadata/{feature.storage_name}"
            if (
                feature.source == METADATA_SOURCE
                and payload is not None
                and metadata_path in payload
            ):
                if len(payload[metadata_path]) != payload["X_input"].shape[0]:
                    raise ValueError(
                        f"{self.path}: metadata field {feature.storage_name!r} "
                        "does not match the sample count."
                    )
                resolved.append((METADATA_SOURCE, metadata_path))
                continue
            if feature.required:
                raise ValueError(
                    f"{self.path}: missing required feature {feature.name!r} "
                    f"from {feature.source!r} source {feature.storage_name!r}."
                )
            resolved.append(("default", float(feature.default)))
        return tuple(resolved)

    def __len__(self) -> int:
        return self.length

    def close(self) -> None:
        """Close the worker-local HDF5 handle, if one is open."""

        self._x_dataset = self._y_dataset = None
        if self._mat_file is not None:
            self._mat_file.close()
            self._mat_file = None
            self._file_pid = None
        # ``torch.load(..., mmap=True)`` holds a Windows file mapping until the
        # final tensor reference is released. Explicit close keeps temporary
        # dataset lifetimes deterministic in tests and short-lived tools.
        if not self.is_h5 and not self.is_mat and hasattr(self, "inputs"):
            self.inputs = None
            self.targets = None

    def __getstate__(self) -> dict[str, Any]:
        """Drop unpicklable HDF5 state before spawning a data-loader worker."""

        state = self.__dict__.copy()
        state["_mat_file"] = state["_file_pid"] = None
        state["_x_dataset"] = state["_y_dataset"] = None
        return state

    def _hdf_file(self) -> h5py.File:
        """Return a process-local HDF5 handle with a bounded read cache."""

        if self._file_pid != os.getpid():
            self.close()
        if self._mat_file is None:
            self._mat_file = h5py.File(
                self.path, "r", rdcc_nbytes=32 * 1_024**2
            )
            self._x_dataset = self._mat_file["X_input"]
            self._y_dataset = self._mat_file["Y_target"]
            self._file_pid = os.getpid()
        return self._mat_file

    def _read_raw_subband(
        self, index: int, start: int, stop: int
    ) -> tuple[Tensor, Tensor]:
        """Read one frequency slice and normalize only its storage axis order."""

        if self.is_h5:
            self._hdf_file()
            inputs = torch.from_numpy(self._x_dataset[index, :, start:stop, :])
            target = torch.from_numpy(self._y_dataset[index, :, start:stop, :])
        elif self.is_mat:
            self._hdf_file()
            inputs = torch.from_numpy(
                self._x_dataset[:, start:stop, :, index].transpose(2, 1, 0).copy()
            )
            target = torch.from_numpy(
                self._y_dataset[:, start:stop, :, index].transpose(2, 1, 0).copy()
            )
        else:
            inputs = self.inputs[index, :, start:stop, :]
            target = self.targets[index, :, start:stop, :]
        return inputs, target

    def _assemble_features(self, raw_inputs: Tensor, index: int) -> Tensor:
        """Select named inputs and broadcast scalar metadata when requested."""

        shape = (1, raw_inputs.shape[-2], raw_inputs.shape[-1])
        feature_tensors: list[Tensor] = []
        for source, location in self._feature_sources:
            if source == INPUT_SOURCE:
                feature_tensors.append(raw_inputs[int(location) : int(location) + 1])
            elif source == METADATA_SOURCE:
                value = np.asarray(self._hdf_file()[str(location)][index]).item()
                feature_tensors.append(raw_inputs.new_full(shape, float(value)))
            else:
                feature_tensors.append(raw_inputs.new_full(shape, float(location)))
        return torch.cat(feature_tensors, dim=0)

    def _validate_sample(self, inputs: Tensor, target: Tensor, index: int) -> None:
        """Validate values whose failure would otherwise corrupt training."""

        if not torch.isfinite(inputs).all() or not torch.isfinite(target).all():
            raise ValueError(f"Sample {index} contains NaN or infinity.")
        for feature_index, feature in enumerate(self.feature_spec.features):
            values = inputs[feature_index]
            if feature.valid_min is not None and (values < feature.valid_min).any():
                raise ValueError(
                    f"Feature {feature.name!r} is below {feature.valid_min}."
                )
            if feature.valid_max is not None and (values > feature.valid_max).any():
                raise ValueError(
                    f"Feature {feature.name!r} is above {feature.valid_max}."
                )

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.get_subband(index, 0, self.num_subcarriers)

    def get_subband(
        self, index: int, start: int, width: int
    ) -> tuple[Tensor, Tensor]:
        """Read only one contiguous frequency crop from the backing store."""

        if not 0 <= index < self.length:
            raise IndexError(index)
        if start < 0 or width < 1 or start + width > self.num_subcarriers:
            raise ValueError("Invalid sub-band bounds.")
        raw_inputs, target = self._read_raw_subband(
            index, start, start + width
        )
        inputs = self._assemble_features(raw_inputs, index)
        self._validate_sample(inputs, target, index)
        return inputs, target


def resolve_dataset_paths(patterns: str | Path | Sequence[str | Path]) -> list[Path]:
    """Expand explicit paths or quoted glob patterns without duplicates."""

    if isinstance(patterns, (str, Path)):
        patterns = [patterns]
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(pattern)))
        if not matches:
            raise ValueError(f"No dataset files match: {pattern}")
        for match in matches:
            path = Path(match).resolve()
            if not path.is_file():
                raise ValueError(f"Dataset path is not a file: {path}")
            if path in paths:
                raise ValueError(f"Dataset path was supplied more than once: {path}")
            paths.append(path)
    return paths


def load_splits(
    train_patterns: str | Path | Sequence[str | Path],
    validation_patterns: str | Path | Sequence[str | Path],
    feature_spec: FeatureSpec | None = None,
) -> tuple[ConcatDataset, ConcatDataset, FeatureSpec]:
    """Load independent train and validation shards under one feature spec."""

    path_groups = [
        resolve_dataset_paths(patterns)
        for patterns in (train_patterns, validation_patterns)
    ]
    if set(path_groups[0]) & set(path_groups[1]):
        raise ValueError("Training and validation files overlap.")

    if feature_spec is None:
        first_dataset = SISOChannelDataset(path_groups[0][0])
        feature_spec = first_dataset.feature_spec
        first_dataset.close()

    split_groups = [
        [SISOChannelDataset(path, feature_spec) for path in group]
        for group in path_groups
    ]
    for split_name, datasets in zip(("train", "val"), split_groups):
        if any(
            dataset.split is not None and dataset.split != split_name
            for dataset in datasets
        ):
            raise ValueError(f"--{split_name} contains a shard from another split.")

    train_seeds, validation_seeds = [
        set().union(*(dataset.seeds for dataset in datasets))
        for datasets in split_groups
    ]
    if train_seeds & validation_seeds:
        raise ValueError("Channel seeds overlap between training and validation.")

    return (
        ConcatDataset(split_groups[0]),
        ConcatDataset(split_groups[1]),
        feature_spec,
    )
