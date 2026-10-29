"""Versioned feature and tensor contracts for the LTE channel estimator.

The objects in this module are deliberately independent of PyTorch and HDF5.
They are serializable into checkpoints and can therefore be shared by data
loading, training, evaluation, and export code without duplicating constants.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


NORMALIZED_CONTRACT = "lte_h5_v2"
LEGACY_CONTRACT = "physical_v1"
FEATURE_SPEC_VERSION = 1

NUM_SUBCARRIERS = 1_200
NUM_SYMBOLS = 14
PILOT_SYMBOL_INDICES = (3, 10)
NUM_PILOTS = len(PILOT_SYMBOL_INDICES)
COMPLEX_COMPONENTS = 2
PRB_SUBCARRIERS = 12

DEFAULT_CHUNK_SIZE = 300
DEFAULT_CHUNK_OVERLAP = 48
DEFAULT_MODEL_CHANNELS = 32
DEFAULT_RESIDUAL_BLOCKS = 4
RESIDUAL_DILATIONS = (1, 2, 4, 8)

VALID_SPLITS = ("train", "val", "test")
SPLIT_SEED_RANGES = {
    "train": (1, 700),
    "val": (701, 850),
    "test": (851, 1_000),
}


def split_seed_range(split: str, attributes: Mapping[str, Any]) -> tuple[int, int]:
    """Read an optional generation offset; legacy shards use offset zero."""
    offset = float(attributes.get("seed_offset", 0))
    if not math.isfinite(offset) or not offset.is_integer() or not 0 <= offset <= 2**31 - 1 - 2_001_000:
        raise ValueError("Invalid seed_offset attribute.")
    lower, upper = SPLIT_SEED_RANGES[split]
    return lower + int(offset), upper + int(offset)


PROFILE_IDS = (1, 2, 3)
SNR_BOUNDS_DB = (-5, 30)
DOPPLER_BOUNDS_HZ = (0, 300)
SRS_AGE_BOUNDS_MS = (1, 10)
DOPPLER_VALUES_HZ = (0, 5, 30, 100, 300)
SRS_AGE_VALUES_MS = (1, 2, 5, 10)
UPLINK_SUBFRAMES = (2, 3, 4, 7, 8, 9)

FEATURE_NAMES = (
    "h_ls_real",
    "h_ls_imag",
    "h_srs_real",
    "h_srs_imag",
    "snr_norm",
    "doppler_norm",
    "srs_age_norm",
)
LEGACY_FEATURE_NAMES = (
    "h_ls_real",
    "h_ls_imag",
    "h_srs_real",
    "h_srs_imag",
    "noise_variance",
    "doppler_hz",
    "srs_age_ms",
)

SIGNAL_ROLE = "signal"
CONTEXT_ROLE = "context"
INPUT_SOURCE = "input"
METADATA_SOURCE = "metadata"

IDENTITY_TRANSFORM = "identity"
DIVIDE_BY_LS_RMS = "divide_by_ls_rms"
NOISE_TO_LOG10 = "noise_to_log10"
LOG1P_NORMALIZE = "log1p_normalize"
MIN_MAX_NORMALIZE = "minmax_normalize"

_VALID_ROLES = {SIGNAL_ROLE, CONTEXT_ROLE}
_VALID_SOURCES = {INPUT_SOURCE, METADATA_SOURCE}
_VALID_TRANSFORMS = {
    IDENTITY_TRANSFORM,
    DIVIDE_BY_LS_RMS,
    NOISE_TO_LOG10,
    LOG1P_NORMALIZE,
    MIN_MAX_NORMALIZE,
}


@dataclass(frozen=True)
class FeatureDefinition:
    """Describe one named model input and its deterministic transform.

    Attributes:
        name: Stable semantic name presented to the model.
        role: Either ``signal`` or ``context``. Context features condition FiLM.
        source: ``input`` for a packed ``X_input`` channel or ``metadata`` for
            a scalar HDF5 metadata dataset.
        source_name: Optional source field name when it differs from ``name``.
        transform: Registered transform name applied by the model wrapper.
        transform_parameter: Optional numeric parameter used by the transform.
        transform_offset: Value subtracted before a linear normalization.
        transform_scale: Positive divisor for a linear normalization.
        required: Whether a missing source field is an error.
        default: Scalar used when an optional source field is absent.
        valid_min: Optional inclusive lower bound checked by the dataset.
        valid_max: Optional inclusive upper bound checked by the dataset.
    """

    name: str
    role: str
    source: str = INPUT_SOURCE
    source_name: str | None = None
    transform: str = IDENTITY_TRANSFORM
    transform_parameter: float | None = None
    transform_offset: float | None = None
    transform_scale: float | None = None
    required: bool = True
    default: float | None = None
    valid_min: float | None = None
    valid_max: float | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Feature names must not be empty.")
        if self.role not in _VALID_ROLES:
            raise ValueError(f"Unsupported feature role: {self.role!r}.")
        if self.source not in _VALID_SOURCES:
            raise ValueError(f"Unsupported feature source: {self.source!r}.")
        if self.transform not in _VALID_TRANSFORMS:
            raise ValueError(f"Unsupported feature transform: {self.transform!r}.")
        if not self.required and self.default is None:
            raise ValueError(f"Optional feature {self.name!r} requires a default.")
        if self.transform == LOG1P_NORMALIZE:
            if self.transform_parameter is None or self.transform_parameter <= 0:
                raise ValueError(
                    f"Feature {self.name!r} requires a positive log1p denominator."
                )
        if self.transform == MIN_MAX_NORMALIZE:
            if self.transform_offset is None or self.transform_scale is None:
                raise ValueError(
                    f"Feature {self.name!r} requires min-max offset and scale."
                )
            if self.transform_scale <= 0:
                raise ValueError(
                    f"Feature {self.name!r} requires a positive min-max scale."
                )
        if (
            self.valid_min is not None
            and self.valid_max is not None
            and self.valid_min > self.valid_max
        ):
            raise ValueError(f"Invalid bounds for feature {self.name!r}.")

    @property
    def storage_name(self) -> str:
        """Return the field name used in the source dataset."""

        return self.source_name or self.name

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        result: dict[str, Any] = {
            "name": self.name,
            "role": self.role,
            "source": self.source,
            "transform": self.transform,
            "required": self.required,
        }
        for key in (
            "source_name",
            "transform_parameter",
            "transform_offset",
            "transform_scale",
            "default",
            "valid_min",
            "valid_max",
        ):
            value = getattr(self, key)
            if value is not None:
                result[key] = value
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FeatureDefinition:
        """Build a definition from a JSON-compatible mapping."""

        return cls(**dict(payload))


@dataclass(frozen=True)
class FeatureSpec:
    """Define the ordered input interface required by one model version."""

    contract: str
    schema_version: int
    features: tuple[FeatureDefinition, ...]
    output_scale: str = IDENTITY_TRANSFORM

    def __post_init__(self) -> None:
        if not self.contract:
            raise ValueError("Feature contract must not be empty.")
        if self.schema_version < 1:
            raise ValueError("Feature schema version must be positive.")
        if not self.features:
            raise ValueError("A feature specification requires at least one feature.")
        names = self.feature_names
        if len(names) != len(set(names)):
            raise ValueError("Feature names must be unique.")
        for required_name in ("h_ls_real", "h_ls_imag"):
            if required_name not in names:
                raise ValueError(f"Feature specification is missing {required_name!r}.")
        if self.output_scale not in {IDENTITY_TRANSFORM, "ls_rms"}:
            raise ValueError(f"Unsupported output scale: {self.output_scale!r}.")

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return model inputs in their canonical order."""

        return tuple(feature.name for feature in self.features)

    @property
    def context_indices(self) -> tuple[int, ...]:
        """Return positions of context features in the assembled tensor."""

        return tuple(
            index
            for index, feature in enumerate(self.features)
            if feature.role == CONTEXT_ROLE
        )

    @property
    def signal_indices(self) -> tuple[int, ...]:
        """Return positions of signal features in the assembled tensor."""

        return tuple(
            index
            for index, feature in enumerate(self.features)
            if feature.role == SIGNAL_ROLE
        )

    def index(self, feature_name: str) -> int:
        """Return the canonical index for ``feature_name``."""

        try:
            return self.feature_names.index(feature_name)
        except ValueError as error:
            raise ValueError(f"Unknown model feature: {feature_name!r}.") from error

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation."""

        return {
            "spec_version": FEATURE_SPEC_VERSION,
            "contract": self.contract,
            "schema_version": self.schema_version,
            "output_scale": self.output_scale,
            "features": [feature.to_dict() for feature in self.features],
        }

    @property
    def fingerprint(self) -> str:
        """Return a SHA-256 identifier for the complete semantic contract."""

        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FeatureSpec:
        """Build and validate a feature specification mapping."""

        version = int(payload.get("spec_version", FEATURE_SPEC_VERSION))
        if version != FEATURE_SPEC_VERSION:
            raise ValueError(f"Unsupported feature spec version: {version}.")
        return cls(
            contract=str(payload["contract"]),
            schema_version=int(payload["schema_version"]),
            output_scale=str(payload.get("output_scale", IDENTITY_TRANSFORM)),
            features=tuple(
                FeatureDefinition.from_dict(item) for item in payload["features"]
            ),
        )

    @classmethod
    def from_json_file(cls, path: Path) -> FeatureSpec:
        """Load a feature specification from a UTF-8 JSON file."""

        with Path(path).open(encoding="utf-8") as source:
            return cls.from_dict(json.load(source))


def _identity_feature(name: str, role: str) -> FeatureDefinition:
    """Create a required packed-input feature with identity preprocessing."""

    bounds = {"valid_min": 0.0, "valid_max": 1.0} if role == CONTEXT_ROLE else {}
    return FeatureDefinition(name=name, role=role, **bounds)


NORMALIZED_FEATURE_SPEC = FeatureSpec(
    contract=NORMALIZED_CONTRACT,
    schema_version=2,
    features=tuple(
        _identity_feature(name, SIGNAL_ROLE if index < 4 else CONTEXT_ROLE)
        for index, name in enumerate(FEATURE_NAMES)
    ),
)

LEGACY_FEATURE_SPEC = FeatureSpec(
    contract=LEGACY_CONTRACT,
    schema_version=1,
    output_scale="ls_rms",
    features=(
        FeatureDefinition("h_ls_real", SIGNAL_ROLE, transform=DIVIDE_BY_LS_RMS),
        FeatureDefinition("h_ls_imag", SIGNAL_ROLE, transform=DIVIDE_BY_LS_RMS),
        FeatureDefinition("h_srs_real", SIGNAL_ROLE, transform=DIVIDE_BY_LS_RMS),
        FeatureDefinition("h_srs_imag", SIGNAL_ROLE, transform=DIVIDE_BY_LS_RMS),
        FeatureDefinition(
            "noise_variance",
            CONTEXT_ROLE,
            transform=NOISE_TO_LOG10,
            valid_min=0.0,
        ),
        FeatureDefinition(
            "doppler_hz",
            CONTEXT_ROLE,
            transform=LOG1P_NORMALIZE,
            transform_parameter=math.log(1_001),
            valid_min=0.0,
        ),
        FeatureDefinition(
            "srs_age_ms",
            CONTEXT_ROLE,
            transform=LOG1P_NORMALIZE,
            transform_parameter=math.log(101),
            valid_min=0.0,
        ),
    ),
)

_KNOWN_SPECS = {
    NORMALIZED_CONTRACT: NORMALIZED_FEATURE_SPEC,
    LEGACY_CONTRACT: LEGACY_FEATURE_SPEC,
}


def feature_spec_for_contract(contract: str) -> FeatureSpec:
    """Return the built-in specification for a historical contract."""

    try:
        return _KNOWN_SPECS[contract]
    except KeyError as error:
        raise ValueError(f"Unsupported input contract: {contract!r}.") from error


def feature_spec_from_checkpoint(checkpoint: Mapping[str, Any]) -> FeatureSpec:
    """Read a feature spec while preserving compatibility with old checkpoints."""

    if "feature_spec" in checkpoint:
        spec = FeatureSpec.from_dict(checkpoint["feature_spec"])
        saved_fingerprint = checkpoint.get("feature_spec_fingerprint")
        if saved_fingerprint is not None and saved_fingerprint != spec.fingerprint:
            raise ValueError("Checkpoint feature specification fingerprint is invalid.")
        return spec

    contract = str(checkpoint.get("input_contract", LEGACY_CONTRACT))
    spec = feature_spec_for_contract(contract)
    saved_names = tuple(checkpoint.get("feature_names", ()))
    if saved_names and saved_names != spec.feature_names:
        raise ValueError(
            "Legacy checkpoint feature names do not match its declared contract."
        )
    return spec


def validate_checkpoint_contract(
    checkpoint: Mapping[str, Any], expected_spec: FeatureSpec
) -> None:
    """Reject weights whose feature semantics differ from the expected input."""

    saved_spec = feature_spec_from_checkpoint(checkpoint)
    if saved_spec.fingerprint != expected_spec.fingerprint:
        raise ValueError(
            "Checkpoint feature contract differs from the dataset. "
            "Use an adapter or start a new training run."
        )

    saved_pilots = tuple(checkpoint.get("pilot_indices", PILOT_SYMBOL_INDICES))
    if saved_pilots != PILOT_SYMBOL_INDICES:
        raise ValueError("Checkpoint pilot positions differ from the LTE tensor contract.")


def parse_feature_names(value: Any) -> tuple[str, ...]:
    """Normalize an HDF5 feature-name attribute into a tuple."""

    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        names = tuple(name.strip() for name in value.split(",") if name.strip())
    else:
        if hasattr(value, "ravel"):
            value = value.ravel().tolist()
        if not isinstance(value, Sequence):
            raise ValueError("Unsupported feature_names attribute type.")
        decoded = tuple(
            item.decode("utf-8") if isinstance(item, bytes) else str(item)
            for item in value
        )
        # MATLAB string arrays often arrive through h5py as a one-element object
        # array containing the complete CSV attribute.
        names = (
            tuple(name.strip() for name in decoded[0].split(",") if name.strip())
            if len(decoded) == 1 and "," in decoded[0]
            else decoded
        )
    if not names or len(names) != len(set(names)):
        raise ValueError("Dataset feature_names must be non-empty and unique.")
    return names
