"""Build and verify immutable manifests for LTE HDF5 dataset shards.

Examples:
    python src/data/dataset_manifest.py build `
        --files "data/siso_h5/*_part*.h5" `
        --output data/siso_h5/manifest.json
    python src/data/dataset_manifest.py verify data/siso_h5/manifest.json
"""

from __future__ import annotations

# Support direct script execution as well as package imports.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Iterable

import h5py
import numpy as np

from estimation.channel_contract import parse_feature_names
from data.channel_data import resolve_dataset_paths


MANIFEST_VERSION = 1
READ_CHUNK_BYTES = 4 * 1_024**2
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of ``path`` using bounded memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(READ_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_path(path: Path) -> str:
    """Prefer a project-relative POSIX path for reproducible manifests."""

    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _scalar_attribute(file: h5py.File, name: str) -> Any:
    """Read and normalize a required scalar HDF5 attribute."""

    if name not in file.attrs:
        raise ValueError(f"{file.filename}: missing attribute {name!r}.")
    value = np.asarray(file.attrs[name]).item()
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _range(values: np.ndarray) -> list[float | int]:
    """Return JSON-native minimum and maximum values."""

    minimum, maximum = np.min(values).item(), np.max(values).item()
    return [minimum, maximum]


def inspect_shard(path: Path, *, include_checksum: bool = True) -> dict[str, Any]:
    """Return lineage, shape, and scenario coverage for one HDF5 shard."""

    path = Path(path)
    with h5py.File(path, "r") as file:
        input_dataset = file["X_input"]
        target_dataset = file["Y_target"]
        metadata = file["metadata"]
        seed_ids = metadata["seed_id"][:].reshape(-1)
        record: dict[str, Any] = {
            "path": _portable_path(path),
            "bytes": path.stat().st_size,
            "schema_version": int(_scalar_attribute(file, "schema_version")),
            "complete": int(_scalar_attribute(file, "complete")),
            "split": str(_scalar_attribute(file, "split")),
            "feature_names": list(
                parse_feature_names(_scalar_attribute(file, "feature_names"))
            ),
            "input_shape": list(input_dataset.shape),
            "target_shape": list(target_dataset.shape),
            "input_dtype": str(input_dataset.dtype),
            "target_dtype": str(target_dataset.dtype),
            "samples": int(input_dataset.shape[0]),
            "seed_range": _range(seed_ids),
            "unique_seeds": int(len(np.unique(seed_ids))),
        }
        coverage_fields = ("profile_id", "snr_db", "doppler_hz", "srs_age_ms")
        record["coverage"] = {
            name: {
                "range": _range(metadata[name][:]),
                "unique": np.unique(metadata[name][:]).tolist(),
            }
            for name in coverage_fields
            if name in metadata
        }
        for name in (
            "bandwidth_mhz",
            "num_resource_blocks",
            "num_subcarriers",
            "max_shard_mib",
            "matlab_version",
            "generator_git_commit",
            "generator_source_sha256",
            "generator_physics_sha256",
            "waveform_kind",
            "cell_resource_blocks",
            "allocation_start_prb",
            "low_snr_fraction",
            "ue_config",
            "srs_config",
        ):
            if name in file.attrs:
                value = file.attrs[name]
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                record[name] = str(value)
    if include_checksum:
        record["sha256"] = sha256_file(path)
    return record


def _git_revision() -> dict[str, Any]:
    """Return best-effort local Git revision metadata without failing builds."""

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def _dataset_id(shards: Iterable[dict[str, Any]]) -> str:
    """Derive a stable identifier from shard content and semantics."""

    identity = [
        {
            "sha256": shard["sha256"],
            "schema_version": shard["schema_version"],
            "split": shard["split"],
            "feature_names": shard["feature_names"],
            "samples": shard["samples"],
        }
        for shard in shards
    ]
    canonical = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_manifest(paths: Iterable[Path]) -> dict[str, Any]:
    """Build a deterministic dataset manifest for sorted shard paths."""

    shards = [inspect_shard(path) for path in sorted(map(Path, paths))]
    if not shards:
        raise ValueError("A dataset manifest requires at least one shard.")
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset_id": _dataset_id(shards),
        "manifest_git": _git_revision(),
        "shards": shards,
        "total_samples": sum(shard["samples"] for shard in shards),
    }


def write_manifest(paths: Iterable[Path], output: Path) -> dict[str, Any]:
    """Build a manifest and atomically write formatted UTF-8 JSON."""

    manifest = build_manifest(paths)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return manifest


def verify_manifest(path: Path) -> dict[str, Any]:
    """Recompute every shard checksum and reject changed semantic metadata."""

    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError("Unsupported dataset manifest version.")

    actual_shards = []
    for expected in manifest["shards"]:
        shard_path = Path(expected["path"])
        if not shard_path.is_absolute():
            shard_path = PROJECT_ROOT / shard_path
        actual = inspect_shard(shard_path)
        # Manifest creation metadata is outside shard identity; every recorded
        # shard property, including a generator commit when present, is immutable.
        if actual != expected:
            changed = sorted(
                key
                for key in set(actual) | set(expected)
                if actual.get(key) != expected.get(key)
            )
            raise ValueError(
                f"Manifest mismatch for {expected['path']}: changed {changed}."
            )
        actual_shards.append(actual)

    actual_id = _dataset_id(actual_shards)
    if actual_id != manifest.get("dataset_id"):
        raise ValueError("Dataset identifier does not match verified shards.")
    if sum(shard["samples"] for shard in actual_shards) != manifest.get(
        "total_samples"
    ):
        raise ValueError("Manifest total_samples is inconsistent.")
    return manifest


def parse_args() -> argparse.Namespace:
    """Parse manifest build or verification commands."""

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--files", nargs="+", required=True)
    build_parser.add_argument("--output", required=True, type=Path)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("manifest", type=Path)
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Execute one manifest command and print its stable dataset identifier."""

    if args.command == "build":
        paths = resolve_dataset_paths(args.files)
        manifest = write_manifest(paths, args.output)
        print(f"Saved manifest: {args.output}")
    else:
        manifest = verify_manifest(args.manifest)
        print(f"Verified manifest: {args.manifest}")
    print(
        f"dataset_id={manifest['dataset_id']}; "
        f"samples={manifest['total_samples']}; shards={len(manifest['shards'])}"
    )


if __name__ == "__main__":
    main(parse_args())
