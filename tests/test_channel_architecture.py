"""Regression tests for feature contracts, adapters, and model composition."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from channel_contract import (  # noqa: E402
    CONTEXT_ROLE,
    FEATURE_NAMES,
    LEGACY_CONTRACT,
    METADATA_SOURCE,
    MIN_MAX_NORMALIZE,
    NORMALIZED_CONTRACT,
    NORMALIZED_FEATURE_SPEC,
    NUM_PILOTS,
    NUM_SUBCARRIERS,
    NUM_SYMBOLS,
    FeatureDefinition,
    FeatureSpec,
    parse_feature_names,
    validate_checkpoint_contract,
)
from channel_data import SISOChannelDataset  # noqa: E402
from channel_model import SISOChannelEstimator  # noqa: E402
from dataset_manifest import verify_manifest, write_manifest  # noqa: E402
from subband import ChunkShuffleSampler  # noqa: E402


class FeatureContractTest(unittest.TestCase):
    """Verify stable serialization and checkpoint compatibility rules."""

    def test_feature_spec_round_trip_preserves_fingerprint(self) -> None:
        restored = FeatureSpec.from_dict(NORMALIZED_FEATURE_SPEC.to_dict())

        self.assertEqual(restored, NORMALIZED_FEATURE_SPEC)
        self.assertEqual(restored.fingerprint, NORMALIZED_FEATURE_SPEC.fingerprint)

    def test_checkpoint_contract_rejects_legacy_weights_for_v2_data(self) -> None:
        checkpoint = {"input_contract": LEGACY_CONTRACT}

        with self.assertRaisesRegex(ValueError, "differs from the dataset"):
            validate_checkpoint_contract(checkpoint, NORMALIZED_FEATURE_SPEC)

    def test_matlab_object_array_feature_names_are_normalized(self) -> None:
        value = np.asarray(["h_ls_real,h_ls_imag"], dtype=object)

        self.assertEqual(
            parse_feature_names(value), ("h_ls_real", "h_ls_imag")
        )


class DatasetAdapterTest(unittest.TestCase):
    """Verify additive packed and metadata features without pipeline changes."""

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary_directory.name) / "test_part0001.h5"
        self.file_feature_names = ("unused_extra",) + FEATURE_NAMES
        self._write_dataset()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write_dataset(self) -> None:
        sample_count = 1
        inputs = np.zeros(
            (
                sample_count,
                len(self.file_feature_names),
                NUM_SUBCARRIERS,
                NUM_PILOTS,
            ),
            dtype=np.float32,
        )
        for index in range(len(self.file_feature_names)):
            inputs[:, index] = index / 10
        targets = np.zeros(
            (sample_count, 2, NUM_SUBCARRIERS, NUM_SYMBOLS), dtype=np.float32
        )

        with h5py.File(self.path, "w") as file:
            file.create_dataset("X_input", data=inputs)
            file.create_dataset("Y_target", data=targets)
            file.attrs["schema_version"] = np.uint32(2)
            file.attrs["complete"] = np.uint8(1)
            file.attrs["split"] = "test"
            file.attrs["feature_names"] = ",".join(self.file_feature_names)
            file.attrs["snr_bounds_db"] = [-5, 30]
            file.attrs["doppler_bounds_hz"] = [0, 300]
            file.attrs["srs_age_bounds_ms"] = [1, 10]
            file.attrs["dmrs_symbols_zero_based"] = [3, 10]
            metadata = file.create_group("metadata")
            metadata.create_dataset("seed_id", data=[851])
            metadata.create_dataset("cfo_hz", data=[125.0])

    def test_old_spec_ignores_unknown_additive_feature(self) -> None:
        dataset = SISOChannelDataset(self.path, NORMALIZED_FEATURE_SPEC)

        inputs, _ = dataset[0]

        self.assertEqual(inputs.shape[0], len(FEATURE_NAMES))
        # h_ls_real is index 1 in the file but index 0 in the model contract.
        torch.testing.assert_close(inputs[0], torch.full_like(inputs[0], 0.1))
        dataset.close()

    def test_direct_hdf5_subband_matches_full_sample_slice(self) -> None:
        dataset = SISOChannelDataset(self.path, NORMALIZED_FEATURE_SPEC)

        full_inputs, full_target = dataset[0]
        crop_inputs, crop_target = dataset.get_subband(0, 120, 300)

        torch.testing.assert_close(crop_inputs, full_inputs[:, 120:420])
        torch.testing.assert_close(crop_target, full_target[:, 120:420])
        self.assertEqual(dataset.storage_sample_chunk, 1)
        dataset.close()

    def test_custom_spec_sources_scalar_metadata(self) -> None:
        cfo_definition = FeatureDefinition(
            name="cfo_norm",
            role=CONTEXT_ROLE,
            source=METADATA_SOURCE,
            source_name="cfo_hz",
            transform=MIN_MAX_NORMALIZE,
            transform_offset=-500,
            transform_scale=1_000,
            valid_min=-500,
            valid_max=500,
        )
        feature_spec = FeatureSpec(
            contract=NORMALIZED_CONTRACT,
            schema_version=3,
            features=NORMALIZED_FEATURE_SPEC.features + (cfo_definition,),
        )
        dataset = SISOChannelDataset(self.path, feature_spec)

        inputs, _ = dataset[0]
        model = SISOChannelEstimator(
            channels=4,
            blocks=1,
            input_contract=NORMALIZED_CONTRACT,
            feature_spec=feature_spec,
        )
        prediction = model(inputs.unsqueeze(0))

        torch.testing.assert_close(inputs[-1], torch.full_like(inputs[-1], 125.0))
        transformed, _ = model.preprocessor(inputs.unsqueeze(0))
        torch.testing.assert_close(
            transformed[:, -1], torch.full_like(transformed[:, -1], 0.625)
        )
        self.assertEqual(prediction.shape, (1, 2, NUM_SUBCARRIERS, NUM_SYMBOLS))
        self.assertEqual(model.stem.in_channels, len(feature_spec.features))
        self.assertEqual(model.film_generators[0].in_features, 4)
        dataset.close()

    def test_manifest_detects_immutable_shard(self) -> None:
        manifest_path = Path(self.temporary_directory.name) / "manifest.json"

        written = write_manifest([self.path], manifest_path)
        verified = verify_manifest(manifest_path)

        self.assertEqual(verified["dataset_id"], written["dataset_id"])
        self.assertEqual(verified["total_samples"], 1)


class ModelCompatibilityTest(unittest.TestCase):
    """Verify that composition does not alter historical state-dict keys."""

    def test_default_model_state_dict_round_trip(self) -> None:
        original = SISOChannelEstimator(channels=8, blocks=2)
        clone = SISOChannelEstimator(channels=8, blocks=2)

        clone.load_state_dict(original.state_dict(), strict=True)

        self.assertEqual(tuple(original.state_dict()), tuple(clone.state_dict()))


class ChunkShuffleSamplerTest(unittest.TestCase):
    """Ensure I/O-local shuffle still visits every sample once."""

    def test_blocks_are_randomized_but_remain_contiguous(self) -> None:
        dataset = torch.utils.data.TensorDataset(torch.arange(10))
        dataset.storage_sample_chunk = 4
        sampler = ChunkShuffleSampler(
            dataset, generator=torch.Generator().manual_seed(3)
        )

        indices = list(sampler)

        self.assertEqual(sorted(indices), list(range(10)))
        for block in ({0, 1, 2, 3}, {4, 5, 6, 7}, {8, 9}):
            positions = [indices.index(index) for index in block]
            self.assertEqual(max(positions) - min(positions) + 1, len(block))


if __name__ == "__main__":
    unittest.main()
