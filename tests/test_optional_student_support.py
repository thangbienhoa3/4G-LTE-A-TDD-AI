"""Regression coverage for helpers extracted from retired benchmark scripts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import onnxruntime as ort

from benchmarks.optional_student_support import options, physical_nmse, receiver_rows
from data.legacy_history_adapter import FIXED_SRS
from data.lte_benchmark import BENCHMARK_SOURCE, inspect_benchmark


class StudentSupportTests(unittest.TestCase):
    def test_receiver_rows_restore_units_and_only_measured_comb(self):
        legacy = np.ones((1, 7, 300, 2), np.float32)
        legacy[:, 2:4] = 99
        legacy[0, 2, 4] = 3
        legacy[0, 3, 4] = 4
        data = SimpleNamespace(legacy=SimpleNamespace(numpy=lambda: legacy))
        info = {"local_comb": np.array([4]), "metadata": {
            "rms_scale": [2.], "noise_variance_scaled": [.25], "doppler_hz": [75.]}}
        for missing in (False, True):
            dmrs, noise, srs, mask, srs_noise, doppler = receiver_rows(data, info, missing)[0]
            self.assertEqual(dmrs.shape, (1, 1, 2, 300))
            self.assertEqual(dmrs.dtype, np.complex64)
            self.assertTrue(dmrs.flags.c_contiguous)
            np.testing.assert_array_equal(dmrs, 2 + 2j)
            self.assertEqual(noise, 1.)
            self.assertEqual(srs_noise, noise)
            self.assertEqual(srs[0, 0, 4], 0 if missing else 6 + 8j)
            self.assertEqual(srs[0, 0, 5], 0)
            self.assertEqual(mask.sum(), 0 if missing else 1)
            np.testing.assert_array_equal(doppler, [[75.]])

    def test_physical_nmse_restores_scale_and_averages_sample_ratios(self):
        prediction = np.zeros((2, 1, 2, 300, 14), np.float32)
        prediction[0, :, 0] = 1
        prediction[1, :, 0] = 2.5
        truth = np.ones((2, 1, 300, 14), np.complex64)
        truth[1] = 10
        scales = [np.full((1, 1, 1, 1), v, np.float32) for v in (2, 4)]
        self.assertEqual(physical_nmse(prediction, scales, truth), .5)

    def test_options_preserve_cpu_execution_and_spinning_controls(self):
        for threads, spinning in ((1, False), (2, True)):
            value = options(threads=threads, spinning=spinning)
            self.assertEqual(value.intra_op_num_threads, threads)
            self.assertEqual(value.inter_op_num_threads, 1)
            self.assertEqual(value.execution_mode, ort.ExecutionMode.ORT_SEQUENTIAL)
            self.assertEqual(value.graph_optimization_level, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
            self.assertEqual(value.get_session_config_entry("session.intra_op.allow_spinning"), str(int(spinning)))
            self.assertEqual(value.get_session_config_entry("session.inter_op.allow_spinning"), "0")

    def test_lte_validator_keeps_lineage_and_noise_checks(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "shard.h5"
            with h5py.File(path, "w") as file:
                file.attrs.update({
                    "generator_source_sha256": BENCHMARK_SOURCE,
                    "waveform_kind": "pilot_only",
                    "scaling": "shared RMS of noisy current LS; target never used",
                    "srs_interpolation": "linear inside comb; nearest at band edges",
                    "snr_reference": "unit expected channel power per pilot RE",
                    "ue_config": json.dumps(dict(NULRB=100, NTxAnts=1, CyclicPrefixUL="Normal",
                        DuplexMode="TDD", TDDConfig=0, SSC=0, NSubframe=2, Windowing=0)),
                    "srs_config": json.dumps(FIXED_SRS),
                })
                file.create_dataset("X_input", shape=(1, 7, 1200, 2), dtype=np.float32)
                metadata = file.create_group("metadata")
                for key, value in dict(rms_scale=2., srs_age_ms=1., snr_db=0.,
                        noise_variance_scaled=.25, current_subframe=2., srs_subframe=1.).items():
                    metadata[key] = [value]
            with patch("data.lte_benchmark.SISOChannelDataset") as loader:
                loader.return_value.split = "test"
                loader.return_value.num_subcarriers = 1200
                self.assertEqual(inspect_benchmark(path)["rms_scale"][0], 2.)
                loader.return_value.close.assert_called_once()
                with h5py.File(path, "r+") as file:
                    file["metadata/noise_variance_scaled"][0] = .5
                with self.assertRaises(AssertionError):
                    inspect_benchmark(path)
                with h5py.File(path, "r+") as file:
                    file.attrs["generator_source_sha256"] = "untrusted"
                with self.assertRaisesRegex(ValueError, "generator_source_sha256"):
                    inspect_benchmark(path)


if __name__ == "__main__":
    unittest.main()
