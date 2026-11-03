"""Independent small cases for physical optional-SRS benchmark arithmetic."""
import unittest

import numpy as np

from benchmarks.benchmark_optional_srs_physical import (
    _groups, ls_grid, physical_row, sample_nmse, summarize, validate_pilot_batch,
)
from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO


class PhysicalBenchmarkTests(unittest.TestCase):
    def test_nmse_and_zero_target(self):
        truth = np.ones((1, 1, 2, 14), np.complex64)
        self.assertEqual(sample_nmse(2 * truth, truth), 1.0)
        with self.assertRaisesRegex(ValueError, "Zero-energy"):
            sample_nmse(truth, np.zeros_like(truth))

    def test_ls_time_interpolation_and_clamping(self):
        pilots = np.empty((1, 1, 2, 2), np.complex64)
        pilots[:, :, 0] = 2 + 1j
        pilots[:, :, 1] = 9 + 1j
        grid = ls_grid(pilots)
        np.testing.assert_array_equal(grid[0, 0, :, :4], np.array([[2 + 1j] * 4] * 2))
        np.testing.assert_array_equal(grid[0, 0, :, 10:], np.array([[9 + 1j] * 4] * 2))
        np.testing.assert_allclose(grid[0, 0, :, 6], 5 + 1j)

    def test_physical_row_keeps_only_measured_srs_and_rms(self):
        x = np.zeros((7, 12, 2), np.float32)
        x[0] = 1
        x[2, 2, 0] = 3
        x[2, 2, 1] = 3
        x[2, 3, 0] = 99  # Stored interpolation must not become a measurement.
        y = np.ones((2, 12, 14), np.float32)
        row, truth = physical_row(x, y, {"rms_scale": 2, "noise_variance_scaled": .25,
                                         "doppler_hz": 70}, np.array([2]))
        self.assertEqual(row[0][0, 0, 0, 0], 2)
        self.assertEqual(row[2][0, 0, 2], 6)
        self.assertEqual(row[2][0, 0, 3], 0)
        self.assertEqual(row[3].sum(), 1)
        self.assertEqual(row[1], 1)
        self.assertEqual(truth[0, 0, 0, 0], 2 + 2j)

    def test_grouping_linear_mean_and_percentiles(self):
        rows = [{"scenario": "A", "mode": "with_srs", "K": 300, "snr_db": 0,
                 "nmse_ls": value} for value in (1., 9.)]
        group, = _groups(rows).values()
        self.assertEqual(np.mean([row["nmse_ls"] for row in group]), 5.)
        self.assertAlmostEqual(10 * np.log10(5), 6.989700043)
        stats = summarize([{"prepare_us": v, "inference_us": v,
                            "restore_us": v, "total_us": 3 * v} for v in (1., 3.)])
        self.assertEqual(stats["total_us"]["p50_us"], 6.)

    def test_prepare_restore_physical_units_and_mask(self):
        io = OptionalSrsNumpyIO(12)
        h = np.full((1, 1, 2, 12), 2 + 0j, np.complex64)
        s = np.full((1, 1, 12), 8 + 0j, np.complex64)
        feed = io.prepare(h, np.float32(1), s, np.zeros_like(s.real), np.float32(1),
                          np.array([[0]], np.float32))
        self.assertEqual(float(io.scale[0, 0, 0, 0]), 2.)
        self.assertTrue(np.all(feed["srs"] == 0))
        prediction = np.zeros((1, 1, 2, 12, 14), np.float32)
        prediction[:, :, 0] = 3
        np.testing.assert_array_equal(io.restore(prediction),
                                      np.full((1, 1, 12, 14), 6 + 0j, np.complex64))

    def test_pilot_only_guard_rejects_wrong_interpolation(self):
        x = np.zeros((1, 7, 1200, 2), np.float32)
        x[:, 0] = 1
        x[:, 2, :, :] = 2
        x[:, 4] = 5 / 35
        metadata = {"snr_db": np.array([0], np.float32),
                    "doppler_hz": np.array([0], np.float32),
                    "srs_age_ms": np.array([1], np.float32)}
        comb = np.arange(24, 1176, 2)
        validate_pilot_batch(x, metadata, comb)
        x[:, 2, 25] = 3
        with self.assertRaises(AssertionError):
            validate_pilot_batch(x, metadata, comb)


if __name__ == "__main__":
    unittest.main()
