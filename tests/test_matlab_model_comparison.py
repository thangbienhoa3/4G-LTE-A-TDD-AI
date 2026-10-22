"""Regression checks for benchmark scoring across normalized model outputs."""

import unittest

import numpy as np

from benchmarks.compare_matlab_models import sample_errors


class MatlabComparisonMetricTests(unittest.TestCase):
    def test_per_sample_ratios_are_not_global_energy_ratio(self):
        target = np.array([[[[1.]]], [[[10.]]]], dtype=np.float32)
        prediction = target + 1
        np.testing.assert_allclose(sample_errors(prediction, target), [1, .01])

    def test_shared_amplitude_conversion_preserves_nmse(self):
        rng = np.random.default_rng(84)
        target = rng.normal(size=(3, 2, 1200, 14)).astype(np.float32)
        prediction = target + .1
        np.testing.assert_allclose(sample_errors(prediction, target),
                                   sample_errors(prediction * 2, target * 2))

    def test_invalid_predictions_are_rejected(self):
        with self.assertRaises(ValueError):
            sample_errors(np.array([[np.nan]]), np.ones((1, 1)))
        with self.assertRaises(ValueError):
            sample_errors(np.ones((1, 2)), np.ones((1, 1)))


if __name__ == "__main__":
    unittest.main()
