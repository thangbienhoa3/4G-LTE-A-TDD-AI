"""Dynamic shape, binding lifetime and cache checks against the original model."""
from pathlib import Path
import unittest

import numpy as np

from deployment.optional_srs_ort import OptionalSrsOrt


class DynamicOrtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = OptionalSrsOrt(Path(__file__).resolve().parents[1] / "artifacts/models/best_optional_srs.onnx",
                                    max_workspaces=2)

    def test_shape_switch_and_bound_output_parity(self):
        session = self.runner.session
        rng = np.random.default_rng(22)
        for r, k in ((1, 12), (2, 48), (1, 300), (1, 12)):
            entry = self.runner.workspace(r, k)
            self.assertIs(entry, self.runner.workspace(r, k))
            for missing in (False, True):
                dmrs = (rng.normal(size=(1,r,2,k)) + 1j*rng.normal(size=(1,r,2,k))).astype(np.complex64)
                srs = np.ones((1,r,k), np.complex64)
                args = (dmrs, .01, srs, np.float32(not missing), .02, np.array([[50]], np.float32))
                feed = entry.io.prepare(*args)
                expected = session.run(None, feed)[0]
                actual = entry.run()
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(entry._output_value.data_ptr(), actual.ctypes.data)
                physical = expected * entry.io.scale[..., None]
                np.testing.assert_array_equal(entry.io.restore(), physical[:,:,0] + 1j*physical[:,:,1])
            self.assertIs(session, self.runner.session)
            self.assertLessEqual(len(self.runner._workspaces), 2)

    def test_lru_eviction(self):
        self.runner._workspaces.clear()
        first = self.runner.workspace(1, 12)
        second = self.runner.workspace(1, 24)
        self.runner.workspace(1, 12)
        self.runner.workspace(1, 36)
        self.assertIs(first, self.runner.workspace(1, 12))
        self.assertIsNot(second, self.runner.workspace(1, 24))

    def test_unprepared_and_invalid_shape(self):
        with self.assertRaises(ValueError):
            self.runner.workspace(1, 13).run()
        for r, k in ((0, 12), (1, -1), (True, 12), (1, 3.5)):
            with self.assertRaises(ValueError):
                self.runner.workspace(r, k)


if __name__ == "__main__":
    unittest.main()
