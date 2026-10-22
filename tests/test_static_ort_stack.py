"""Shape specialization and physical-unit scoring invariants; no benchmark loop."""
from pathlib import Path
import sys
import unittest

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/benchmarks"))
from try_static_ort_stack import freeze_shape, physical_nmse


class StaticStackTests(unittest.TestCase):
    def test_specialization_preserves_source_and_weights(self):
        original = onnx.load(ROOT / "artifacts/results/depthwise_avx2/candidate_depthwise.onnx")
        before = original.SerializeToString()
        fixed = freeze_shape(original)
        self.assertEqual(before, original.SerializeToString())
        shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in fixed.graph.input}
        self.assertEqual(shapes, {"dmrs":[1,1,4,2,300], "srs":[1,1,5,300], "doppler":[1,1]})
        self.assertEqual([v.SerializeToString() for v in original.graph.initializer],
                         [v.SerializeToString() for v in fixed.graph.initializer])

    def test_nmse_uses_physical_units(self):
        normalized = np.ones((2,1,2,3,14), np.float32)
        scales = [np.full((1,1,1,1), v, np.float32) for v in (2,4)]
        truth = np.ones((2,1,3,14), np.complex64) * (1+1j)
        truth[0] *= 2
        truth[1] *= 4
        self.assertEqual(physical_nmse(normalized, scales, truth), 0)
        self.assertEqual(physical_nmse(np.zeros_like(normalized), scales, truth), 1)


if __name__ == "__main__":
    unittest.main()
