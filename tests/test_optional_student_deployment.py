"""Exercise the main student route, fallback and bundle integrity on real models."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from deployment.optional_srs_ort import OptionalSrsOrt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/models/best_optional_student.onnx"
BUNDLE = SOURCE.parent / "student_cpu"


@unittest.skipUnless((BUNDLE / "manifest.json").is_file(), "Build student_cpu bundle first")
class StudentDeploymentTests(unittest.TestCase):
    def test_default_route_and_dynamic_shape_parity(self):
        runner = OptionalSrsOrt()
        self.assertIn(runner.optimization_mode, ("static_avx2_bound", "static_bound", "static_avx2_executor_bound"))
        rng = np.random.default_rng(31)
        for r, k in ((1, 300), (1, 72), (2, 300), (1, 300)):
            entry = runner.workspace(r, k)
            self.assertEqual(entry.session is runner.session, (r, k) != (1, 300))
            for missing in (False, True):
                dmrs = (rng.normal(size=(1,r,2,k)) + 1j*rng.normal(size=(1,r,2,k))).astype(np.complex64)
                srs = (rng.normal(size=(1,r,k)) + 1j*rng.normal(size=(1,r,k))).astype(np.complex64)
                feed = entry.io.prepare(dmrs, .01, srs, float(not missing), .02, np.array([[200]], np.float32))
                expected = runner.session.run(None, feed)[0]
                np.testing.assert_array_equal(entry.run(), expected)
                physical = expected * entry.io.scale[..., None]
                np.testing.assert_array_equal(entry.io.restore(), physical[:,:,0] + 1j*physical[:,:,1])

    def test_explicit_disable_uses_dynamic(self):
        runner = OptionalSrsOrt(SOURCE, optimize_student=False)
        self.assertIs(runner.workspace(1, 300).session, runner.session)
        self.assertEqual(runner.optimization_mode, "dynamic_bound")

    def test_non_avx2_uses_static_without_custom_operator(self):
        with patch("deployment.optional_srs_ort.supports_student_avx2", return_value=False):
            runner = OptionalSrsOrt(SOURCE)
        self.assertEqual(runner.optimization_mode, "static_bound")
        self.assertIsNone(runner._fusion_library)
        self.assertIsNot(runner.workspace(1, 300).session, runner.session)

    def test_integrity_failure_falls_back_before_loading_library(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / SOURCE.name
            shutil.copy2(SOURCE, source)
            shutil.copytree(BUNDLE, source.parent / "student_cpu")
            (source.parent / "student_cpu/fusion.dll").write_bytes(b"invalid")
            with self.assertWarnsRegex(RuntimeWarning, "integrity mismatch"):
                runner = OptionalSrsOrt(source)
            self.assertIs(runner.workspace(1, 300).session, runner.session)
            self.assertEqual(runner.optimization_mode, "dynamic_bound")

    def test_session_failure_reports_dynamic_fallback(self):
        runner = OptionalSrsOrt(SOURCE)
        with patch("deployment.optional_srs_ort.ort.InferenceSession", side_effect=RuntimeError("load failure")):
            with self.assertWarnsRegex(RuntimeWarning, "fell back to dynamic"):
                entry = runner.workspace(1, 300)
        self.assertIs(entry.session, runner.session)
        self.assertEqual(runner.optimization_mode, "dynamic_bound")

    def test_fast_integrity_failure_retains_previous_static_route(self):
        if not (BUNDLE / "fast.dll").is_file():
            self.skipTest("Build fast bundle first")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / SOURCE.name
            shutil.copy2(SOURCE, source)
            shutil.copytree(BUNDLE, source.parent / "student_cpu")
            (source.parent / "student_cpu/fast.dll").write_bytes(b"invalid")
            with self.assertWarnsRegex(RuntimeWarning, "Fast student integrity mismatch"):
                runner = OptionalSrsOrt(source)
            self.assertEqual(runner.optimization_mode, "static_avx2_bound")
            self.assertEqual(runner._fusion_library.name, "fusion.dll")

    def test_fast_cpu_mismatch_retains_previous_static_route(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / SOURCE.name
            shutil.copy2(SOURCE, source)
            shutil.copytree(BUNDLE, source.parent / "student_cpu")
            path = source.parent / "student_cpu/manifest.json"
            manifest = json.loads(path.read_text())
            if "fast" not in manifest:
                self.skipTest("Build fast bundle first")
            manifest["fast"]["cpu"] = "incompatible CPU"
            path.write_text(json.dumps(manifest))
            with self.assertWarnsRegex(RuntimeWarning, "CPU mismatch"):
                runner = OptionalSrsOrt(source)
            self.assertEqual(runner.optimization_mode, "static_avx2_bound")


if __name__ == "__main__":
    unittest.main()
