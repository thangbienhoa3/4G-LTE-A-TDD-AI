"""Guard exact-output static fusions, fixed topology and CPU-specific deployment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import unittest

import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort

from deployment.optional_srs_ort import OptionalSrsOrt
from deployment.prepare_optional_student import freeze_shape
from deployment.student_fast_graph import fast_student_graph

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/models/best_optional_student.onnx"
LIBRARY = ROOT / "build/student_fast/fast.dll"


class FastGraphTests(unittest.TestCase):
    def test_executor_preserves_source_initializers_and_public_contract(self):
        source = onnx.load(SOURCE)
        before = source.SerializeToString()
        result = fast_student_graph(source, executor=True)
        self.assertEqual(source.SerializeToString(), before)
        self.assertEqual(len(result.graph.node), 1)
        self.assertEqual(result.graph.node[0].op_type, "StudentExecutor")
        self.assertEqual([t.SerializeToString() for t in result.graph.initializer],
                         [t.SerializeToString() for t in source.graph.initializer])
        expected = freeze_shape(source)
        self.assertEqual([v.SerializeToString() for v in result.graph.input],
                         [v.SerializeToString() for v in expected.graph.input])
        self.assertEqual(result.graph.output[0].SerializeToString(), expected.graph.output[0].SerializeToString())

    def test_modified_or_exposed_graph_is_rejected(self):
        for mutation in ("exposed", "changed_operator", "changed_dilation"):
            model = onnx.load(SOURCE)
            if mutation == "exposed":
                model.graph.output.append(helper.make_tensor_value_info("dmrs", TensorProto.FLOAT, [1,1,4,2,300]))
            elif mutation == "changed_operator":
                next(n for n in model.graph.node if n.op_type == "Relu").op_type = "Sigmoid"
            else:
                conv = next(n for n in model.graph.node if n.name == "/blocks.0/depthwise/Conv")
                next(a for a in conv.attribute if a.name == "dilations").ints[0] = 3
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "Unsupported"):
                fast_student_graph(model, executor=True)


@unittest.skipUnless(LIBRARY.is_file(), "Build student fast operators first")
class FastKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = OptionalSrsOrt(optimize_student=False)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.register_custom_ops_library(str(LIBRARY))
        cls.options = opts
        cls.session = ort.InferenceSession(
            fast_student_graph(onnx.load(SOURCE), executor=True).SerializeToString(),
            opts, providers=["CPUExecutionProvider"])

    def test_physical_input_mask_noise_and_doppler_parity(self):
        rng = np.random.default_rng(963)
        io = self.runner.workspace(1, 300).io
        for i in range(32):
            amplitude = np.float32(10. ** ((i % 7 - 3) / 2))
            dmrs = ((rng.normal(size=(1,1,2,300)) + 1j*rng.normal(size=(1,1,2,300))) * amplitude).astype(np.complex64)
            srs = dmrs[:, :, 0].copy()
            mask = rng.integers(0, 2, srs.shape).astype(np.float32)
            if i % 3 == 0:
                mask.fill(0)
            if i % 3 == 1:
                mask.fill(1)
            feed = io.prepare(dmrs, .01*amplitude**2, srs, mask, 0., np.array([[i % 5 * 75]], np.float32))
            expected = self.runner.session.run(None, feed)[0]
            actual = self.session.run(None, feed)[0]
            np.testing.assert_array_equal(actual, expected)
            if i % 3 == 0:
                changed = {key: value.copy() for key, value in feed.items()}
                changed["srs"][:, :, (0,1,3,4), :] = rng.normal(size=(1,1,4,300)).astype(np.float32)
                np.testing.assert_array_equal(self.session.run(None, changed)[0], actual)

    def test_parallel_calls_have_independent_scratch(self):
        rng = np.random.default_rng(761)
        feeds = []
        for _ in range(12):
            dmrs = rng.normal(size=(1,1,4,2,300)).astype(np.float32)
            dmrs[:, :, 2:] = np.abs(dmrs[:, :, 2:])
            srs = np.abs(rng.normal(size=(1,1,5,300))).astype(np.float32)
            srs[:, :, 2] = 1
            feeds.append({"dmrs": dmrs, "srs": srs, "doppler": np.array([[125]], np.float32)})
        expected = [self.runner.session.run(None, feed)[0] for feed in feeds]
        with ThreadPoolExecutor(max_workers=3) as pool:
            actual = list(pool.map(lambda feed: self.session.run(None, feed)[0], feeds))
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)

    def test_depthwise_dilation_edges_and_vector_tails(self):
        rng = np.random.default_rng(618)
        for dilation in (1, 2, 4, 8):
            inputs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape)
                      for n, shape in (("x", [1,32,300]), ("w", [32,1,3]), ("b", [32]))]
            graph = helper.make_graph([
                helper.make_node("Conv", ["x", "w", "b"], ["raw"], group=32,
                                 dilations=[dilation], pads=[dilation, dilation]),
                helper.make_node("Relu", ["raw"], ["reference"]),
                helper.make_node("StudentDepthwise", ["x", "w", "b"], ["actual"],
                                 domain="local.student", dilation=dilation)], "depthwise", inputs,
                [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1,32,300]) for n in ("reference", "actual")])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("",17), helper.make_opsetid("local.student",1)])
            model.ir_version = 9
            session = ort.InferenceSession(model.SerializeToString(), self.options, providers=["CPUExecutionProvider"])
            feed = {v.name: rng.normal(size=[d.dim_value for d in v.type.tensor_type.shape.dim]).astype(np.float32) for v in inputs}
            reference, actual = session.run(None, feed)
            np.testing.assert_array_equal(actual, reference)


if __name__ == "__main__":
    unittest.main()
