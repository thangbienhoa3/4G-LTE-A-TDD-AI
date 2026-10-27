"""Protect student fusion graph boundaries and original trained constants."""
from pathlib import Path
import sys
import unittest

import onnx
from onnx import helper, TensorProto

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/benchmarks"))
from deployment.prepare_optional_student import fuse_student
from try_static_ort_stack import freeze_shape


class StudentFusionTests(unittest.TestCase):
    def setUp(self):
        self.model=freeze_shape(onnx.load(ROOT/"artifacts/models/best_optional_student.onnx"))

    def test_four_chains_preserve_weights_convs_and_source(self):
        before=self.model.SerializeToString()
        result=fuse_student(self.model)
        self.assertEqual(before,self.model.SerializeToString())
        self.assertEqual(len(self.model.graph.node)-8,len(result.graph.node))
        self.assertEqual(sum(n.op_type=="ResidualFilm1D" for n in result.graph.node),4)
        self.assertEqual([n.SerializeToString() for n in self.model.graph.initializer],
                         [n.SerializeToString() for n in result.graph.initializer])
        self.assertEqual([v.SerializeToString() for v in self.model.graph.output],
                         [v.SerializeToString() for v in result.graph.output])

    def test_shared_intermediate_is_rejected(self):
        add=next(n for n in self.model.graph.node if n.name=="/blocks.0/Add")
        self.model.graph.node.append(helper.make_node("Identity",[add.output[0]],["extra"]))
        with self.assertRaises(ValueError): fuse_student(self.model)

    def test_exposed_intermediate_is_rejected(self):
        add=next(n for n in self.model.graph.node if n.name=="/blocks.0/Add")
        self.model.graph.output.append(helper.make_tensor_value_info(add.output[0],TensorProto.FLOAT,[1,32,300]))
        with self.assertRaises(ValueError): fuse_student(self.model)


if __name__=="__main__": unittest.main()
