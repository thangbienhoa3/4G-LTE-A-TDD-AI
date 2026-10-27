"""Prepare the flat 32x4 student CPU deployment bundle without changing weights.

Run with PYTHONPATH=src: python -m deployment.prepare_optional_student --library PATH.
The library must be built from student_residual_film.cpp for the target runtime.
"""
from collections import Counter
from pathlib import Path
import argparse
import copy
import hashlib
import json
import shutil
import ctypes
import platform

import onnx
from onnx import helper
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]


def verify_fast_bundle(source, model, library):
    """Gate CPU-specific FP32 arithmetic against the original dynamic model.

This tests output parity on synthetic physical observations, not NMSE accuracy.
Full real-data regression is recorded separately by verify_student_fast.py.
"""
    import numpy as np
    from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO

    native = ctypes.CDLL(str(library.resolve()))
    if not native.StudentFastSupported():
        raise ValueError("Fast student requires OS-enabled AVX2 and FMA")
    def options():
        value = ort.SessionOptions()
        value.intra_op_num_threads = value.inter_op_num_threads = 1
        value.add_session_config_entry("session.intra_op.allow_spinning", "0")
        value.add_session_config_entry("session.inter_op.allow_spinning", "0")
        return value
    baseline = ort.InferenceSession(str(source), options(), providers=["CPUExecutionProvider"])
    fast_options = options()
    fast_options.register_custom_ops_library(str(library))
    candidate = ort.InferenceSession(str(model), fast_options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(6201)
    io = OptionalSrsNumpyIO()
    for index in range(64):
        amplitude = np.float32(10. ** ((index % 9 - 4) / 2))
        dmrs = ((rng.normal(size=(1,1,2,300)) + 1j*rng.normal(size=(1,1,2,300))) * amplitude).astype(np.complex64)
        srs = ((rng.normal(size=(1,1,300)) + 1j*rng.normal(size=(1,1,300))) * amplitude).astype(np.complex64)
        mask = rng.integers(0, 2, (1,1,300)).astype(np.float32)
        if index % 3 == 0:
            mask.fill(0)
        elif index % 3 == 1:
            mask.fill(1)
        noise = np.float32((index % 4) * .01) * amplitude**2
        feed = io.prepare(dmrs, noise, srs, mask, noise, np.array([[index % 5 * 75]], np.float32))
        np.testing.assert_array_equal(candidate.run(None, feed)[0], baseline.run(None, feed)[0],
                                      err_msg=f"Fast deployment parity case {index}")
    return {"cpu_signature": native.StudentFastCpuSignature(),
            "cpu": platform.processor(), "machine": platform.machine(),
            "ort_build_sha256": hashlib.sha256(ort.get_build_info().encode()).hexdigest(),
            "exact_synthetic_cases": 64}


def sha256(path):
    """Hash a model or native library to bind the bundle to its source."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_shape(model):
    """Copy the model and specialize only B=1,R=1,K=300 public dimensions."""
    result = copy.deepcopy(model)
    shapes = {"dmrs": [1,1,4,2,300], "srs": [1,1,5,300], "doppler": [1,1]}
    for value in result.graph.input:
        shape = value.type.tensor_type.shape
        del shape.dim[:]
        for size in shapes[value.name]:
            shape.dim.add().dim_value = size
    for value in result.graph.output:
        shape = value.type.tensor_type.shape
        del shape.dim[:]
        for size in (1,1,2,300,14):
            shape.dim.add().dim_value = size
    # Old intermediate annotations may refer to symbolic public dimensions.
    # Let the consuming runtime resolve them using the specialized inputs.
    del result.graph.value_info[:]
    assert [v.SerializeToString() for v in result.graph.initializer] == [
        v.SerializeToString() for v in model.graph.initializer]
    onnx.checker.check_model(result)
    return result


def fuse_student(model):
    """Replace four single-consumer Add/Mul/Add chains, preserving operand order."""
    names={n.name:n for n in model.graph.node}
    uses=Counter(x for n in model.graph.node for x in n.input)
    uses.update(v.name for v in model.graph.output)
    removed=set(); replacements={}
    for block in range(4):
        add=names[f"/blocks.{block}/Add"]
        mul=names[f"/Mul_{4+block}"]
        end=names[f"/Add_{3+2*block}"]
        if (add.op_type,mul.op_type,end.op_type)!=("Add","Mul","Add"):
            raise ValueError("Expected residual Add/Mul/Add chain")
        if not (mul.input[0]==add.output[0] and end.input[0]==mul.output[0]):
            raise ValueError("Unexpected residual operand order")
        if not uses[add.output[0]]==uses[mul.output[0]]==1:
            raise ValueError("Shared or exposed residual intermediate")
        removed.update((add.name,mul.name,end.name))
        replacements[end.name]=helper.make_node("ResidualFilm1D",[*add.input,mul.input[1],end.input[1]],
                                                list(end.output),name=f"StudentResidualFilm_{block}",domain="local.student")
    result=copy.deepcopy(model)
    nodes=[replacements.get(n.name,n) for n in result.graph.node if n.name not in removed or n.name in replacements]
    del result.graph.node[:]; result.graph.node.extend(nodes)
    result.opset_import.append(helper.make_opsetid("local.student",1))
    assert [t.SerializeToString() for t in result.graph.initializer]==[t.SerializeToString() for t in model.graph.initializer]
    assert [n.SerializeToString() for n in result.graph.node if n.op_type=="Conv"]==[n.SerializeToString() for n in model.graph.node if n.op_type=="Conv"]
    onnx.checker.check_model(result)
    return result


def main():
    """Create static/AVX2 artifacts and gate an optional CPU-specific executor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/models/best_optional_student.onnx")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/models/student_cpu")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--fast-library", type=Path, help="Optional verified AVX2/FMA executor")
    args = parser.parse_args()
    model = freeze_shape(onnx.load(args.source))
    fused = fuse_student(model)
    args.output.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output / "static.onnx")
    onnx.save(fused, args.output / "fused.onnx")
    shutil.copy2(args.library, args.output / "fusion.dll")
    manifest = {"source_sha256": sha256(args.source), "ort_version": ort.__version__,
                "shape": [1, 1, 300],
                "files": {name: sha256(args.output / name)
                          for name in ("static.onnx", "fused.onnx", "fusion.dll")}}
    if args.fast_library is not None:
        from deployment.student_fast_graph import fast_student_graph
        onnx.save(fast_student_graph(onnx.load(args.source), executor=True), args.output / "fast.onnx")
        shutil.copy2(args.fast_library, args.output / "fast.dll")
        verified = verify_fast_bundle(args.source, args.output / "fast.onnx", args.output / "fast.dll")
        manifest["fast"] = {**verified, "files": {name: sha256(args.output / name)
                                                  for name in ("fast.onnx", "fast.dll")}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
