"""Small 2x2 screen: Python/C++ bound ORT, with/without student residual fusion."""
from collections import Counter
from pathlib import Path
from time import perf_counter_ns, sleep
import gc
import hashlib
import json
import struct
import subprocess

import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort
import torch

from try_student_ort_stack import ROOT, options
from try_static_ort_stack import freeze_shape, physical_nmse
from try_numpy_io_25rb import receiver_rows
from data.legacy_history_adapter import load_waveform_split, inspect_shard
from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO
from deployment.optional_srs_ort import BoundOptionalSrsWorkspace
from deployment.prepare_optional_student import fuse_student

DEST=ROOT/"artifacts/results/student_fusion_native"
DLL=DEST/"fusion.dll"
SOURCE=ROOT/"artifacts/models/best_optional_student.onnx"


def session_options(fused):
    """Identical single-thread CPU ALL sessions, with optional fusion library."""
    opts=options()
    if fused: opts.register_custom_ops_library(str(DLL))
    return opts


def verify_kernel():
    """Check batch/channel separation, short K and vector tails against NumPy."""
    rng=np.random.default_rng(23)
    cases=[]
    for n,c,k in ((1,1,1),(2,3,7),(2,3,8),(2,3,9),(1,32,300)):
        shapes={"a":[n,c,k],"b":[n,c,k],"g":[n,c,1],"t":[n,c,1]}
        graph=helper.make_graph([helper.make_node("ResidualFilm1D",list(shapes),["y"],domain="local.student")],
            "parity",[helper.make_tensor_value_info(name,TensorProto.FLOAT,shape) for name,shape in shapes.items()],
            [helper.make_tensor_value_info("y",TensorProto.FLOAT,[n,c,k])])
        model=helper.make_model(graph,opset_imports=[helper.make_opsetid("",17),helper.make_opsetid("local.student",1)])
        model.ir_version=9
        feed={name:rng.normal(size=shape).astype(np.float32) for name,shape in shapes.items()}
        session=ort.InferenceSession(model.SerializeToString(),session_options(True),providers=["CPUExecutionProvider"])
        actual=session.run(None,feed)[0]
        np.testing.assert_array_equal(actual,(feed["a"]+feed["b"])*feed["g"]+feed["t"])
        cases.append([n,c,k])
    return {"exact_fp32_cases":cases,"fma":False}


def main():
    """Run three short rotated rounds; no sustained CPU load or concurrent pools."""
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True,exist_ok=True)
    model=freeze_shape(onnx.load(SOURCE))
    onnx.save(model,DEST/"student_static.onnx")
    onnx.save(fuse_student(model),DEST/"student_fused.onnx")
    checks=verify_kernel()
    shard=ROOT/"artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data=load_waveform_split([shard],"test",limit=8); info=inspect_shard(shard,"test")
    feeds={}; scales={}; io=OptionalSrsNumpyIO()
    for mode,missing in (("with_srs",False),("no_srs",True)):
        feeds[mode]=[]; scales[mode]=[]
        for row in receiver_rows(data,info,missing):
            feeds[mode].append({name:a.copy() for name,a in io.prepare(*row).items()})
            scales[mode].append(io.scale.copy())
    target=data.target.numpy()
    amplitude=data.inputs.scale.numpy()*info["metadata"]["rms_scale"][:len(target),None,None,None].astype(np.float32)
    truth=(target[:,:,0]+1j*target[:,:,1])*amplitude
    with (DEST/"inputs.bin").open("wb") as handle:
        handle.write(struct.pack("<I",16))
        for mode in feeds:
            for feed in feeds[mode]:
                for name in ("dmrs","srs","doppler"): handle.write(feed[name].astype("<f4",copy=False).tobytes())
    configs=[("python_base",False,False),("python_fused",False,True),
             ("cpp_base",True,False),("cpp_fused",True,True)]
    samples={mode:{name:[] for name,_,_ in configs} for mode in feeds}
    rounds={mode:{name:[] for name,_,_ in configs} for mode in feeds}
    saved={}; accuracy={mode:{} for mode in feeds}
    runtime=Path(ort.__file__).parent/"capi/onnxruntime.dll"
    for index in range(3):
        for name,native,fused in configs[index:]+configs[:index]:
            path=DEST/("student_fused.onnx" if fused else "student_static.onnx")
            if native:
                subprocess.run([str(DEST/"native.exe"),str(runtime),str(path),str(DLL) if fused else "-",
                                str(DEST/"inputs.bin"),str(DEST/"native_outputs.bin"),str(DEST/"native_times.json")],
                               check=True,capture_output=True,text=True,timeout=30)
                values=json.loads((DEST/"native_times.json").read_text())
                predictions=np.fromfile(DEST/"native_outputs.bin",np.float32).reshape(16,1,2,300,14)
                results={mode:(values[i*8:(i+1)*8],predictions[i*8:(i+1)*8]) for i,mode in enumerate(feeds)}
            else:
                session=ort.InferenceSession(str(path),session_options(fused),providers=["CPUExecutionProvider"])
                entry=BoundOptionalSrsWorkspace(session,1,300)
                results={}
                for mode,rows in feeds.items():
                    values=[]; predictions=[]
                    for row,feed in enumerate(rows):
                        for key,a in feed.items(): np.copyto(entry.io.feed[key],a)
                        if row==0:
                            for _ in range(3): session.run_with_iobinding(entry.binding)
                        tick=perf_counter_ns()
                        session.run_with_iobinding(entry.binding)
                        values.append((perf_counter_ns()-tick)/1000)
                        predictions.append(entry.io.output.copy())
                    results[mode]=(values,np.concatenate(predictions))
                del entry,session
                gc.collect()
            for mode,(values,actual) in results.items():
                samples[mode][name].extend(values); rounds[mode][name].append(float(np.median(values)))
                if index==0:
                    saved[f"{mode}_{name}"]=actual.copy()
                    expected=saved[f"{mode}_python_base"]
                    np.testing.assert_array_equal(actual,expected)
                    accuracy[mode][name]={"exact_output_parity":True,"max_abs_drift":0.,
                                         "mean_physical_nmse":physical_nmse(actual,scales[mode],truth)}
            sleep(.5)
        print(f"Fusion/native light round {index+1}/3 complete",flush=True)
    # Separate profiled session, never mixed with the timings above.
    opts=session_options(True); opts.enable_profiling=True
    opts.profile_file_prefix=str(DEST/"fusion_profile")
    opts.optimized_model_filepath=str(DEST/"fused_all.onnx")
    session=ort.InferenceSession(str(DEST/"student_fused.onnx"),opts,providers=["CPUExecutionProvider"])
    session.run(None,feeds["with_srs"][0]); profile=Path(session.end_profiling())
    events=json.loads(profile.read_text(encoding="utf-8"))
    counts=Counter(e.get("args",{}).get("op_name") for e in events if e.get("cat")=="Node" and e["name"].endswith("_kernel_time"))
    assert counts["ResidualFilm1D"]==4
    report={"model":str(SOURCE.relative_to(ROOT)),"source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "ort":ort.__version__,"runtime_dll":str(runtime),"threads":1,"spinning":False,"checks":checks,
            "protocol":"Same static B1/R1/K300 model, ALL, CPU binding, same ORT DLL; 3 rotated rounds x 8 real rows/mode/config; 3 warmups/mode; one session alive; 0.5s rests",
            "timed_scope":"Python run_with_iobinding or C++ Session::Run(binding) only; setup, inputs/copies, snapshots, disk and restoration excluded",
            "limitations":"24 calls/config/mode, previously examined rows, small p95 sample, no thermal/full-test claim; native process differs from Python host",
            "accuracy":accuracy,"timings":{},"profile_counts":dict(counts),"profile":profile.name,
            "decision":"experimental_only_no_default_change"}
    for mode in feeds:
        report["timings"][mode]={name:{"p50_us":float(np.median(v)),"p95_us":float(np.percentile(v,95)),
                                              "round_p50_us":rounds[mode][name]} for name,v in samples[mode].items()}
        y=saved[f"{mode}_cpp_fused"][:1]*scales[mode][0][...,None]
        physical=y[:,:,0]+1j*y[:,:,1]; saved[f"{mode}_first_physical"]=physical
        report.setdefault("first5_physical_symbol0",{})[mode]=[[float(v.real),float(v.imag)] for v in physical[0,0,:5,0]]
    np.savez(DEST/"outputs.npz",**saved)
    (DEST/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report["timings"],indent=2))


if __name__=="__main__": main()
