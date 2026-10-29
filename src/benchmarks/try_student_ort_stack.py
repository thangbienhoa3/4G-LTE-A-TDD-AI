"""Light ORT-only static/binding/thread screen for the optional-SRS flat student."""
from collections import Counter
from time import perf_counter_ns, sleep
import gc
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

from try_static_ort_stack import ROOT, freeze_shape, physical_nmse
from try_numpy_io_25rb import receiver_rows
from data.legacy_history_adapter import load_waveform_split, inspect_shard
from deployment.optional_srs_ort import BoundOptionalSrsWorkspace
from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO

DEST = ROOT / "artifacts/results/student_ort_stack"
SOURCE = ROOT / "artifacts/models/best_optional_student.onnx"
CONFIGS = [("dynamic_run", False, False, 1, False),
           ("dynamic_bound", False, True, 1, False),
           ("static_bound_t1", True, True, 1, False),
           ("static_bound_t2_off", True, True, 2, False),
           ("static_bound_t2_on", True, True, 2, True)]


def options(threads=1, spinning=False):
    """Native CPU kernels, ALL, sequential, bounded worker count."""
    value = ort.SessionOptions()
    value.intra_op_num_threads = threads
    value.inter_op_num_threads = 1
    value.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    value.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    value.add_session_config_entry("session.intra_op.allow_spinning", str(int(spinning)))
    value.add_session_config_entry("session.inter_op.allow_spinning", "0")
    value.log_severity_level = 3
    return value


def main():
    """Compare five configs with short bursts on eight real rows per SRS mode."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    original = onnx.load(SOURCE)
    onnx.save(freeze_shape(original), DEST / "student_static.onnx")
    shard = ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data = load_waveform_split([shard], "test", limit=8)
    info = inspect_shard(shard, "test")
    prepared, scales = {}, {}
    io = OptionalSrsNumpyIO()
    for mode, missing in (("with_srs", False), ("no_srs", True)):
        prepared[mode], scales[mode] = [], []
        for row in receiver_rows(data, info, missing):
            prepared[mode].append({n:a.copy() for n,a in io.prepare(*row).items()})
            scales[mode].append(io.scale.copy())
    target = data.target.numpy()
    amplitude = data.inputs.scale.numpy()*info["metadata"]["rms_scale"][:len(target),None,None,None].astype(np.float32)
    truth = (target[:,:,0]+1j*target[:,:,1])*amplitude
    report = {"model": str(SOURCE.relative_to(ROOT)), "source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "ort":ort.__version__, "provider":"CPUExecutionProvider", "shape":{"B":1,"R":1,"K":300},
              "protocol":"ORT only; 3 rotated rounds x 8 real rows/mode/config; 2 warmups; one live session; 0.5s rest after destroying each session; setup/packing/profiling excluded",
              "limitations":"Small previously examined subset; no stable p95, full-test or temperature claim",
              "custom_teacher_kernels":"Not applied: student uses rank-3 Conv1D, teacher DepthwiseW2/BlockedTail8 require rank-4 tensors",
              "timings":{}, "accuracy":{}}
    samples = {mode:{c[0]:[] for c in CONFIGS} for mode in prepared}
    rounds = {mode:{c[0]:[] for c in CONFIGS} for mode in prepared}
    saved = {}
    for index in range(3):
        for name, static, bound, threads, spin in CONFIGS[index:]+CONFIGS[:index]:
            opts=options(threads,spin)
            if index == 0 and name in ("dynamic_bound","static_bound_t1"):
                opts.optimized_model_filepath=str(DEST/f"{name}_all.onnx")
            session=ort.InferenceSession(str(DEST/"student_static.onnx" if static else SOURCE),opts,
                                         providers=["CPUExecutionProvider"])
            entry=BoundOptionalSrsWorkspace(session,1,300)
            for mode,feeds in prepared.items():
                for _ in range(2): session.run(None,feeds[0])
                values,actuals=[],[]
                for feed in feeds:
                    for key,array in feed.items(): np.copyto(entry.io.feed[key],array)
                    tick=perf_counter_ns()
                    if bound:
                        session.run_with_iobinding(entry.binding)
                        prediction=entry.io.output
                    else: prediction=session.run(None,entry.io.feed)[0]
                    values.append((perf_counter_ns()-tick)/1000)
                    if index == 0: actuals.append(prediction.copy())
                samples[mode][name].extend(values)
                rounds[mode][name].append(float(np.median(values)))
                if index == 0:
                    actual=np.concatenate(actuals)
                    saved[f"{mode}_{name}"]=actual
                    reference=saved[f"{mode}_dynamic_run"]
                    np.testing.assert_allclose(actual,reference,atol=1e-5,rtol=1e-4)
                    report["accuracy"].setdefault(mode,{})[name]={
                        "max_abs_drift":float(np.max(np.abs(actual-reference))),
                        "exact_output_parity":bool(np.array_equal(actual,reference)),
                        "mean_physical_nmse":physical_nmse(actual,scales[mode],truth)}
            del prediction,entry,session
            gc.collect()
            sleep(.5)
        print(f"Student light round {index+1}/3 complete",flush=True)
    for mode in prepared:
        report["timings"][mode]={name:{"p50_us":float(np.median(v)),"p95_us":float(np.percentile(v,95)),
                                              "round_p50_us":rounds[mode][name]} for name,v in samples[mode].items()}
        y=saved[f"{mode}_static_bound_t1"][:1]*scales[mode][0][...,None]
        physical=y[:,:,0]+1j*y[:,:,1]
        saved[f"{mode}_first_physical"]=physical
        report.setdefault("first5_physical_symbol0",{})[mode]=[[float(v.real),float(v.imag)] for v in physical[0,0,:5,0]]
    opts=options()
    opts.enable_profiling=True
    opts.profile_file_prefix=str(DEST/"student_profile")
    session=ort.InferenceSession(str(DEST/"student_static.onnx"),opts,providers=["CPUExecutionProvider"])
    session.run(None,prepared["with_srs"][0])
    profile=session.end_profiling()
    del session
    with open(profile,encoding="utf-8") as handle: events=json.load(handle)
    nodes=[e for e in events if e.get("cat")=="Node" and e["name"].endswith("_kernel_time")]
    report["profile"]={"path":profile,"execution_counts":dict(Counter(e["args"]["op_name"] for e in nodes)),
                       "top10_diagnostic_nodes":[{"name":e["name"],"op":e["args"]["op_name"],"duration_us":e["dur"]}
                                                 for e in sorted(nodes,key=lambda e:e["dur"],reverse=True)[:10]]}
    report["optimized_graphs"]={}
    for label in ("dynamic_bound","static_bound_t1"):
        graph=onnx.load(DEST/f"{label}_all.onnx")
        onnx.checker.check_model(graph)
        report["optimized_graphs"][label]={"nodes":len(graph.graph.node),
            "ops":dict(Counter(f"{n.domain}:{n.op_type}" for n in graph.graph.node))}
    report["decision"]="experimental_only_no_default_change"
    np.savez(DEST/"outputs.npz",**saved)
    (DEST/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("timings","profile","first5_physical_symbol0")},indent=2))


if __name__=="__main__": main()
