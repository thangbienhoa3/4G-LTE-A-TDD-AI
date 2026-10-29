"""Bounded 25-RB receiver-input benchmark; same observations/model for all paths."""
from pathlib import Path
from time import perf_counter, perf_counter_ns, sleep
import hashlib
import json
import sys

import numpy as np
import onnxruntime as ort
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from data.legacy_history_adapter import load_waveform_split,inspect_shard
from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO
from estimation.srs_history import pack_observations


def receiver_rows(data,info,missing):
    """Reconstruct physical observations once, outside measured receiver packing.

    Only measured comb SRS enters each row; neither truth nor interpolated REs
    enter the packer. The audited adapter has already checked source lineage.
    """
    result=[]
    for i,x in enumerate(data.legacy.numpy()):
        rms=np.float32(info["metadata"]["rms_scale"][i])
        # Receiver boundary is canonical [1,R,2,K], with SC contiguous.
        # Transposing the HDF5 pilot-last source alone leaves a strided view.
        h=np.ascontiguousarray((x[0]+1j*x[1]).T[None,None]*rms,dtype=np.complex64)
        srs=np.zeros((1,1,300),np.complex64)
        mask=np.zeros((1,1,300),np.float32)
        if not missing:
            comb=info["local_comb"]
            srs[0,0,comb]=(x[2,comb,0]+1j*x[3,comb,0])*rms
            mask[0,0,comb]=1
        noise=np.float32(info["metadata"]["noise_variance_scaled"][i])*rms*rms
        result.append((h,noise,srs,mask,noise,
                       np.array([[info["metadata"]["doppler_hz"][i]]],np.float32)))
    return result


def main():
    """Compare packing, inference, restoration and total latency with bounded calls."""
    started=perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder=ROOT/"artifacts/results/numpy_io_25rb"
    folder.mkdir(parents=True,exist_ok=True)
    model=ROOT/"artifacts/models/best_optional_srs.onnx"
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry("session.intra_op.allow_spinning","0")
    opts.add_session_config_entry("session.inter_op.allow_spinning","0")
    runtime=ort.InferenceSession(str(model),opts,providers=["CPUExecutionProvider"])
    regular=OptionalSrsNumpyIO()
    bound=OptionalSrsNumpyIO()
    output_name=runtime.get_outputs()[0].name
    binding=runtime.io_binding()
    for name,array in bound.feed.items(): binding.bind_cpu_input(name,array)
    bound_output=ort.OrtValue.ortvalue_from_numpy(bound.output,"cpu",0)
    binding.bind_ortvalue_output(output_name,bound_output)
    before_pointers={name:array.ctypes.data for name,array in bound.feed.items()}
    before_pointers.update(output=bound.output.ctypes.data,channel=bound.channel.ctypes.data)
    path=ROOT/"artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    info=inspect_shard(path,"test")
    if info["width"]!=300: raise ValueError("This benchmark requires exactly 25 RB")
    data=load_waveform_split([path],"test",limit=32)
    names=("reference_pack","numpy_reuse","numpy_bound")
    report={"rb":25,"K":300,"receivers":1,"threads":1,"spinning":False,
        "model_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),"ort_version":ort.__version__,
        "test_rows":32,"modes":{},
        "baseline":"Same physical complex64 observations into pack_observations; includes Torch conversion/input validation but no repeated HDF5 feature audits",
        "timing":"5 warmups; 5 rounds x 16 calls/path/mode, rotating order. CPU input preparation, ORT call, physical output restoration all timed.",
        "exclusions":"Disk, waveform generation, physical observation reconstruction, session/binding setup, receiver LS/noise/Doppler estimation, decoder and energy",
        "buffer_semantics":"Returned arrays alias workspace; only one in-flight PUSCH per workspace; consumers must finish before reuse"}

    def run(name,args):
        tick=perf_counter_ns()
        if name=="reference_pack":
            packed=pack_observations(*args)
            inputs=dict(zip(("dmrs","srs","doppler"),(t.numpy() for t in packed.model_args())))
        else:
            io=regular if name=="numpy_reuse" else bound
            inputs=io.prepare(*args)
        prepared=perf_counter_ns()
        if name=="numpy_bound":
            runtime.run_with_iobinding(binding)
            prediction=bound.output
        else:
            prediction=runtime.run([output_name],inputs)[0]
        inferred=perf_counter_ns()
        if name=="reference_pack":
            if not np.isfinite(prediction).all(): raise ValueError("Non-finite output")
            physical=prediction*packed.scale.numpy()[...,None]
            channel=physical[:,:,0]+1j*physical[:,:,1]
            if not np.isfinite(channel).all(): raise ValueError("Non-finite physical channel")
        else:
            channel=io.restore(prediction)
        restored=perf_counter_ns()
        times={"prepare_us":(prepared-tick)/1e3,"ort_us":(inferred-prepared)/1e3,
               "restore_us":(restored-inferred)/1e3,"total_us":(restored-tick)/1e3}
        return channel,times,prediction

    saved={}
    for missing in (False,True):
        mode="no_srs" if missing else "with_srs"
        rows=receiver_rows(data,info,missing)
        max_input_drift=0.0
        for args in rows:
            reference=pack_observations(*args)
            inputs=regular.prepare(*args)
            for name,tensor in zip(("dmrs","srs","doppler"),reference.model_args()):
                np.testing.assert_array_equal(inputs[name],tensor.numpy())
                max_input_drift=max(max_input_drift,float(np.max(np.abs(inputs[name]-tensor.numpy()))))
            np.testing.assert_array_equal(regular.scale,reference.scale.numpy())
        # Convert truth to the same physical amplitude units, only for scoring.
        target_norm=data.target.numpy()
        amplitude=data.inputs.scale.numpy()*info["metadata"]["rms_scale"][:32,None,None,None].astype(np.float32)
        truth=(target_norm[:,:,0]+1j*target_norm[:,:,1])*amplitude
        predictions={}
        normalized={}
        errors={}
        for name in names:
            physical_rows=[]
            normalized_rows=[]
            for args in rows:
                channel,_,prediction=run(name,args)
                # Snapshot reusable buffers outside timers to preserve test evidence.
                physical_rows.append(channel.copy())
                normalized_rows.append(prediction.copy())
            predictions[name]=np.concatenate(physical_rows)
            normalized[name]=np.concatenate(normalized_rows)
            difference=predictions[name].astype(np.complex128)-truth.astype(np.complex128)
            axes=tuple(range(1,truth.ndim))
            errors[name]=float(np.mean(np.square(np.abs(difference)).sum(axis=axes)/
                np.maximum(np.square(np.abs(truth.astype(np.complex128))).sum(axis=axes),1e-12)))
        for name in names:
            np.testing.assert_array_equal(predictions[name],predictions["reference_pack"])
            np.testing.assert_array_equal(normalized[name],normalized["reference_pack"])
            saved[f"{mode}_{name}_physical"]=predictions[name]
            saved[f"{mode}_{name}_normalized"]=normalized[name]
        measurements={name:[] for name in names}
        rounds={name:[] for name in names}
        for name in names:
            for args in rows[:5]: run(name,args)
        for r in range(5):
            for name in names[r%3:]+names[:r%3]:
                batch=[run(name,args)[1] for args in rows[:16]]
                measurements[name].extend(batch)
                rounds[name].append(float(np.median([t["total_us"] for t in batch])))
                sleep(.005)
        latency={}
        for name,values in measurements.items():
            latency[name]={key:{"p50":float(np.median([v[key] for v in values])),
                                "p95":float(np.percentile([v[key] for v in values],95))}
                           for key in ("prepare_us","ort_us","restore_us","total_us")}
            latency[name]["total_round_p50_us"]=rounds[name]
        report["modes"][mode]={"input_max_abs_drift":max_input_drift,"exact_output_parity":True,
            "mean_nmse":errors,"latency":latency,
            "total_speedup_vs_reference":{n:latency["reference_pack"]["total_us"]["p50"]/latency[n]["total_us"]["p50"] for n in names[1:]},
            "first5_physical_channel_symbol0_re_im":[[float(v.real),float(v.imag)] for v in predictions["numpy_bound"][0,0,:5,0]]}
        print(mode,json.dumps(report["modes"][mode]),flush=True)
    after_pointers={name:array.ctypes.data for name,array in bound.feed.items()}
    after_pointers.update(output=bound.output.ctypes.data,channel=bound.channel.ctypes.data)
    assert before_pointers==after_pointers
    assert bound_output.data_ptr()==bound.output.ctypes.data
    report["buffer_addresses_unchanged"]=True
    report["bound_output_uses_owned_buffer"]=True
    report["owned_workspace_bytes_per_instance"]=sum(v.nbytes for v in vars(bound).values() if isinstance(v,np.ndarray))
    report["wall_seconds"]=perf_counter()-started
    report["limitations"]="Small previously examined 25-RB test subset; allocation/Rx fixed for this run; buffer reuse reduces allocation but does not eliminate small NumPy validation/broadcast temporaries. No custom Conv or graph changes."
    np.savez(folder/"outputs.npz",**saved)
    (folder/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("Wall seconds",report["wall_seconds"],"buffer addresses stable",report["buffer_addresses_unchanged"],flush=True)


if __name__=="__main__":
    main()
