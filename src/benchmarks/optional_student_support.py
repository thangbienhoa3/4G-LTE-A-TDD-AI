"""Shared receiver reconstruction, physical scoring and ORT benchmark settings.

These helpers preserve the original 25-RB benchmark boundary and FP32 packing;
they do not load models, register custom kernels or run experiments on import.

receiver_rows expects audited FP32 legacy features [N,7,300,2], metadata RMS
scales and local SRS comb indices. It returns contiguous complex64 physical
DMRS [1,1,2,300] and SRS [1,1,300], FP32 masks, total complex noise variances
in physical units, and Doppler [1,1] in Hz. This helper is fixed to K=300.
physical_nmse scores normalized [N,R,2,K,14] predictions against physical
complex [N,R,K,14] targets using per-row scales [1,R,1,1] and a float64 mean
of per-sample linear error/power ratios, retaining the original 1e-12 floor.
"""
import numpy as np
import onnxruntime as ort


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


def physical_nmse(prediction, scales, truth):
    """Score normalized predictions only after restoring physical channel units."""
    value = prediction * np.concatenate(scales)[..., None]
    channel = (value[:,:,0] + 1j*value[:,:,1]).astype(np.complex128)
    truth = truth.astype(np.complex128)
    axes = tuple(range(1, truth.ndim))
    return float(np.mean(np.sum(np.abs(channel-truth)**2, axis=axes) /
                         np.maximum(np.sum(np.abs(truth)**2, axis=axes), 1e-12)))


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
