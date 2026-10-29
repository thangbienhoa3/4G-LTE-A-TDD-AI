"""Paired FP32 student ablations on real observations, without training.

Timing excludes packing, restoration, snapshots and setup. Test rows have been
examined in earlier sessions: this is regression evidence, not a blind test.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import sys
from time import perf_counter_ns, sleep

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import onnx
import onnxruntime as ort
import torch

from data.legacy_history_adapter import inspect_shard, load_waveform_split
from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO
from deployment.optional_srs_ort import BoundOptionalSrsWorkspace
from deployment.prepare_optional_student import freeze_shape, fuse_student
from deployment.student_fast_graph import fast_student_graph
from try_numpy_io_25rb import receiver_rows
from try_static_ort_stack import physical_nmse
from try_student_ort_stack import options

DEST = ROOT / "artifacts/results/student_fast"
SOURCE = ROOT / "artifacts/models/best_optional_student.onnx"
LIBRARY = ROOT / "build/student_fast/fast.dll"
CONFIGS = {
    "film": {"features": False, "output": False},
    "features": {"output": False},
    "output": {"features": False},
    "boundaries": {},
    "project": {"project": True},
    "depthwise": {"depthwise": True},
    "depthwise_project": {"depthwise": True, "project": True},
    "pointwise": {"pointwise": True},
    "all_custom_conv": {"pointwise": True, "depthwise": True},
    "executor": {"executor": True},
    "core": {"core": True},
    "rank4": {"rank4": True},
    "gemm_executor": {"executor": True, "gemm": True},
    "executor_t2": {"executor": True, "threads": 2},
    "executor_t3": {"executor": True, "threads": 3},
}


def session(path, library, threads=1):
    """Use the same CPU FP32, one-thread, spinning-off runtime for every route."""
    opts = options(threads=threads)
    opts.register_custom_ops_library(str(library))
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def real_inputs(limit):
    """Load real 25-RB receiver observations and physical targets once."""
    shard = ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data = load_waveform_split([shard], "test", limit=limit)
    info = inspect_shard(shard, "test")
    io = OptionalSrsNumpyIO()
    feeds, scales = {}, {}
    for mode, missing in (("with_srs", False), ("no_srs", True)):
        feeds[mode], scales[mode] = [], []
        for row in receiver_rows(data, info, missing):
            feeds[mode].append({name: a.copy() for name, a in io.prepare(*row).items()})
            scales[mode].append(io.scale.copy())
    target = data.target.numpy()
    amplitude = data.inputs.scale.numpy() * info["metadata"]["rms_scale"][:len(target), None, None, None].astype(np.float32)
    truth = (target[:, :, 0] + 1j * target[:, :, 1]) * amplitude
    return feeds, scales, truth


def main():
    """Save artifacts, exact parity, physical NMSE and rotated raw timings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--only", nargs="*", choices=list(CONFIGS))
    parser.add_argument("--report-name", default="report.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    model = onnx.load(SOURCE)
    onnx.save(fuse_student(freeze_shape(model)), DEST / "baseline.onnx")
    configs = {name: kw for name, kw in CONFIGS.items() if args.only is None or name in args.only}
    for name, kw in configs.items():
        onnx.save(fast_student_graph(model, **{k: v for k, v in kw.items() if k != "threads"}), DEST / f"{name}.onnx")
    feeds, scales, truth = real_inputs(args.rows)
    names = ["baseline", *configs]
    results = {name: {mode: {"raw_us": [], "round_p50_us": []} for mode in feeds} for name in names}
    expected = {}
    report = {
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "library_sha256": hashlib.sha256(LIBRARY.read_bytes()).hexdigest(),
        "ort": ort.__version__, "precision": "FP32", "threads": 1,
        "rows_per_mode": len(truth), "rounds": args.rounds, "repeats": args.repeats,
        "scope": "ORT-only; no preparation/restoration/setup/copies; real previously examined test rows",
        "results": results,
        "configurations": {"baseline": {"static_residual_avx2": True}, **configs},
    }
    for round_id in range(args.rounds):
        order = names[round_id % len(names):] + names[:round_id % len(names)]
        if round_id == 0:
            order = names
        for name in order:
            library = ROOT / "artifacts/models/student_cpu/fusion.dll" if name == "baseline" else LIBRARY
            sess = session(DEST / f"{name}.onnx", library, threads=configs.get(name, {}).get("threads", 1))
            entry = BoundOptionalSrsWorkspace(sess, 1, 300)
            for mode, rows in feeds.items():
                times, outputs = [], []
                for feed in rows:
                    for key, array in feed.items():
                        np.copyto(entry.io.feed[key], array)
                    for _ in range(3):
                        sess.run_with_iobinding(entry.binding)
                    for _ in range(args.repeats):
                        tick = perf_counter_ns()
                        sess.run_with_iobinding(entry.binding)
                        times.append((perf_counter_ns() - tick) / 1000)
                    if round_id == 0:
                        outputs.append(entry.io.output.copy())
                result = results[name][mode]
                result["raw_us"].extend(times)
                result["round_p50_us"].append(float(np.median(times)))
                if round_id == 0:
                    actual = np.concatenate(outputs)
                    if name == "baseline":
                        expected[mode] = actual
                    result["exact_output_parity"] = bool(np.array_equal(actual, expected[mode]))
                    result["max_abs_drift"] = float(np.max(np.abs(actual - expected[mode])))
                    result["mean_physical_nmse"] = physical_nmse(actual, scales[mode], truth)
            del entry, sess
            gc.collect()
            sleep(.15)
        print(f"Round {round_id + 1}/{args.rounds}", flush=True)
    for name in names:
        for mode, result in results[name].items():
            result["p50_us"] = float(np.median(result["raw_us"]))
            result["p95_us"] = float(np.percentile(result["raw_us"], 95))
        print(name, [(m, round(v["p50_us"], 2), v["exact_output_parity"], v["max_abs_drift"]) for m, v in results[name].items()], flush=True)
    (DEST / args.report_name).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
