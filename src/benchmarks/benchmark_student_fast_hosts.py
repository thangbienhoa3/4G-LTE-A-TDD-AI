"""Confirm the deployed runner and compare its Python/C++ hosts in short bursts."""
import json
from pathlib import Path
import struct
import subprocess
from time import perf_counter_ns, sleep

import numpy as np
import onnxruntime as ort
import torch

from benchmark_student_fast import DEST, LIBRARY, ROOT, SOURCE, real_inputs
from data.legacy_history_adapter import inspect_shard, load_waveform_split
from deployment.optional_srs_ort import OptionalSrsOrt
from benchmarks.optional_student_support import receiver_rows


def main():
    """Measure the actual selected workspace, end-to-end and native ORT-only."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    feeds, _, _ = real_inputs(16)
    shard = ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data = load_waveform_split([shard], "test", limit=16)
    info = inspect_shard(shard, "test")
    observations = {mode: receiver_rows(data, info, mode == "no_srs") for mode in feeds}
    runner = OptionalSrsOrt()
    entry = runner.workspace(1, 300)
    if runner.optimization_mode != "static_avx2_executor_bound":
        raise RuntimeError(f"Expected deployed executor, got {runner.optimization_mode}")
    samples = {mode: {"main_ort": [], "main_prepare_run_restore": [], "cpp_ort": []} for mode in feeds}
    expected = {mode: np.concatenate([runner.session.run(None, f)[0] for f in rows]) for mode, rows in feeds.items()}
    native = ROOT / "artifacts/results/student_fusion_native/native.exe"
    with (DEST / "host_inputs.bin").open("wb") as file:
        file.write(struct.pack("<I", sum(len(rows) for rows in feeds.values())))
        for rows in feeds.values():
            for feed in rows:
                for name in ("dmrs", "srs", "doppler"):
                    file.write(feed[name].astype("<f4", copy=False).tobytes())
    for round_id in range(3):
        for mode, rows in observations.items():
            for row in rows:
                entry.infer(*row)
                for _ in range(4):
                    tick = perf_counter_ns()
                    entry.run()
                    samples[mode]["main_ort"].append((perf_counter_ns()-tick)/1000)
                    tick = perf_counter_ns()
                    entry.infer(*row)
                    samples[mode]["main_prepare_run_restore"].append((perf_counter_ns()-tick)/1000)
            sleep(.2)
        if native.is_file():
            subprocess.run([str(native), str(Path(ort.__file__).parent / "capi/onnxruntime.dll"),
                str(DEST / "executor.onnx"), str(LIBRARY), str(DEST / "host_inputs.bin"),
                str(DEST / "host_outputs.bin"), str(DEST / "host_times.json")], check=True, capture_output=True, timeout=30)
            timings = json.loads((DEST / "host_times.json").read_text())
            actual = np.fromfile(DEST / "host_outputs.bin", np.float32).reshape(32,1,2,300,14)
            for index, mode in enumerate(feeds):
                np.testing.assert_array_equal(actual[index*16:(index+1)*16], expected[mode])
                samples[mode]["cpp_ort"].extend(timings[index*16:(index+1)*16])
        sleep(.3)
    report = {"route": runner.optimization_mode, "rounds": 3, "rows_per_mode": 16,
              "native_available": native.is_file(), "exact_native_output": native.is_file(),
              "limits": "Short previously examined subset; separate native processes cannot isolate language overhead; no stable p95/thermal claim",
              "results": {mode: {name: {"p50_us": float(np.median(values)),
                  "p95_us": float(np.percentile(values,95)), "raw_us": values}
                  for name, values in paths.items() if values} for mode, paths in samples.items()}}
    (DEST / "hosts.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for mode, paths in report["results"].items():
        print(mode, {name: (round(v["p50_us"],2), round(v["p95_us"],2)) for name,v in paths.items()})


if __name__ == "__main__":
    main()
