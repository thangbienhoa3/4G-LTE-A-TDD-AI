"""Compare retained AVX2 pipeline thread counts and spinning settings.

Only one session is alive during timing, so an idle spinning session cannot
consume CPU while another configuration is measured. Setup is excluded.
"""
from time import perf_counter_ns, process_time_ns
import argparse
import gc
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

import try_depthwise_avx2 as bench
from try_onnx_simplifier import Pipeline
from try_numpy_io_25rb import receiver_rows
from data.legacy_history_adapter import load_waveform_split, inspect_shard

DEST = bench.ROOT / "artifacts/results/two_thread_spinning"
CONFIGS = [("t1_off", 1, False), ("t2_off", 2, False), ("t2_on", 2, True)]


def main():
    """Use nine balanced-order rounds and validate all physical outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="run1")
    args = parser.parse_args()
    if not args.run_id.isalnum():
        parser.error("run-id must be alphanumeric")
    configs = CONFIGS
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    source = bench.ROOT / "artifacts/results/depthwise_avx2/candidate_depthwise.onnx"
    model = onnx.load(source)
    shard = bench.ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"
    data = load_waveform_split([shard], "test", limit=32)
    info = inspect_shard(shard, "test")
    rows = {mode: receiver_rows(data, info, missing)
            for mode, missing in (("with_srs", False), ("no_srs", True))}
    samples = {m: {n: [] for n, _, _ in configs} for m in rows}
    rounds = {m: {n: [] for n, _, _ in configs} for m in rows}
    cpu_ratios = {m: {n: [] for n, _, _ in configs} for m in rows}
    references, drifts = {}, {m: {} for m in rows}
    for index in range(9):
        order = configs[index % len(configs):] + configs[:index % len(configs)]
        for name, threads, spinning in order:
            opts = bench.options(True)
            opts.log_severity_level = 3
            opts.intra_op_num_threads = threads
            opts.add_session_config_entry("session.intra_op.allow_spinning", str(int(spinning)))
            pipe = Pipeline(model, True, opts)
            for mode in list(rows)[::1 if index % 2 == 0 else -1]:
                inputs = rows[mode]
                if index == 0:
                    values = np.concatenate([pipe.run(row).copy() for row in inputs])
                    if name == "t1_off":
                        references[mode] = values
                    np.testing.assert_allclose(values, references[mode], atol=1e-5, rtol=1e-4)
                    drifts[mode][name] = float(np.max(np.abs(values - references[mode])))
                for row in inputs[:10]:
                    pipe.run(row)
                values = []
                cpu_start, wall_start = process_time_ns(), perf_counter_ns()
                for row in inputs:
                    start = perf_counter_ns()
                    pipe.run(row)
                    values.append((perf_counter_ns() - start) / 1e3)
                wall_elapsed = perf_counter_ns() - wall_start
                cpu_ratios[mode][name].append((process_time_ns() - cpu_start) / wall_elapsed)
                samples[mode][name].extend(values)
                rounds[mode][name].append(float(np.median(values)))
            # Pipeline holds both session and binding; destroy both before the next pool.
            del pipe
            gc.collect()
        print(f"Round {index + 1}/9 complete", flush=True)
    report = {"ort_version": ort.__version__,
        "source": str(source.relative_to(bench.ROOT)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "protocol": "ORT ALL, sequential graph, inter-op=1; only intra-op changes; 9 rotating rounds x 32 rows per mode; 10 warmups per block; one session alive; setup excluded; NumPy reuse and CPU I/O binding",
        "limitations": "Warm 25-RB first-shard screen, not full/blind test. CPU/wall ratio is approximate process CPU consumption during measured blocks, not system utilization or energy. No request-arrival gaps simulated. Receiver estimation, disk and decoding excluded.",
        "modes": {}}
    for mode in rows:
        result = {}
        base = float(np.median(samples[mode]["t1_off"]))
        for name, threads, spinning in configs:
            result[name] = {"threads": threads, "spinning": spinning,
                "p50_us": float(np.median(samples[mode][name])),
                "p95_us": float(np.percentile(samples[mode][name], 95)),
                "reduction_vs_t1_percent": 100 * (1 - np.median(samples[mode][name]) / base),
                "round_p50_us": rounds[mode][name],
                "wins_vs_t1": sum(a < b for a, b in zip(rounds[mode][name], rounds[mode]["t1_off"])),
                "median_process_cpu_per_wall": float(np.median(cpu_ratios[mode][name])),
                "max_abs_physical_output_drift": drifts[mode][name]}
        report["modes"][mode] = result
    (DEST / f"{args.run_id}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["modes"], indent=2))


if __name__ == "__main__":
    main()
