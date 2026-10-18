"""Checked CPU ONNX Runtime bridge for the MATLAB LTE PUSCH benchmark.

Input flat order is MATLAB [pilot, subcarrier, feature]; its column-major
storage matches C-order [1, feature, subcarrier, pilot]. Output is flattened
C-order [1, real/imag, subcarrier, symbol]. No channel truth is accepted.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort


class PuschOnnxRuntime:
    def __init__(self, model_path: str, contract_path: str,
                 intra_threads: int = 1, inter_threads: int = 1):
        path = Path(model_path)
        self.contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
        self.model_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if self.model_sha256 != self.contract["model_sha256"]:
            raise ValueError("ONNX SHA-256 differs from the reviewed feature contract. "
                             "Export a new matching contract before benchmarking.")
        expected = ["h_ls_real", "h_ls_imag", "h_srs_real", "h_srs_imag",
                    "snr_norm", "doppler_norm", "srs_age_norm"]
        if self.contract["feature_names"] != expected:
            raise ValueError("This bridge supports only the reviewed seven-feature LTE contract.")
        if (self.contract["input_contract"] != "lte_h5_v2"
                or self.contract["output_denormalization"] != "multiply_by_ls_rms"
                or self.contract["pilot_symbols_zero_based"] != [3, 10]
                or self.contract["symbols"] != 14):
            raise ValueError("Unsupported tensor/normalization contract.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(intra_threads)
        options.inter_op_num_threads = int(inter_threads)
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(path), options,
                                           providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected exactly one input and one output.")
        self.input, self.output = inputs[0], outputs[0]
        for port, fixed in [(self.input, {1: 7, 3: 2}),
                            (self.output, {1: 2, 3: 14})]:
            if port.type != "tensor(float)" or len(port.shape) != 4:
                raise ValueError("Expected rank-four float32 ONNX tensors.")
            for axis, value in fixed.items():
                if port.shape[axis] != value:
                    raise ValueError(f"Unexpected {port.name} shape: {port.shape}")
            if isinstance(port.shape[0], int) and port.shape[0] != 1:
                raise ValueError("Model cannot run batch-one inference.")

    def infer_flat(self, flat_input, subcarriers: int):
        k = int(subcarriers)
        static_k = self.input.shape[2]
        if isinstance(static_k, int) and static_k != k:
            raise ValueError(f"Model accepts {static_k} carriers, requested {k}.")
        x = np.asarray(flat_input, dtype=np.float32).reshape(1, 7, k, 2)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite ONNX features.")
        out = self.session.run([self.output.name], {self.input.name: x})[0]
        if out.shape != (1, 2, k, 14) or not np.isfinite(out).all():
            raise ValueError(f"Invalid ONNX output: {out.shape}")
        return np.ascontiguousarray(out).ravel()

    def contract_json(self):
        return json.dumps(self.contract)


def benchmark_direct(mat_path: Path, output: Path, runs: int, warmup: int):
    """Measure real saved tensors in standalone Python, with no MATLAB IPC."""
    import csv
    import platform
    from scipy.io import loadmat

    root = Path(__file__).resolve().parents[2]
    runtime = PuschOnnxRuntime(
        str(root / "artifacts/models/openvino_comparison/best_student.onnx"),
        str(root / "configs/pusch_student_contract.json"))
    saved = loadmat(mat_path, variable_names=["directInputs"], simplify_cells=True)
    if "directInputs" not in saved or not isinstance(saved["directInputs"], dict) or not saved["directInputs"]:
        raise ValueError("MAT file has no directInputs; rerun benchmark_pusch_rb to capture real tensors.")
    inputs = saved["directInputs"]
    rows = []
    for key in sorted(inputs, key=lambda name: int(name[2:])):
        rb = int(key[2:])
        features = np.asarray(inputs[key], dtype=np.float32)
        if features.shape != (2, 12*rb, 7) or not np.isfinite(features).all():
            raise ValueError(f"Invalid saved MATLAB features at {rb} RB: {features.shape}")
        x = np.ascontiguousarray(features.transpose(2, 1, 0)[None])
        flat = features.ravel(order="F")
        feed = {runtime.input.name: x}
        outputs = [runtime.output.name]
        native = lambda: runtime.session.run(outputs, feed)[0]
        bridge = lambda: runtime.infer_flat(flat, 12*rb)
        np.testing.assert_array_equal(native().ravel(), bridge())
        for _ in range(warmup):
            native()
            bridge()
        native_times, bridge_times = np.empty(runs), np.empty(runs)
        for n in range(runs):
            # Rotate timing order to reduce systematic drift.
            order = ((native, native_times), (bridge, bridge_times))
            if n % 2:
                order = order[::-1]
            for function, durations in order:
                start = perf_counter_ns()
                result = function()
                durations[n] = (perf_counter_ns()-start)/1000
            if not np.isfinite(result).all():
                raise ValueError("Non-finite model output during direct timing")
        rows.append({"RB": rb, "Subcarriers": 12*rb, "Runs": runs, "Warmup": warmup,
                     "NativeMeanUs": float(native_times.mean()),
                     "NativeP50Us": float(np.percentile(native_times, 50)),
                     "NativeP95Us": float(np.percentile(native_times, 95)),
                     "NativeP99Us": float(np.percentile(native_times, 99)),
                     "PythonBridgeMeanUs": float(bridge_times.mean()),
                     "Provider": "CPUExecutionProvider", "Threads": 1,
                     "ModelSHA256": runtime.model_sha256, "Platform": platform.platform()})
        print(f"{rb} RB: ONNX session mean={native_times.mean():.1f} us, "
              f"p95={np.percentile(native_times,95):.1f} us", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Standalone ONNX timing using saved PUSCH tensors")
    parser.add_argument("--benchmark-mat", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 1:
        parser.error("runs and warmup must be positive")
    benchmark_direct(args.benchmark_mat, args.output, args.runs, args.warmup)
