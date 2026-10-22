# Fixed 25-RB ORT stack: light screening

Run ` .venv/Scripts/python.exe src/benchmarks/try_static_ort_stack.py` from the
repository root. This creates separate artifacts in
`artifacts/results/static_ort_stack/`; existing source models/defaults remain
unchanged. The retained depthwise AVX2 source and existing depthwise/tail DLLs
are reused. No training, quantization, new dependency or DLL compilation.

## Configuration

Specialize B=1,R=1,K=300 with inputs dmrs [1,1,4,2,300], srs [1,1,5,300],
doppler [1,1], output [1,1,2,300,14]. Constant weights are checked byte-for-byte.
ORT ALL exports the static baseline, then four verified single-consumer
epilogues are replaced with the existing BlockedTail8 AVX2 kernel. Native ORT
NCHWc Conv and prepared weights are preserved. This is a separate fused
epilogue, not a new oneDNN Conv post-op; residual/output remain NCHW.

Six configurations isolate binding, fixed shape, fusion, threading and spinning.
All use CPUExecutionProvider, ORT ALL, sequential execution, inter-op=1 and
memory patterns enabled. Spinning uses session.intra_op.allow_spinning, not
OMP_WAIT_POLICY. Only one session exists during each timed block, including
the spinning configuration; it is destroyed before resting/changing config.

## Measured results

ORT call only, microseconds, p50 / p95:

| Configuration | With SRS | Without SRS |
|---|---:|---:|
| Dynamic depthwise, session.run, 1 thread | 936.20 / 968.63 | 925.60 / 975.10 |
| Dynamic depthwise, binding, 1 thread | 865.20 / 978.41 | 869.90 / 1239.66 |
| Static depthwise, binding, 1 thread | 960.55 / 1031.88 | 954.45 / 1062.25 |
| Static + four tails, binding, 1 thread | 887.05 / 1331.59 | 886.90 / 999.30 |
| Static + four tails, binding, 2 threads, spinning off | 917.55 / 1131.09 | 861.50 / 2960.48 |
| Static + four tails, binding, 2 threads, spinning on | 818.30 / 976.56 | 791.65 / 826.21 |

The combined spinning candidate reduced p50 by 5.42%/8.99% against the dynamic
bound baseline, or 12.59%/14.47% against dynamic session.run. Static shape alone
did not improve latency. Do not attribute the combined benefit to shape alone.
Keep candidates experimental: only 24 observations/config/mode were timed.

Three rotated rounds of eight previously examined real rows per SRS mode,
two warmups per mode, 500 ms rests between destroyed sessions. Packing, input
copy, output snapshots/restoration, session/binding setup and profiling are
excluded. Short bursts were used, not a sustained stress test; no temperature
measurement or stable p95/throughput/full-test accuracy claim is made.

## Output and profiling

All six variants matched the dynamic depthwise output exactly on eight real
rows per mode. Versus the original standard FP32 model, maximum normalized
output drift was 7.16e-7 (with SRS) / 6.56e-7 (without). Physical-output mean
NMSE was 0.02409250191 / 0.02722292741 versus original
0.02409250256 / 0.02722292850. Truth is converted to physical units for scoring
only, independently of input preparation. Outputs are saved in outputs.npz.

Separate one-call profiles confirmed:

| Operator | Static baseline | Four fused tails |
|---|---:|---:|
| Native Conv | 10 | 10 |
| DepthwiseW2 | 4 | 4 |
| BlockedTail8 | 0 | 4 |
| ReorderInput | 5 | 5 |
| ReorderOutput | 5 | 1 |
| Transpose | 2 | 2 |

The optimized static graph has 146 nodes, fused graph 134. Three Shape nodes
remain in both profiles. Profile durations are diagnostic, not unprofiled
latency. Producer/consumer names around every reorder/transpose/fused tail are
saved in report.json; raw profiles and optimized graphs are adjacent files.
The evidence does not establish that all-block fusion removes every layout
transition or eliminates OS/timing spikes. This CPU path uses native ORT/MLAS,
so ONEDNN_VERBOSE is not the applicable diagnostic here. Fixed public shapes
also do not prove all intermediate buffers were allocated once at session
creation; allocation counts were not measured.

## Loading the candidate

`static_depthwise.onnx` needs the existing depthwise DLL; `static_fused.onnx`
needs both depthwise.dll and tail.dll. Use compatible ORT and the verified
block-eight CPU layout; this offline optimized artifact is not a portable
standard-ONNX graph. Other SC counts should keep using the dynamic runner.

```python
import onnxruntime as ort
from deployment.optional_srs_ort import BoundOptionalSrsWorkspace

options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1
options.add_session_config_entry("session.intra_op.allow_spinning", "1")
options.add_session_config_entry("session.inter_op.allow_spinning", "0")
options.register_custom_ops_library("artifacts/results/depthwise_avx2/depthwise.dll")
options.register_custom_ops_library("artifacts/results/nchwc_tail/tail.dll")
session = ort.InferenceSession("artifacts/results/static_ort_stack/static_fused.onnx",
                               options, providers=["CPUExecutionProvider"])
entry = BoundOptionalSrsWorkspace(session, receivers=1, subcarriers=300)
entry.io.prepare(h_dmrs, noise_dmrs, h_srs, mask, noise_srs, doppler_hz)
normalized = entry.run()
channel = entry.io.restore()
```

Consume/copy aliased outputs before reuse. A workspace is synchronous, one
in-flight inference per worker. Spinning trades CPU resources for latency;
this small test is not authorization to change deployment defaults.

Two targeted tests passed (source/weight-preserving specialization and
physical-unit scoring), as did Python compilation and git whitespace checks.
