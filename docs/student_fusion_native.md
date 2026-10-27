# Student residual/FiLM AVX2 and native C++ ORT

Update 22/10/2026: static + AVX2 fusion now route automatically through the main
runner after bundle preparation. See [main CPU flow](optional_student_cpu.md).
The default-unchanged statements below describe the historical screening run.

Source: best_optional_student.onnx (flat 32x4), specialized to B=1,R=1,K=300.
No training, precision change or source model/default replacement.

## Implementation

Four student Add -> Mul -> Add chains become four ResidualFilm1D operators:
`((a + b) * gain) + beta`, with a/b FP32 [N,C,K] and gain/beta [N,C,1].
AVX2 handles eight K positions per iteration; scalar cleanup supports tails.
The original operand order is retained; no FMA/fast-math. The rewrite rejects
shared or publicly exposed intermediates and preserves Conv and initializer
bytes. ORT's eight Conv/activation fusions and six plain Conv remain native.
Optimized node count decreases from 94 to 86.

The standalone native.exe dynamically loads the exact same installed ORT DLL
as Python, initializes API20 and uses Session::Run with bound resident CPU
tensors. Both paths use ALL, sequential execution, intra/inter=1, spinning off,
preallocated inputs/output and three warmups per SRS mode. C++ RunOptions is
reused; Python uses run_with_iobinding. There is no inference-time Python/C++
bridge in the native executable. Custom DLL registration is outside timers.

## Reproduction

From repository root:

```powershell
.\src\benchmarks\build_student_fusion_native.cmd
.venv/Scripts/python.exe src/benchmarks/try_student_fusion_native.py
$env:PYTHONPATH='src'
.venv/Scripts/python.exe -m unittest discover -s tests -p test_student_residual_fusion.py -v
```

Reuses the installed VS18 compiler, project ORT API20 headers, existing Python
dependencies and runtime. No package installation. Source `student_ort_native.cpp` documents
the bounded binary interchange format. Model/data loading, process startup,
input row copies, output snapshots, disk and physical restoration are outside
all Run timers. Only one session exists in the measured configuration; short
bursts are separated by 500 ms rests after releasing sessions/processes.

Three rotated rounds, eight real previously examined rows per SRS mode:
24 timed calls/config/mode. Raw samples are short and p95 is uncertain; no
temperature, stable throughput or full/blind accuracy claim is made. Native
and Python use separate processes, so process/environment differences remain;
the observed difference cannot isolate Python overhead by subtraction.

## Results

ORT-only microseconds, p50 / p95:

| Configuration | With SRS | Without SRS |
|---|---:|---:|
| Python static/bound baseline | 358.20 / 411.19 | 358.85 / 365.71 |
| Python + residual fusion | 333.65 / 354.19 | 339.55 / 352.55 |
| C++ static/bound baseline | 372.05 / 381.73 | 377.40 / 466.76 |
| C++ + residual fusion | 341.10 / 344.94 | 340.95 / 370.37 |

Fusion reduced Python median by 6.85%/5.38%, and C++ median by 8.32%/9.66%.
Fusion won all three paired round medians within each host in both modes.
C++ did not improve median over Python in this screen. Retain Python+fusion
as an experimental candidate; native migration is not justified by this run.
No deployment default changed. Do not combine percentages from earlier runs.

## Correctness/output

Five isolated exact FP32 kernel cases passed: (N,C,K)=(1,1,1),(2,3,7),
(2,3,8),(2,3,9),(1,32,300). Three graph tests passed: unchanged source and
constants, four fusions/eight fewer nodes, and rejection of shared/exposed
intermediates. C++ executable and DLL compiled successfully. Python compile,
ONNX checks and git whitespace checks passed.

All four variants matched original static student output exactly on all eight
rows in both SRS modes, including the native binary outputs. Physical NMSE is
unchanged: 0.022999233641636564 / 0.026128204810152662. Physical truth is used
only for scoring. A separate profile confirmed four ResidualFilm1D, eight
FusedConv and six Conv calls; profiling was disabled during all timing runs.

First three physical outputs at symbol zero, with SRS:

```text
0.67974234 + 0.38551801j
0.54713094 + 0.35921457j
0.56905967 + 0.29099330j
```

Outputs in artifacts/results/student_fusion_native/: student_static.onnx,
student_fused.onnx, fusion.dll, native.exe, fused_all.onnx, report.json,
outputs.npz, inputs.bin, native_outputs.bin, native_times.json and raw profile.
The native scratch files contain the last native configuration; report.json
and outputs.npz preserve all configurations. The fused model needs fusion.dll
and an AVX2 CPU; fused_all.onnx is runtime/target-specific.

## Python use

```python
from deployment.optional_srs_ort import OptionalSrsOrt

runner = OptionalSrsOrt(
    "artifacts/results/student_fusion_native/student_fused.onnx",
    custom_op_libraries=["artifacts/results/student_fusion_native/fusion.dll"],
)
entry = runner.workspace(receivers=1, subcarriers=300)
entry.io.prepare(h_dmrs, noise_dmrs, h_srs, mask, noise_srs, doppler_hz)
normalized = entry.run()
channel = entry.io.restore()
```

Keep bound arrays unchanged, consume/copy aliased outputs before reuse and
use one runner per concurrent worker. Other K/R values require the original
dynamic student or a separately validated specialized artifact.
