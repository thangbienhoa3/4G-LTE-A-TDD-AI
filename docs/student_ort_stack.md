# Optional-SRS student: light ORT-only screening

Update 22/10/2026: static + AVX2 fusion now route automatically through the main
runner after bundle preparation. See [main CPU flow](optional_student_cpu.md).
The default-unchanged statements below describe the historical screening run.

Source: artifacts/models/best_optional_student.onnx, flat 32x4 student
(20,092 trainable parameters before inference folding per the distillation
record), not legacy best_student.onnx and not the teacher. Weights unchanged.
Public static shapes: dmrs [1,1,4,2,300], srs [1,1,5,300], doppler [1,1],
output [1,1,2,300,14]. No padding, training or quantization.

Run `.venv/Scripts/python.exe src/benchmarks/try_student_ort_stack.py`.
Results are in artifacts/results/student_ort_stack/.

## ORT call latency

CPUExecutionProvider, ORT ALL, sequential execution, inter-op=1. Three rotated
rounds x eight previously examined real rows per SRS mode/config, two warmups,
one live session and 500 ms rests after destroying each session. Packing,
input copy, restoration, session/binding setup and profiling are outside timers.
This is a short screen, not stable p95/full-test/temperature evidence.

Microseconds, p50 / p95:

| Configuration | With SRS | Without SRS |
|---|---:|---:|
| Dynamic session.run, 1 thread | 413.80 / 429.09 | 420.35 / 615.13 |
| Dynamic binding, 1 thread | 394.40 / 467.25 | 390.60 / 398.55 |
| Static binding, 1 thread, spinning off | 358.10 / 401.54 | 348.85 / 422.24 |
| Static binding, 2 threads, spinning off | 388.35 / 572.83 | 443.20 / 610.44 |
| Static binding, 2 threads, spinning on | 345.00 / 389.49 | 347.60 / 451.27 |

Static bound one-thread p50 decreased 13.46%/17.01% versus dynamic session.run,
or 9.20%/10.69% versus dynamic binding. The two-thread spinning candidate added
only 3.66%/0.36% p50 improvement over static one-thread, and its no-SRS p95
regressed. Prefer the one-thread static candidate for further review, retaining
dynamic model/cache for other K. Deployment defaults are unchanged.

## Output and graph evidence

All five variants matched normalized output exactly on eight rows per mode.
Physical per-row mean NMSE: 0.02299923364 with SRS, 0.02612820481 without.
This is parity to the original student, not a new full-dataset accuracy claim.
outputs.npz stores normalized outputs per config and first physical outputs.

Optimized graph node counts: dynamic 117, static 94. The static graph has
6 Conv, 8 FusedConv (activation fusion), one Transpose and no Shape or
ReorderInput/ReorderOutput. A separate one-call profile confirms execution.
Diagnostic operator durations are not the unprofiled latency measurements.

The student uses rank-3 Conv1D [N,C,K] with weights [Cout,Cin/group,kernel].
Teacher DepthwiseW2/BlockedTail8 DLLs require rank-4 tensors and cannot be
registered as equivalent replacements. No custom teacher AVX2 kernel or
NCHWc-tail fusion was applied. This does not mean ORT native kernels do not use
SIMD; it means the teacher's handwritten custom kernels are not applicable.

## Using the candidate

No custom DLL is required. Add src to PYTHONPATH and use:

```python
from deployment.optional_srs_ort import OptionalSrsOrt

runner = OptionalSrsOrt("artifacts/results/student_ort_stack/student_static.onnx")
entry = runner.workspace(receivers=1, subcarriers=300)
entry.io.prepare(h_dmrs, noise_dmrs, h_srs, mask, noise_srs, doppler_hz)
normalized = entry.run()
channel = entry.io.restore()
```

The runner sets ALL, one thread and spinning off. Outputs alias workspace;
consume/copy before reuse. Use one runner per concurrent worker. For other
SC counts, use best_optional_student.onnx with matching workspace/binding;
the specialized artifact requires K=300 and R=1.

Saved artifacts: student_static.onnx, dynamic_bound_all.onnx,
static_bound_t1_all.onnx, report.json, outputs.npz and raw profiling JSON.
The ALL graphs are runtime/target-specific; prefer student_static.onnx with
runtime optimization when portability is needed. Source SHA256 is in report.
