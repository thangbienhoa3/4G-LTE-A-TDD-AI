# Student AVX2 executor: retained CPU flow

Date: 22/10/2026. Branch: `codex/student-avx2-max-speed`. No training, quantization, weight changes or replacement of the original dynamic ONNX. Further optimization paused at the user's request; the executor below is retained.

## Retained implementation

- `StudentExecutor` represents the complete static B=Rx=1,K=300 model as one custom graph node. It remains a layered network internally, not one instruction or one convolution.
- Feature packing combines slices, masking, concatenation and Doppler broadcast. ORT Log and ReduceMean preserve the original numerical behavior.
- The four-input FiLM projection uses explicitly ordered AVX2/FMA matching the verified native Gemm, with weights transposed once at initialization. Residual/FiLM multiply/add remain separate; no fast-math or implicit FMA contraction.
- Four depthwise Conv1D/ReLU kernels use AVX2 across frequency, with explicit dilation 1/2/4/8, padding and scalar boundaries/tails.
- Stem, expand, project and head pointwise convolutions continue to use native ORT Conv/FusedConv through the custom-op invocation API. Trained constants are checked and copied once; per-call scratch is independent.
- The head epilogue combines baseline interpolation, transpose and addition while writing directly to the public output layout.
- NumPy preparation/restoration, physical units, I/O binding, LRU workspaces, output aliasing and one-runner-per-worker requirements remain unchanged.

## Independent latency confirmation

FP32 CPU, one thread, spinning off; 7 rotated rounds, 16 real previously examined rows/mode and 8 calls/row/round (896 samples/config/mode). Three warmups/row, 0.15-second rests after each configuration. Timing includes only bound ORT execution, excluding preparation, restoration, copies, setup and profiling.

| Mode | Previous static+residual fusion p50/p95 us | Executor p50/p95 us | p50 reduction | Winning round medians |
|---|---:|---:|---:|---:|
| with_srs | 346.80/413.35 | 190.70/301.55 | 45.01% | 7/7 |
| no_srs | 346.15/440.85 | 190.80/261.60 | 44.88% | 7/7 |

The 150-us target was not reached. These are short warm-host measurements, not a sustained throughput, thermal or stable tail-latency guarantee.

Actual main-workspace host screen (3 rounds, 16 rows/mode, 4 calls/row; separate from confirmation):

| Mode | Main entry.run p50 us | Main prepare+run+restore p50 us | C++ ORT-only p50 us |
|---|---:|---:|---:|
| with_srs | 202.25 | 475.50 | 186.70 |
| no_srs | 197.35 | 457.25 | 185.60 |

C++ used the same runtime DLL/model/custom library and matched output exactly. It used separate processes and only 48 samples/mode, so its small apparent advantage cannot isolate Python overhead. Python remains the main host.

## Correctness and scope

All 1,200 available 25-RB test rows in each of the two SRS modes matched the original dynamic model exactly in normalized and physical output (2,400 comparisons). Per-row NMSE change is zero, including SNR<0 dB and Doppler>=200 Hz cohorts. This preserves the existing student's accuracy and its existing limitations; it does not fix student-versus-teacher stress-cohort weaknesses.

Build-time synthetic parity: 64 varied physical-observation cases. Regression suite: 25 relevant tests pass, including fixed topology, unchanged initializer bytes/public contract, mask invariance, concurrent scratch independence, all four depthwise dilations and vector boundaries, routing, integrity and CPU fallback. No new full training suite or BLER/OTA/multiband accuracy claim.

## Deployment

Run `src/deployment/build_optional_student_cpu.cmd`. It builds the existing residual library plus `build/student_fast/fast.dll`, prepares the bundle and runs the 64-case parity gate. It uses the existing VS18 installation, ORT API20 headers and venv; no dependencies are downloaded.

`OptionalSrsOrt()` automatically selects `static_avx2_executor_bound` for Rx=1,K=300 when the fast artifact hashes, ORT version/build and CPU identification match. The library checks OS-enabled AVX2/FMA before registration. Other shapes use the original dynamic model; an incompatible fast bundle retains the preceding static route, and session-load failures fall back to dynamic. Rebuild and validate on a different target CPU/runtime.

Bundle files in `artifacts/models/student_cpu/`: existing static.onnx/fused.onnx/fusion.dll plus fast.onnx/fast.dll and manifest.json. Model/binary artifacts are gitignored and must be distributed separately. `runner.session` remains dynamic; use `runner.workspace(...).infer(...)` for automatic routing.

## Measured alternatives not promoted

Project+FiLM fusion, hand-written pointwise convolution, full custom convolution, direct Gemm execution, Conv2D/NCHWc representation and 2/3 threads were screened. They did not beat the retained executor in both modes. Conv2D additionally changed output by about 6.6e-7 on the screen, so it failed the exact-output criterion. Experimental graph switches remain available for reproduction; deployment always builds the selected executor with native pointwise Conv.

## Reproduction and evidence

```powershell
.venv/Scripts/python.exe src/benchmarks/benchmark_student_fast.py --rows 8 --rounds 3 --repeats 3 --report-name screen.json
.venv/Scripts/python.exe src/benchmarks/benchmark_student_fast.py --rows 16 --rounds 7 --repeats 8 --only executor --report-name confirmation.json
.venv/Scripts/python.exe src/benchmarks/verify_student_fast.py
.venv/Scripts/python.exe src/benchmarks/benchmark_student_fast_hosts.py
$env:PYTHONPATH='src;tests'
.venv/Scripts/python.exe -m unittest test_optional_student_deployment test_student_fast test_student_residual_fusion test_optional_srs_ort test_optional_srs_numpy_io -v
```

Raw samples, per-round medians, artifact hashes, full-test parity and host measurements: `artifacts/results/student_fast/{screen,confirmation,full_parity,hosts}.json`. Host comparison reuses the earlier native.exe, built by `src/benchmarks/build_student_fusion_native.cmd`.
