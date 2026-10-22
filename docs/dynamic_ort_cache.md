# Dynamic optional-SRS ORT workspace cache

`src/deployment/optional_srs_ort.py` keeps one dynamic CPU session with
ORT_ENABLE_ALL, one intra/inter-op thread and spinning disabled. A bounded LRU
cache owns separate NumPy input/output buffers and CPU I/O bindings per (Rx,K).
No channel padding, SC padding, model conversion or deployment-default change
is introduced. Optional custom-op DLL paths can be supplied at construction.

```python
from deployment.optional_srs_ort import OptionalSrsOrt

runner = OptionalSrsOrt("artifacts/models/best_optional_srs.onnx")
entry = runner.workspace(receivers=1, subcarriers=300)
entry.io.prepare(h_dmrs, noise_dmrs, h_srs, mask, noise_srs, doppler_hz)
normalized = entry.run()  # ORT only; normalized FP32 [1,R,2,K,14]
channel = entry.io.restore()  # complex64 [1,R,K,14], physical amplitude

# Another SC allocation reuses the same dynamic session.
other = runner.workspace(receivers=1, subcarriers=600)
# Or use entry.infer(...) for prepare/run/restore in one call.
```

Input observations retain the existing contract: complex64 DMRS [1,R,2,K],
SRS [1,R,K], broadcastable noise variances/mask, and Doppler [1,1] Hz.
The model's static dimensions, names and FP32 types are checked when binding.
Unsupported shapes are rejected rather than silently padded.

Use one runner per concurrent worker. Do not resize or replace bound arrays.
Outputs alias workspace storage: consume or copy them before reusing that
workspace. Cache misses allocate and bind once; evictions release cache
ownership, but caller-held workspaces/arrays can keep the buffers alive.
The default cache retains four shapes; choose max_workspaces for the workload.

## Verification and light benchmark

```powershell
$env:PYTHONPATH='src'
.venv/Scripts/python.exe -m unittest discover -s tests -p test_optional_srs_ort.py -v
.venv/Scripts/python.exe src/benchmarks/try_dynamic_ort_cache.py
```

The benchmark compares session.run and cached run_with_iobinding using the
same session and prepared synthetic observations, with/without SRS, at
(R,K)=(1,12),(2,48),(1,300),(1,600),(1,1200). Session creation, cache lookup,
binding, preparation and restoration are excluded from the latency timer.
Each case has two warmups/path and three rounds of six calls/path, with 30 ms
rests between calls, 300 ms between rounds and 500 ms between shapes.
Only one CPU thread is used; spinning is off. Temperature is not measured.

`artifacts/results/dynamic_ort_cache/report.json` records p50/p95, exact
normalized-output parity and stable buffer addresses. `outputs.npz` contains
normalized outputs per case. Synthetic parity is not physical-data NMSE
validation. This short paced screen does not establish stable throughput or
the speed benefit of fixed shapes; the model remains dynamic.

Observed ORT-only p50 in microseconds in the first light run:

| R | K | SRS | session.run | Cached binding |
|---|---|---|---:|---:|
| 1 | 12 | yes | 528.45 | 481.45 |
| 1 | 12 | no | 475.05 | 357.05 |
| 2 | 48 | yes | 684.95 | 655.65 |
| 2 | 48 | no | 774.45 | 669.80 |
| 1 | 300 | yes | 1819.75 | 1777.45 |
| 1 | 300 | no | 1834.10 | 1801.90 |
| 1 | 600 | yes | 3059.10 | 3018.60 |
| 1 | 600 | no | 2196.15 | 2088.30 |
| 1 | 1200 | yes | 4941.70 | 5293.20 |
| 1 | 1200 | no | 5119.55 | 3739.35 |

All ten cases had exact normalized-output parity and stable buffer addresses.
The K=300 p50 improvement was 2.32%/1.76%; K=1200 with SRS regressed 7.11%.
The wide variation and small sample size preclude a universal speed claim.
Paced timings should not be compared directly with earlier warm tight-loop
benchmarks. The original standard model was used, without the AVX2 custom DLL.
Seven existing NumPy I/O tests and three new dynamic-binding/cache tests passed.
