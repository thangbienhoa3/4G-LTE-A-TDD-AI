# Residual/FiLM fusion with NumPy bound I/O

Screened on 20 October 2026 with ONNX Runtime 1.30.0. Run:

```powershell
.venv/Scripts/python.exe src/benchmarks/try_tail_fusion_subsets.py
```

The experiment reuses the existing `nchwc_tail/tail.dll` and depthwise DLL.
It preserves native ORT NCHWc Conv nodes and all prepared initializer bytes.
For each selected block, `ReorderOutput -> residual Add -> Mul -> FiLM Add`
becomes one `BlockedTail8` pass. Activation nodes remain unchanged.
All 15 nonempty subsets of four blocks are compared with the retained AVX2
graph using reusable NumPy packing, CPU binding and physical restoration.
Both process runs selected all four blocks, reducing 170 nodes to 158.

Each run screens three rotated rounds, then confirms its winner against the
baseline in seven fresh rotated rounds of 32 rows per SRS mode, after ten
warmups. Selection rounds are excluded from confirmation statistics.
One CPU thread is used, with spinning disabled and no profiling during timing.

| Process run | Mode | Baseline p50 us | Fused p50 us | Reduction | Baseline p95 us | Fused p95 us | Round wins |
|---|---|---:|---:|---:|---:|---:|---:|
| First | With SRS | 1166.40 | 1088.80 | 6.65% | 1330.90 | 1279.74 | 7/7 |
| First | No SRS | 1172.95 | 1112.30 | 5.17% | 1270.08 | 1239.43 | 7/7 |
| Second | With SRS | 1179.90 | 1131.15 | 4.13% | 1373.91 | 1522.08 | 7/7 |
| Second | No SRS | 1152.25 | 1102.90 | 4.28% | 1233.30 | 1219.88 | 6/7 |

Every subset matched physical complex outputs exactly on all 32 real rows in
both modes. The selected candidate also matched exactly for (batch,Rx,K) of
(1,1,12), (2,2,48), (1,1,1200), each with and without SRS. Saved-model reload
with optimization disabled matched exactly. A separate profile confirmed four
BlockedTail8, ten Conv and four DepthwiseW2 executions.

Decision: retain the existing AVX2 baseline. Median improvement repeated,
but the second run's with-SRS p95 worsened by about 10.8%, failing the declared
promotion gate (>=2% p50 reduction, >=5/7 round wins and no p95 regression in
both modes). No deployment default or source model was changed.

Artifacts: `artifacts/results/tail_fusion_subsets/candidate.onnx`,
`report_first_run.json`, `report.json`, and a separate execution profile.
Candidate loading requires both existing custom-op DLLs. This optimized graph
depends on the verified runtime block-eight layout and prepared weights.

These are warm measurements on 32 previously examined 25-RB rows on this host,
not a blind/full test or decoder/BLER evaluation. Disk, waveform generation,
receiver LS/noise/Doppler estimation, decoding and energy are excluded.
