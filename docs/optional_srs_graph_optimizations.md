# Optional-SRS V3: ONNX Runtime graph optimization

Measured 20 October 2026 with ORT 1.30.0 on the current host CPU.
The previous pipeline already explicitly enabled ORT_ENABLE_ALL.

## Protocol and results

The benchmark uses the simplified model, comparing DISABLE, BASIC, EXTENDED
and ALL, both with and without the retained four depthwise AVX2 custom ops.
Every path retains NumPy reusable buffers, CPU I/O binding and physical channel
restoration. CPUExecutionProvider, one intra/inter thread, sequential execution
and spinning off are identical. There are ten warmups and seven rotated rounds
of 32 calls per configuration per mode. Numbers below are total pipeline p50
in microseconds, including prepare/inference/restore.

| Configuration | Saved nodes | With SRS | Without SRS |
|---|---:|---:|---:|
| Simplified / disabled | 153 | 2335.80 | 2318.60 |
| Simplified / basic | 153 | 2319.85 | 2351.85 |
| Simplified / extended | 149 | 2176.30 | 2193.80 |
| Simplified / all | 159 | 1326.15 | 1332.95 |
| Simplified + AVX2 / disabled | 153 | 1430.05 | 1417.85 |
| Simplified + AVX2 / basic | 153 | 1420.40 | 1439.65 |
| Simplified + AVX2 / extended | 149 | 1294.35 | 1295.35 |
| Simplified + AVX2 / all | 159 | 1256.60 | 1274.40 |
| Retained AVX2 / all | 170 | 1272.30 | 1293.60 |
| Original / all | 170 | 1358.00 | 1365.50 |

ALL improves the simplified standard graph by about 39% versus EXTENDED and
43% versus BASIC. Its saved graph has more nodes, including internal NCHWc
convolutions and reorder operations. Node count is not the performance gate.
DISABLE still serializes fewer nodes than the input graph because model loading
and graph resolution also occur; this is not evidence that it enables ALL.

The combined simplified/AVX2/ALL candidate improves the retained AVX2/ALL total
p50 by only 1.23% with SRS and 1.48% without SRS. Neither exceeds the declared
2% promotion threshold. Keep the existing AVX2/ALL pipeline; the six requested
BASIC/EXTENDED/ALL model variants are available for standard/custom-op paths.
FMA, pointwise and NCHWc-tail candidates remain excluded per earlier decisions.

All ten configurations passed output parity on 32 labeled 25-RB rows in both
modes (atol=1e-5, rtol=1e-4). All saved graphs were reloaded with optimizations
disabled and passed synthetic parity for (batch,Rx,K) = (1,1,12), (2,2,48),
(1,1,1200), with and without SRS. Accuracy and timing are separate passes.
The JSON report records p95, per-round medians, drift and mean per-row NMSE.

This is a bounded warm-data screen on previously examined rows, not a blind
full-test or BLER result. Disk, waveform generation, receiver LS/noise/Doppler
estimation, decoding and energy are excluded. Timing does not isolate AVX2
from other instructions that the host/runtime can dispatch.

## Reproduce and deploy the saved graph

```powershell
.venv/Scripts/python.exe src/benchmarks/try_optional_srs_graph_optimizations.py
```

Output directory: `artifacts/results/optional_srs_graph_optimizations/`.
It contains `simplified_basic.onnx`, `simplified_extended.onnx`,
`simplified_all.onnx`, corresponding `simplified_avx2_*` variants, baseline
graphs and `report.json` with source hashes and version/operator inventories.
The source models are preserved.

For an offline optimized artifact, load it on compatible target hardware with
the same ORT/provider configuration and disable additional graph optimization.
The AVX2 variants additionally require registration of
`artifacts/results/depthwise_avx2/depthwise.dll`. Reuse the session across calls.
Each NumPy workspace permits only one in-flight call; consume aliased outputs
before reusing it. Saved ALL graphs contain ORT internal operators and are
target artifacts rather than portable interchange models.

[ORT graph optimization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)
describes cumulative levels, NCHWc layout optimization and offline hardware
compatibility requirements.
