# ONNX Simplifier: optional-SRS V3

Screened on 20 October 2026 using `artifacts/models/best_optional_srs.onnx`.
The original file is preserved. No architecture, weights, training, normalization
or public tensor contract changes are needed.

## Reproduce

```powershell
.venv/Scripts/python.exe -m pip install onnx onnxruntime onnxsim numpy==1.26.4
.venv/Scripts/python.exe src/benchmarks/try_onnx_simplifier.py
```

The script simplifies the standard graph first, checks its contract and ONNX
validity, then reapplies the four retained depthwise AVX2 replacements. It
requires the existing `artifacts/results/depthwise_avx2/depthwise.dll` and
`candidate_depthwise.onnx`. It retains ORT ALL, one CPU thread, spinning off,
NumPy reusable workspaces, CPU I/O binding and physical output restoration.
FMA, pointwise and NCHWc-tail experiments were not promoted previously and
are not included.

## Measured result

End-to-end packing/inference/restoration p50, microseconds:

| Mode | ORT + NumPy/binding | Simplified + NumPy/binding | AVX2 + NumPy/binding | Simplified + AVX2 + NumPy/binding |
|---|---:|---:|---:|---:|
| With SRS | 1305.90 | 1293.55 | 1229.45 | 1220.45 |
| No SRS | 1308.00 | 1293.75 | 1230.90 | 1220.80 |

The combined simplified candidate won six/seven timing rounds with SRS and
seven/seven without SRS, but improved the retained AVX2 pipeline by only 0.73%
and 0.82% in the final run. An earlier run measured 0.95% and 0.66%. It did not
meet the declared >=2% p50 promotion gate, despite lower p95. Decision:
**keep the previous AVX2 candidate**; simplification remains an optional artifact.

Graph node count fell from 303 to 158. Simplification alone produced exactly equal physical outputs on all 32 labeled
25-RB rows in both modes. Adding AVX2 produced maximum absolute physical complex
drift of 1.23e-6 / 1.38e-6 against ORT, with relative mean-NMSE change below
0.000003%. Synthetic parity also passed for (batch,Rx,K) of (1,1,12), (2,2,48),
and (1,1,1200), with and without SRS. These are bounded checks, not full/blind
test-set or decoder/BLER validation.

Outputs are in `artifacts/results/onnx_simplifier/`: `simplified.onnx`,
`simplified_depthwise.onnx`, and `report.json` with source hash, versions,
graph sizes, setup costs, parity cases and all timing rounds. The combined
candidate requires the AVX2 custom-op DLL. Each workspace permits one in-flight
call, and returned arrays must be consumed before reuse.

Timings cover 10 warmups and seven rotated rounds of 32 calls per variant/mode.
Disk reads, waveform generation, receiver LS/noise/Doppler estimation, decoding
and energy are excluded. Results describe this host and previously examined
warm 25-RB data only.

API reference: [ONNX Simplifier](https://github.com/onnxsim/onnxsim).
