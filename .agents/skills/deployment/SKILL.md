---
name: deployment
description: Generate ONNX fixtures compatible with the consuming project runtime and verify operator parity.
---

# Project deployment skill

Paths in the preserved lessons below are relative to the repository root.

## Match generated ONNX IR to the consuming runtime

Validated on 20/10/2026 in the native FiLM custom-operator experiment.

- Symptom: a tiny generated operator test failed to load with `Unsupported
  model IR version: 14, max supported IR version: 13` in ONNX Runtime 1.30.0.
- Root cause: the installed ONNX helper defaulted to a newer model IR than
  the consuming runtime supports; the operator kernel had not executed.
- Verified resolution: generate this simple tensor graph with compatible IR 9
  and opset 17. All six native-kernel parity cases and integrated model checks
  then passed. The existing model's IR and opset were preserved.
- Preventive rule: choose an explicit runtime-compatible IR for newly generated
  test graphs; only use a lower IR when all graph features support it. Do not
  blindly relabel arbitrary models to bypass compatibility failures.
- Detection/regression: run `verify_kernel()` in
  `src/benchmarks/try_film_ort_avx2.py` against the consuming runtime.
