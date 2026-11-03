---
name: benchmark
description: Benchmark project numerical and inference changes with controlled memory layouts and integrated runtime measurements.
---

# Project benchmark skill

Paths in references are relative to the repository root. Read only the
reference relevant to the current task.

## Control memory layout when demanding bitwise FP32 reduction parity

Define the receiver boundary, shape, dtype and layout. Include conversion and
copy costs. Identical FP32 formulas can reduce differently across layouts; use
justified tolerances for supported strided inputs.

Before changing NumPy packing, normalization or reusable workspaces, read
[memory-layout-parity.md](references/memory-layout-parity.md)
for detailed conventions, verified evidence and regression guidance.

## Compare custom Conv in its optimized layout context

Evaluate the producer/operator/consumer segment, including layout conversions
and weight preparation. Gate promotion on full-model latency. Reorder count
alone does not measure reorder cost. Profiles explain mechanisms; unprofiled
timings decide performance.

Before replacing Conv operators or investigating ONNX Runtime layout overhead,
read
[integrated-convolution.md](references/integrated-convolution.md)
for detailed conventions, verified evidence and regression guidance.

## Verification and maintenance

Check numerical/model parity separately from timing. Report the measured
boundary and layout/copy costs. Historical timings do not establish current
performance.

Keep detailed lessons in the relevant reference. Preserve evidence dates,
scope and historical commits; add new lessons only after validation.
