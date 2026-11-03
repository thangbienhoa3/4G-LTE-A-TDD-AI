# Compare custom Conv in its optimized layout context

Paths below are relative to the repository root.

Validated on 20/10/2026 with the pointwise AVX2 prototype.

- Symptom: two custom 1x1 layers won isolated NCHW benchmarks but slowed the
  integrated model relative to the retained depthwise-only candidate.
- Verified mechanism: optimized ORT kept adjacent Conv/activation data in NCHWc
  with reordered constant weights. Replacing a 64-to-32 Conv with an NCHW custom
  op moved ReorderOutput before the Conv: 153600 bytes instead of 76800 bytes.
  Across two replacements, estimated reorder read/write volume rose by 307200
  bytes/run despite an unchanged count of ten reorder nodes. Warm profiled
  custom Conv medians were also higher than the corresponding NCHWc Conv.
- Verified resolution: retain the previous depthwise-only candidate; do not
  promote pointwise replacements based on isolated timing alone.
- Preventive rule: gate promotion on complete producer/operator/consumer
  segments and full-model latency, including layout boundaries and weight
  preparation. Do not equate reorder count with reorder cost.
- Detection: `src/benchmarks/analyze_pointwise_ort.py` saves optimized graphs,
  checks reordered weight values, and summarizes ten warm profiled calls.
  These profiles explain mechanisms; unprofiled timings decide performance.
