# Project conventions and validated engineering lessons

## Git branch naming

User preference: new branches in this repository must use a purpose-based prefix
instead of `codex/`.

- Use `<type>/<short-description>` with lowercase ASCII letters, digits, and
  hyphens in the description.
- Choose the type by the work: `feat/` for features, `fix/` for bug fixes,
  `refactor/` for restructuring, `perf/` for performance improvements,
  `docs/` for documentation, `test/` for tests, and `chore/` for maintenance.
- Examples: `feat/srs-channel-estimation`, `fix/checkpoint-selection`,
  `docs/update-training-guide`.
- Follow an exact branch name explicitly requested by the user.
- Apply this convention when creating branches; do not rename existing branches
  unless the user requests it.

## Validate LaTeX recipes against the document's bibliography and font sizes

Validated on 27/10/2026 while preparing the VDT GDD2 report.

- Symptom: the global VS Code recipe ran BibTeX for every document; the new
  report used an inline bibliography. A 13pt class option was ignored and
  setting 13pt body text exposed fixed-size Computer Modern math substitutions.
- Root cause: bibliography commands were unconditional, the selected article
  classes did not support 13pt, and the default math fonts lacked that size.
- Verified resolution: use article 12pt with an explicit 13pt normal text size,
  scalable Latin Modern math and Times New Roman text. The PowerShell builder
  runs BibTeX only for AUX bibdata, repeats XeLaTeX until auxiliary files stabilize,
  and rejects actual final warnings, missing glyphs and bad boxes.
- Preventive rule: do not hide diagnostics or infer warnings from package
  descriptions containing the word warning. Inspect actual diagnostic prefixes.
  A successful PDF exit code alone is not a clean build.
- Detection: the report built cleanly in two passes through the installed global
  builder; an isolated BibTeX fixture built cleanly in three passes. Final PDF
  pages were rendered and inspected. Biber support was not exercised here.

## Control memory layout when demanding bitwise FP32 reduction parity

Validated on 20/10/2026 in the 25-RB NumPy I/O experiment.

- Symptom: real HDF5-derived DMRS inputs differed by up to 2.38e-7 between
  reference packing and a reusable C-order workspace, despite matching formulas.
- Root cause: transposing pilot-last observations preserved a non-contiguous
  memory order. Reference energy allocation preserved that order; its FP32 mean
  reduced differently from the C-order workspace. A sample RMS differed by one
  FP32 step (1.1777650118 versus 1.1777648926).
- Verified resolution: define the benchmark receiver boundary as contiguous
  [1,R,2,K] for BOTH paths. All 32 physical-input rows then matched input/output
  exactly. Valid strided inputs remain supported with numerical tolerances;
  neither the normalization formula nor the reference implementation changed.
- Preventive rule: identical dtype/formula do not imply bitwise reduction
  equality across layouts. Keep layout/copy costs explicit and compare like
  receiver boundaries; use justified numerical tolerance for strided inputs.
- Detection: `tests/test_optional_srs_numpy_io.py` covers exact C-order parity
  and tolerant strided-input parity. The historical `try_numpy_io_25rb.py`
  (available at commit `ec23b40`) checked full-model parity and NMSE separately
  from timing. Its receiver reconstruction helper now lives in
  `src/benchmarks/optional_student_support.py`; contiguous physical-unit and
  comb-mask behavior is covered by `tests/test_optional_student_support.py`.

## Compare custom Conv in its optimized layout context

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

## Masked history must be invariant to added padding

Validated on 18/10/2026 in the former DMRS/SRS history experiment.
The current 19/10 optional-SRS V3 has no history axis; this lesson applies
when a future implementation aggregates padded observations.

- Symptom: packing the same SRS observation as J=1 versus J=4 with three
  zero-mask slots changed the coverage feature from 1 to 0.25. Dynamic-J
  inference could therefore change its prediction without new evidence.
- Root cause: `mask.mean(history_axis)` used the padded tensor length as a
  normalization denominator, although padding is not an observation.
- Verified resolution: normalize the number of valid observations by a
  fixed, versioned history capacity (four for v3), clipped to one. All other
  pooled features use masked weights with a denominator based on valid data.
- Preventive rule: in any masked/ragged aggregation, keep padding length out
  of measurement statistics. If length is intentionally a model feature,
  declare that semantic separately in the contract.
- Detection/regression: `HistoryModelTests.test_adding_empty_history_slots_does_not_change_observation`
  in `tests/test_srs_history.py` at historical commit `19d02af` failed before the fix with maximum coverage
  error 0.75, then passed after it. Also retain masked-value and permutation
  invariance tests plus dynamic batch/Rx/J/K ONNX parity.

This is a validated representation invariant, not evidence of better channel
estimation accuracy. The J=4 experiment uses the same coverage values before
and after this correction.

## Include continued weights in checkpoint selection

Validated on 20/10/2026 in the optional-SRS distillation trainer.

- Symptom: a trainer starting `best = inf` would accept the first trained epoch
  even when it was worse than the continued input checkpoint.
- Root cause: initialization was excluded from the validation candidate set.
- Verified resolution: validate and snapshot parameters plus normalization
  buffers before optimization; save that epoch-zero checkpoint and replace it
  only when the same validation objective improves. A regression supplying an
  initial ratio of 1 and a trained ratio of 2 restores every original tensor
  exactly and retains `best_epoch = 0`.
- Preventive rule: fine-tuning must be allowed to make no improvement; never
  force a trained epoch to replace a better initialization.
- Detection: `test_continued_weights_survive_when_every_training_epoch_is_worse`
  in `tests/test_optional_srs_distillation.py`. Also test loss and acceptance
  thresholds exactly at the 1% linear-ratio boundary; compare the ratio with
  `1 + limit` to avoid cancellation introduced by subtracting one first.
