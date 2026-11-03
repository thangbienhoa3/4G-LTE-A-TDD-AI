# Masked history must be invariant to added padding

Paths below are relative to the repository root.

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

