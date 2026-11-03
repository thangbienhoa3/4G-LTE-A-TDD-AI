# Control memory layout when demanding bitwise FP32 reduction parity

Paths below are relative to the repository root.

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

