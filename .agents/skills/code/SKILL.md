---
name: code
description: Apply validated project lessons when changing masked observations or continued-training checkpoint selection.
---

# Project code skill

Paths in references are relative to the repository root. Read only the
reference relevant to the current task.

## Masked history must be invariant to added padding

Keep padding length out of measurement statistics. Use valid-data denominators.
The historical capacity of four applies only to the cited history model; current
optional-SRS V3 has no history axis.

Before changing masked or ragged observation aggregation, read
[masked-observations.md](references/masked-observations.md)
for detailed conventions, verified evidence and regression guidance.

## Include continued weights in checkpoint selection

Validate and snapshot input parameters and normalization buffers before
optimization. Retain epoch zero unless the same validation objective improves.
Compare a linear ratio directly with `1 + limit` to avoid cancellation.

Before changing continued-training checkpoint selection or acceptance
thresholds, read
[checkpoint-selection.md](references/checkpoint-selection.md)
for detailed conventions, verified evidence and regression guidance.

## Verification and maintenance

Verify affected aggregation invariants or checkpoint selection using the
relevant regression when available. Representation invariance does not prove
improved accuracy. Historical tests may require their cited commit.

Keep detailed lessons in the relevant reference. Preserve evidence dates,
scope and historical commits; add new lessons only after validation.
