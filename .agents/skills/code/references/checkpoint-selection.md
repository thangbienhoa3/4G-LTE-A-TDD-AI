# Include continued weights in checkpoint selection

Paths below are relative to the repository root.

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
