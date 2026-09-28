# Sub-band training

The MATLAB export stays full-band. The SISO trainer now defaults to a random
300-carrier, PRB-aligned crop per training sample access. Input and target share
the crop; all pilot/time columns and existing normalization are preserved.
The current schema has fixed pilot columns, so no separate pilot mask is needed.
Split independence is checked before the training dataset is wrapped.

```powershell
python src/train_siso_channel_estimator.py --train "data/siso_h5/train_part*.h5" --val "data/siso_h5/val_part*.h5" --chunk-size 300 --chunk-overlap 48 --output-dir artifacts/checkpoints/siso_300
```

Use your actual shard paths. Add `--device cuda --amp` on a CUDA machine.
For 12 PRBs, use `--chunk-size 144 --chunk-overlap 48` with a new output
directory. To reproduce full-band processing (including old checkpoint resume),
use `--chunk-size 1200 --chunk-overlap 0`.

Validation always reconstructs the entire 1200-carrier sample and computes
NMSE there, rather than averaging patch NMSEs. Windows are deterministic;
the last window moves back to cover the remaining carriers. Positive triangular
weights blend overlapping estimates. The overlap is configurable, not an
accuracy guarantee. GroupNorm and legacy RMS use the patch's statistics, so
full-band inference can differ from patch inference even away from boundaries.

For inference after loading weights and matching the saved input contract:

```python
from subband import predict_subbands
model.eval()
prediction = predict_subbands(model, inputs, chunk_size=300, overlap=48)
# inputs: [B, 7, 1200, 2]; prediction: [B, 2, 1200, 14]
```

Read `chunk_size` and `chunk_overlap` from the checkpoint's `config` for
deployment. Resume rejects different patch settings to avoid comparing old
best-validation metrics under a changed evaluation procedure. `--benchmark`
measures one patch, not the full reconstruction.

Each epoch samples one patch per source sample; it does not exhaust the band.
Compare time to the same full-band validation quality, not epoch speed alone.
The source loader still reads and validates full samples before cropping, so
this reduces model work and transfer sizes, not necessarily HDF5 disk I/O.
With `--workers 0`, saved RNG state also restores crop sampling on resume;
persistent worker RNG states are not checkpointed for exact multiworker replay.

Check nhanh: `python src/train_siso_channel_estimator.py --smoke-test`
