# LTE neural receiver experiments

The [best-backbone optional-SRS fine-tune](docs/best_optional_srs_finetune.md)
records the 19 October T4 experiments, selected checkpoint, paired NMSE
comparisons and measured AMP/FP32 costs. Its
[Colab notebook](notebooks/best_optional_srs_colab.ipynb) uses a separate bundle
instead of embedded base64 source or weights.

The [optional-SRS student distillation](docs/optional_srs_student_distillation.md)
uses that newly trained checkpoint as teacher, keeps the same observation
contract, and gates relative linear NMSE at 1% with seed-cluster confidence
intervals plus measured ONNX latency. Its
[Colab notebook](notebooks/optional_srs_student_colab.ipynb) reads the existing
waveform shards and saves results only to runtime storage; no dataset uploads
or new folders on Drive are required.

The repository is organized by responsibility instead of file type mixed at
the project root:

- `src/estimation/`: channel models, feature contracts, training, and evaluation.
- `src/equalizer/`: learned MMSE equalization datasets, models, and training.
- `src/data/`: channel datasets, manifests, and HDF5 validation.
- `src/deployment/`: ONNX/OpenVINO runtime and MATLAB checkpoint export.
- `src/benchmarks/`: runtime comparisons and performance benchmarks.
- `src/receiver/`: end-to-end Sionna neural receiver and training.
- `configs/`: Versioned model feature specifications and examples.
- `matlab/`: LTE Toolbox data generation and MATLAB evaluation suites.
- `notebooks/`: exploratory and tutorial notebooks.
- `docs/`: experiment design and test plans.
- `docs/references/`: locally preserved research papers. See
  [`docs/paper_fsrcnn_comparison.md`](docs/paper_fsrcnn_comparison.md) for the
  Onishi et al. (ICUFN 2024) FSRCNN comparison and the distinction between
  pilot LMMSE plus interpolation and the project's full-grid Wiener baseline.
- `data/`: generated HDF5 datasets (ignored by Git).
- `artifacts/models/`: trained and exported model files (ignored by Git).
- `artifacts/results/`: generated metrics, figures, and MATLAB results
  (ignored by Git).

The isolated [DMRS/SRS history v3 experiment](docs/dmrs_srs_history_v3.md)
replaces SNR with noise variance and channel power, preserves sparse SRS
history, and compares a bounded CPU-trained candidate with the existing
`best_student.onnx`. It uses a separate contract and does not replace deployment.

Run commands from the repository root. For package imports or `python -m` execution, add `src` to `PYTHONPATH` (PowerShell: `$env:PYTHONPATH = "src"`). Direct script commands work without this setting. Common entry points:

```powershell
python src/data/sanity_check_siso_h5.py data/siso_h5
python src/data/dataset_manifest.py build --files "data/siso_h5/*_part*.h5" --output data/siso_h5/manifest.json
python src/estimation/evaluate_siso_checkpoint.py --checkpoint artifacts/models/best.pt --test "data/siso_h5/test_part*.h5"
python src/benchmarks/compare_torch_onnx_fp32.py --checkpoint artifacts/models/best.pt --test "data/siso_h5/test_part*.h5" --onnx artifacts/models/best_fp32.onnx --output artifacts/results/torch_vs_onnx_fp32.json
python src/benchmarks/compare_openvino_checkpoints.py --force-export --report artifacts/results/openvino_best_vs_student_full1200.json
python src/benchmarks/benchmark_student_prb_allocations.py
```

The deployment comparison exports both checkpoints as dynamic-subcarrier ONNX,
converts them to FP32 OpenVINO IR, and benchmarks one full 1,200-subcarrier call.

The SISO pipeline selects features by name rather than a fixed packed position.
CE generation now defaults to native 5/10 MHz waveforms, with full-band
training and bandwidth-homogeneous batches. See
[`docs/subband_training.md`](docs/subband_training.md) for generation, shard
sizing, and training commands.

See [`docs/mlops_feature_architecture.md`](docs/mlops_feature_architecture.md)
for schema evolution, transforms, checkpoint fingerprints, and the procedure
for adding a new signal or metadata field.

MATLAB functions live in `matlab/`. Add that directory to the MATLAB path
before invoking them:

```matlab
addpath("matlab")
evaluate_online_3gpp
```

The paired end-to-end TDD PUSCH benchmark compares LS, known-statistics LMMSE,
and `best_student.onnx` at 6/15/25/50/75/100 allocated RB in a fixed 100-RB cell.
In MATLAB run `addpath('matlab'); summary = benchmark_pusch_rb();`.
Then render one diagram with a row for each RB:

```powershell
& .venv/Scripts/python.exe src/deployment/plot_pusch_results.py --summary artifacts/results/pusch_rb/summary.csv --output artifacts/results/pusch_rb
```

See [`docs/pusch_benchmark.md`](docs/pusch_benchmark.md) for setup/build,
configuration, metrics and validation limits. Only `results.mat`,
`summary.csv` and `rb_comparison.png` are produced in the run directory.

For statistics mismatch/channel shift, use the same MATLAB entry point with
`Experiment='robustness'`. The suite gives student and LMMSE the same imperfect
SNR/Doppler, retains a true-statistics LMMSE oracle, and saves real feature
tensors for standalone ONNX CPU timing. Setup and the three run/timing/plot
commands are in the robustness section of
[`docs/pusch_benchmark.md`](docs/pusch_benchmark.md).

Fine-tune with coded PUSCH payload and imperfect SNR/Doppler metadata on Colab:
[`notebooks/pusch_payload_finetune_colab.ipynb`](notebooks/pusch_payload_finetune_colab.ipynb).
The [guide](docs/pusch_finetune_colab.md) covers LTE Toolbox data generation,
payload-only/robust ablations, per-RB diagrams, ONNX parity and direct CPU timing.
Create `artifacts/pusch_payload_colab_bundle.zip` from the current source and
pretrained checkpoints before uploading to Colab; upload the full dataset separately.
