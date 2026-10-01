# LTE neural receiver experiments

The repository is organized by responsibility instead of file type mixed at
the project root:

- `src/`: Python training, evaluation, export, and dataset validation code.
- `configs/`: Versioned model feature specifications and examples.
- `matlab/`: LTE Toolbox data generation and MATLAB evaluation suites.
- `notebooks/`: exploratory and tutorial notebooks.
- `docs/`: experiment design and test plans.
- `data/`: generated HDF5 datasets (ignored by Git).
- `artifacts/models/`: trained and exported model files (ignored by Git).
- `artifacts/results/`: generated metrics, figures, and MATLAB results
  (ignored by Git).

Run commands from the repository root. Common entry points:

```powershell
python src/train_siso_channel_estimator.py --smoke-test
python src/sanity_check_siso_h5.py data/siso_h5
python src/dataset_manifest.py build --files "data/siso_h5/*_part*.h5" --output data/siso_h5/manifest.json
python src/evaluate_siso_checkpoint.py --checkpoint artifacts/models/best.pt --test "data/siso_h5/test_part*.h5"
python src/compare_torch_onnx_fp32.py --checkpoint artifacts/models/best.pt --test "data/siso_h5/test_part*.h5" --onnx artifacts/models/best_fp32.onnx --output artifacts/results/torch_vs_onnx_fp32.json
python src/compare_openvino_checkpoints.py --force-export --report artifacts/results/openvino_best_vs_student_full1200.json
python src/benchmark_student_prb_allocations.py
python -m unittest discover -s tests -v
```

The deployment comparison exports both checkpoints as dynamic-subcarrier ONNX,
converts them to FP32 OpenVINO IR, and benchmarks one full 1,200-subcarrier call.

The SISO pipeline selects features by name rather than a fixed packed position.
See [`docs/mlops_feature_architecture.md`](docs/mlops_feature_architecture.md)
for schema evolution, transforms, checkpoint fingerprints, and the procedure
for adding a new signal or metadata field. The completed cleanup review is in
[`docs/hardcode_and_code_smell_audit.md`](docs/hardcode_and_code_smell_audit.md).

MATLAB functions live in `matlab/`. Add that directory to the MATLAB path
before invoking them:

```matlab
addpath("matlab")
run_best_pt_3gpp_test_suite
```
