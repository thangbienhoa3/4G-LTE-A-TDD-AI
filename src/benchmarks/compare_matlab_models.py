"""Score frozen best, best-student and optional-SRS V3 on MATLAB SNR sweeps.

Full 1200-subcarrier FP32 inference; plots use dB of mean per-sample NMSE.
SRS ablations mask every model consistently. No training or model selection.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data.channel_data import SISOChannelDataset
from data.legacy_history_adapter import ABSOLUTE_COMB, FIXED_SRS, _text, adapt_batch
from estimation.channel_ops import build_model_from_checkpoint
from estimation.experiment_srs_history import cpu_session, run_history, sha256
from estimation.history_channel_model import load_history_checkpoint


BENCHMARK_SOURCE = "c0a85fd43805112d063ec3f502d71f5e15baf53b90af801f95d6b2d96dffc87c"


def inspect_benchmark(path: Path) -> dict:
    """Reject inputs outside the audited 100-RB pilot-only MATLAB contract."""
    dataset = SISOChannelDataset(path)
    try:
        if dataset.split != "test" or dataset.num_subcarriers != 1200:
            raise ValueError("Expected 100-RB test shards.")
    finally:
        dataset.close()
    with h5py.File(path, "r") as f:
        expected = dict(generator_source_sha256=BENCHMARK_SOURCE,
                        waveform_kind="pilot_only",
                        scaling="shared RMS of noisy current LS; target never used",
                        srs_interpolation="linear inside comb; nearest at band edges",
                        snr_reference="unit expected channel power per pilot RE")
        for key, value in expected.items():
            if _text(f.attrs[key]) != value:
                raise ValueError(f"{path}: unsupported {key}")
        ue = json.loads(_text(f.attrs["ue_config"]))
        if json.loads(_text(f.attrs["srs_config"])) != FIXED_SRS or any(
            ue.get(k) != v for k, v in dict(NULRB=100, NTxAnts=1,
                CyclicPrefixUL="Normal", DuplexMode="TDD", TDDConfig=0,
                SSC=0, NSubframe=2, Windowing=0).items()
        ):
            raise ValueError("Unsupported UE/SRS configuration")
        metadata = {k: v[:].ravel() for k, v in f["metadata"].items()}
        if any(len(v) != len(f["X_input"]) or not np.isfinite(v).all()
               for v in metadata.values()):
            raise ValueError("Invalid metadata")
        m = metadata
        if (m["rms_scale"] <= 0).any() or (m["srs_age_ms"] != 1).any():
            raise ValueError("Invalid scale/SRS age")
        np.testing.assert_allclose(m["noise_variance_scaled"],
            10. ** (-m["snr_db"].astype(float) / 10) / m["rms_scale"] ** 2,
            rtol=3e-6, atol=1e-8)
        np.testing.assert_array_equal(m["current_subframe"] - m["srs_subframe"], m["srs_age_ms"])
        return metadata


def sample_errors(prediction, target):
    """Return float64 per-row error/power ratios over Re/Im, K and symbols."""
    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction")
    axes = tuple(range(1, target.ndim))
    return np.square(prediction.astype(np.float64) - target).sum(axis=axes) / np.maximum(
        np.square(target.astype(np.float64)).sum(axis=axes), 1e-12)


def write_index(rows: list[dict], output: Path) -> None:
    """Link every standalone figure and summarize equally sampled SNR points."""
    lines = ["# MATLAB: best / best-student / V3", "",
             "NMSE càng thấp càng tốt. Mỗi hình so sánh ba mô hình trên cùng target.",
             "", "| Trường hợp | Có SRS | Không SRS |", "|---|---|---|"]
    for scenario in sorted({r["scenario"] for r in rows}):
        links = [f"[PNG]({scenario}_{mode}.png) · [SVG]({scenario}_{mode}.svg)"
                 for mode in ("with_srs", "without_srs")]
        lines.append(f"| {scenario} | {links[0]} | {links[1]} |")
    lines.extend(["", "## Trung bình toàn bộ mẫu", "",
                  "dB của trung bình NMSE tuyến tính; không lấy trung bình dB.",
                  "", "| Mô hình | Có SRS (dB) | Không SRS (dB) |", "|---|---:|---:|"])
    for model in ("best", "best-student", "V3"):
        values = []
        for mode in ("with_srs", "without_srs"):
            group = [r for r in rows if r["model"] == model and r["mode"] == mode]
            mean = sum(r["nmse"] * r["samples"] for r in group) / sum(r["samples"] for r in group)
            values.append(10 * np.log10(mean))
        lines.append(f"| {model} | {values[0]:.4f} | {values[1]:.4f} |")
    lines.extend(["", "V3 train 25 PRB; lượt này kiểm tra tổng quát sang 100 PRB.",
                  "Noise/Doppler mô phỏng biết trước; thiếu SRS bằng masking; không có BER/BLER.",
                  "", "[Các điểm vẽ CSV](metrics.csv) · [Provenance và parity](report.json)", ""])
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    """Validate, stream and score all declared MATLAB scenarios without training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("matlab/data/lte_benchmark"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/results/matlab_three_models"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--smoke", action="store_true", help="First batch only; separate output required")
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.exists():
        parser.error("Positive batch size and a new output directory required")
    torch.set_num_threads(2)
    paths = dict(best=Path("artifacts/models/best.pt"),
                 best_student=Path("artifacts/models/best_student.pt"),
                 v3=Path("artifacts/results/dmrs_srs_v3/waveform_t4_20261018/history_student.pt"))
    models = {name: build_model_from_checkpoint(torch.load(path, map_location="cpu", weights_only=True))[0].eval()
              for name, path in paths.items() if name != "v3"}
    models["v3"] = load_history_checkpoint(paths["v3"]).eval()
    onnx_paths = dict(best=Path("artifacts/models/openvino_comparison/best.onnx"),
                      best_student=Path("artifacts/models/best_student.onnx"),
                      v3=paths["v3"].with_suffix(".onnx"))
    sessions = {name: cpu_session(path) for name, path in onnx_paths.items()}
    args.output.mkdir(parents=True)
    rows, provenance, parity = [], [], {}
    scenarios = sorted(p for p in args.data.iterdir() if p.is_dir())
    for scenario in scenarios[:1] if args.smoke else scenarios:
        collected = []
        seen = set()
        for path in sorted(scenario.glob("test_*.h5")):
            metadata = inspect_benchmark(path)
            provenance.append(dict(path=str(path), sha256=sha256(path)))
            with h5py.File(path, "r") as f:
                for start in range(0, len(f["X_input"]), args.batch_size):
                    stop = start + args.batch_size
                    m = {k: v[start:stop] for k, v in metadata.items()}
                    keys = list(zip(m["seed_id"].tolist(), m["sample_in_seed"].tolist()))
                    if len(set(keys)) != len(keys) or seen.intersection(keys):
                        raise ValueError("Duplicate seed/sample")
                    seen.update(keys)
                    x, y = f["X_input"][start:stop], f["Y_target"][start:stop]
                    if not np.isfinite(y).all():
                        raise ValueError("Invalid target")
                    packed = adapt_batch(x, m, ABSOLUTE_COMB)
                    values = dict(snr=m["snr_db"], seed=m["seed_id"])
                    for mode in ("with_srs", "without_srs"):
                        legacy = x.copy()
                        srs = packed.srs.clone()
                        if mode == "without_srs":
                            legacy[:, 2:4] = 0
                            legacy[:, 6] = 0
                            srs.zero_()
                        v3_args = (packed.dmrs, srs, packed.doppler)
                        for name in sessions:
                            if name == "v3":
                                raw = run_history(sessions[name], v3_args).numpy()
                                pred = raw[:, 0] * packed.scale[:, 0].numpy()[:, None]
                            else:
                                raw = pred = sessions[name].run(None, {"input": legacy})[0]
                            key = f"{name}_{mode}"
                            if key not in parity:
                                with torch.inference_mode():
                                    reference = models[name](*v3_args) if name == "v3" else models[name](torch.from_numpy(legacy))
                                drift = float(np.max(np.abs(reference.numpy() - raw)))
                                if drift > 1e-5:
                                    raise ValueError(f"Parity failed: {key} {drift}")
                                parity[key] = drift
                            values[key] = sample_errors(pred, y)
                    collected.append(values)
                    if args.smoke:
                        break
            if args.smoke:
                break
        errors = {k: np.concatenate([v[k] for v in collected]) for k in collected[0]}
        np.savez_compressed(args.output / f"{scenario.name}_errors.npz", **errors)
        for mode in ("with_srs", "without_srs"):
            fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
            for name, label in (("best", "best"), ("best_student", "best-student"), ("v3", "V3")):
                curve = []
                for snr in np.unique(errors["snr"]):
                    mask = errors["snr"] == snr
                    mean = float(errors[f"{name}_{mode}"][mask].mean())
                    db = float(10 * np.log10(max(mean, 1e-12)))
                    rows.append(dict(scenario=scenario.name, mode=mode, model=label,
                                     snr_db=float(snr), samples=int(mask.sum()), nmse=mean, nmse_db=db))
                    curve.append((snr, db))
                ax.plot(*np.array(curve).T, label=label, linewidth=2)
            ax.set(title=f"{scenario.name} | {mode.replace('_', ' ')} | 100 PRB",
                   xlabel="SNR (dB)", ylabel="NMSE (dB; mean per-sample ratio)")
            ax.grid(True, alpha=.3)
            ax.legend()
            for extension in ("png", "svg"):
                fig.savefig(args.output / f"{scenario.name}_{mode}.{extension}", dpi=160)
            plt.close(fig)
        print(f"Completed {scenario.name}: {len(errors['snr'])} samples", flush=True)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(smoke=args.smoke, data=provenance,
                  models={k: dict(checkpoint=str(p), sha256=sha256(p), onnx_sha256=sha256(onnx_paths[k])) for k, p in paths.items()},
                  parity_max_abs=parity, metrics=rows,
                  limitations=["V3 trained on 25 PRB; this evaluates full 100 PRB generalization",
                               "Oracle noise/Doppler; pilot-only waveform; no BER/BLER",
                               "Missing SRS is synthetic; baseline age and SRS channels zeroed",
                               "dB of mean per-sample NMSE; no independent-sample CI across paired SNR",
                               "Pretrained baseline training-data lineage is unverified" ])
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    write_index(rows, args.output)


if __name__ == "__main__":
    main()
