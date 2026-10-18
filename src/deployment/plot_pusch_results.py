"""Headless plotting of MATLAB PUSCH summary CSV without MATLAB graphics."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(summary: Path, output: Path, confidence: float, skip_existing: bool):
    with summary.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Summary is empty.")
    if len({r.get("Scenario", "Matched") for r in rows}) > 1:
        render_robustness(rows, output, confidence, skip_existing)
        direct = output / "onnx_direct.csv"
        if direct.is_file():
            render_direct_latency(rows, direct, output, skip_existing)
        return
    if "RB" in rows[0]:
        return render_rb(rows, output, confidence, skip_existing)
    groups = sorted({(float(r["BandwidthMHz"]), r["Profile"], float(r["DopplerHz"]))
                     for r in rows})
    panels = [("NMSEMeanDb", "NMSECILow", "NMSECIHigh", "Mean per-trial NMSE (dB)"),
              ("BLER", "BLERCILow", "BLERCIHigh", "BLER"),
              ("ThroughputMbps", "ThroughputCILow", "ThroughputCIHigh", "Scheduled goodput (Mbps)"),
              ("LatencyUs", "LatencyCILow", "LatencyCIHigh", "Receiver processing (us)")]
    colors = {"LS": "#0072BD", "LMMSE": "#D95319", "ONNX": "#EDB120"}
    output.mkdir(parents=True, exist_ok=True)
    for bandwidth, profile, doppler in groups:
        path = output / f"{bandwidth:g}MHz_{profile}_{doppler:g}Hz.png"
        if skip_existing and path.is_file():
            continue
        selected = [r for r in rows if float(r["BandwidthMHz"]) == bandwidth
                    and r["Profile"] == profile and float(r["DopplerHz"]) == doppler]
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
        for ax, (value, lo, hi, ylabel) in zip(axes.flat, panels):
            for algorithm, color in colors.items():
                samples = sorted((r for r in selected if r["Algorithm"] == algorithm),
                                 key=lambda r: float(r["SNRdB"]))
                x = np.array([float(r["SNRdB"]) for r in samples])
                y = np.array([float(r[value]) for r in samples])
                lower = np.array([float(r[lo]) for r in samples])
                upper = np.array([float(r[hi]) for r in samples])
                ax.errorbar(x, y, yerr=np.maximum(np.stack([y-lower, upper-y]), 0),
                            fmt="-o", capsize=3, linewidth=1.2, color=color, label=algorithm)
            ax.set(xlabel="SNR per RE (dB)", ylabel=ylabel)
            if value == "BLER":
                ax.set_ylim(0, 1)
            ax.grid(alpha=.3)
            ax.legend(fontsize=9)
        n = selected[0]["NumTrials"]
        fig.suptitle(f"{bandwidth:g} MHz | {profile} | {doppler:g} Hz | "
                     f"{confidence:.0%} CI | n = {n} seeds")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Rendered {path.name}", flush=True)


def render_rb(rows, output: Path, confidence: float, skip_existing: bool):
    """One diagram, one row per allocation; no per-scenario file proliferation."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "rb_comparison.png"
    if skip_existing and path.is_file():
        return
    rbs = sorted({int(r["RB"]) for r in rows})
    colors = {"LS": "#0072BD", "LMMSE": "#D95319", "best_student.onnx": "#159947"}
    fig, axes = plt.subplots(len(rbs), 3, figsize=(13, 2.7 * len(rbs)),
                             squeeze=False, layout="constrained")
    for rb, row_axes in zip(rbs, axes):
        selected = [r for r in rows if int(r["RB"]) == rb]
        for algorithm, color in colors.items():
            samples = sorted((r for r in selected if r["Algorithm"] == algorithm),
                             key=lambda r: float(r["SNRdB"]))
            if not samples:
                raise ValueError(f"Missing {algorithm} at {rb} RB")
            snr = np.array([float(r["SNRdB"]) for r in samples])
            for ax, field in zip(row_axes, ("NMSEDb", "BLER", "EstimatorUs")):
                values = np.array([float(r[field]) for r in samples])
                if field == "BLER":
                    low = np.array([float(r["BLERCILow"]) for r in samples])
                    high = np.array([float(r["BLERCIHigh"]) for r in samples])
                    ax.errorbar(snr, values, yerr=np.maximum([values-low, high-values], 0),
                                fmt={"LS": "-x", "LMMSE": "--s", "best_student.onnx": ":o"}[algorithm],
                                markersize=7 if algorithm == "LMMSE" else 4,
                                markerfacecolor="none" if algorithm == "LMMSE" else color,
                                color=color, capsize=3, label=algorithm)
                else:
                    ax.plot(snr, values, "-o", color=color, label=algorithm)
        for ax, label in zip(row_axes, ("NMSE (dB), lower is better", "BLER, lower is better",
                                        "Estimator mean (us), lower is better")):
            ax.set(xlabel="SNR per RE (dB)", ylabel=label,
                   title=f"{rb} RB / {12*rb} subcarriers")
            ax.grid(alpha=.25)
        row_axes[1].set_ylim(-.03, 1.03)
        row_axes[2].set_yscale("log")
        if rb == rbs[0]:
            for ax in row_axes:
                ax.legend(fontsize=8)
    n = ",".join(map(str, sorted({int(r["NumTrials"]) for r in rows})))
    fig.suptitle(f"PUSCH allocation sweep in a fixed 100-RB cell | n={n} seeds/point\n"
                 f"Paired payload/channel/noise | BLER {confidence:.0%} CI | "
                 "student timing includes MATLAB/Python transfer", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Rendered {path}", flush=True)


def render_robustness(rows, output: Path, confidence: float, skip_existing: bool):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "robustness.png"
    if skip_existing and path.is_file():
        return
    cases = ["Matched", "Noise+6dB", "Doppler stale", "PDP narrow", "PDP shift", "Joint stale"]
    labels = ["Correct", "SNR+6", "fd stale", "EPA prior", "ETU shift", "Joint"]
    colors = {"LS": "#0072BD", "LMMSE": "#D95319", "best_student.onnx": "#159947", "LMMSE oracle": "#777777"}
    markers = {"LS": "x", "LMMSE": "s", "best_student.onnx": "o", "LMMSE oracle": "D"}
    names = {"LS": "LS", "LMMSE": "LMMSE estimated", "best_student.onnx": "Student", "LMMSE oracle": "LMMSE oracle"}
    rbs = sorted({int(r["RB"]) for r in rows})
    snrs = sorted({float(r["SNRdB"]) for r in rows})
    reference_snrs = (min(snrs, key=lambda n: abs(n-10)), min(snrs, key=lambda n: abs(n-5)))
    fig, axes = plt.subplots(len(rbs), 2, figsize=(13, 2.6*len(rbs)), squeeze=False, layout="constrained")
    for rb, row_axes in zip(rbs, axes):
        for column, (field, snr) in enumerate(zip(("NMSEDb", "BLER"), reference_snrs)):
            ax = row_axes[column]
            for index, (algorithm, color) in enumerate(colors.items()):
                selected = [next(r for r in rows if int(r["RB"]) == rb and r["Scenario"] == case
                                 and r["Algorithm"] == algorithm and float(r["SNRdB"]) == snr) for case in cases]
                values = np.array([float(r[field]) for r in selected])
                positions = np.arange(len(cases)) + (index-1.5)*.13
                options = dict(fmt=markers[algorithm], color=color, capsize=2, markersize=5,
                               label=names[algorithm], markerfacecolor="none" if algorithm == "LMMSE oracle" else color)
                if field == "BLER":
                    lower = np.array([float(r["BLERCILow"]) for r in selected])
                    upper = np.array([float(r["BLERCIHigh"]) for r in selected])
                    ax.errorbar(positions, values, yerr=np.maximum([values-lower, upper-values], 0), **options)
                    ax.set_ylim(-.03, 1.03)
                else:
                    ax.errorbar(positions, values, **options)
            ax.set_xticks(np.arange(len(cases)), labels)
            ax.set(title=f"{rb} RB | SNR {snr:g} dB", ylabel="NMSE (dB), lower is better" if field == "NMSEDb" else "BLER, lower is better")
            ax.grid(alpha=.25)
    count = rows[0]["NumTrials"]
    fig.suptitle(f"Statistics mismatch / channel shift | {count} paired seeds/point | BLER {confidence:.0%} CI\n"
                 "Student and LMMSE estimated share imperfect SNR/Doppler; oracle uses true statistics", fontsize=11, y=.998)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(.5, .972), ncol=4, fontsize=9)
    fig.get_layout_engine().set(rect=(0, 0, 1, .945))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Rendered {path}", flush=True)


def render_direct_latency(rows, direct: Path, output: Path, skip_existing: bool):
    path = output / "direct_latency.png"
    if skip_existing and path.is_file():
        return
    with direct.open(newline="", encoding="utf-8") as stream:
        native = sorted(csv.DictReader(stream), key=lambda r: int(r["RB"]))
    rbs = [int(r["RB"]) for r in native]
    mean = np.array([float(r["NativeMeanUs"]) for r in native])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
    for algorithm, color in (("LS", "#0072BD"), ("LMMSE", "#D95319")):
        values = [np.mean([float(r["EstimatorUs"]) for r in rows if int(r["RB"]) == rb
                           and r["Scenario"] == "Matched" and r["Algorithm"] == algorithm]) for rb in rbs]
        axes[0].plot(rbs, values, "-o", color=color, label=f"{algorithm} cached estimator")
    axes[0].plot(rbs, mean, "-o", color="#159947", label="ONNX session mean")
    axes[0].plot(rbs, [float(r["NativeP95Us"]) for r in native], "--", color="#159947", label="ONNX session p95")
    axes[0].set_title("Computation timing (setup excluded)")
    bridge = [np.mean([float(r["EstimatorUs"]) for r in rows if int(r["RB"]) == rb
                       and r["Scenario"] == "Matched" and r["Algorithm"] == "best_student.onnx"]) for rb in rbs]
    axes[1].plot(rbs, mean, "-o", label="ONNX session only")
    axes[1].plot(rbs, [float(r["PythonBridgeMeanUs"]) for r in native], "--o", label="Python wrapper, no IPC")
    axes[1].plot(rbs, bridge, "-s", label="MATLAB-Python estimator incl. IPC")
    axes[1].set_title("ONNX timing scopes")
    for ax in axes:
        ax.set(xlabel="Allocated RB", ylabel="Mean time (us), log scale", yscale="log", xticks=rbs)
        ax.grid(alpha=.25)
        ax.legend(fontsize=9)
    fig.suptitle(f"Standalone Python | real saved tensors | {native[0]['Runs']} warmed runs/RB | "
                 "CPU, batch 1, one thread\nONNX core excludes physical-feature preparation; LMMSE excludes factorization", fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Rendered {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--confidence", type=float, default=.95)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    render(args.summary, args.output, args.confidence, args.skip_existing)
