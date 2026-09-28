"""Visual comparison of raw and sample-wise RMS-normalized LS channel inputs.

Run:
    python artifacts/compare_ls_normalization.py

The figure is saved next to this script as ``ls_normalization_comparison.png``.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without requiring Tk or another GUI backend.
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


BLUE = "#2563EB"
ORANGE = "#F97316"
NAVY = "#0F172A"
SLATE = "#475569"
LIGHT_BLUE = "#EFF6FF"
LIGHT_ORANGE = "#FFF7ED"


def rms(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Root-mean-square magnitude, valid for real or complex arrays."""
    return np.sqrt(np.mean(np.abs(x) ** 2, axis=axis, keepdims=keepdims))


def add_card(ax, x, y, w, h, facecolor, title, body, title_color):
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.2,
        edgecolor=title_color,
        facecolor=facecolor,
        transform=ax.transAxes,
    )
    ax.add_patch(card)
    ax.text(x + 0.025, y + h - 0.025, title, transform=ax.transAxes,
            fontsize=10.5, fontweight="bold", color=title_color, va="top")
    ax.text(x + 0.025, y + h - 0.075, body, transform=ax.transAxes,
            fontsize=8.2, color=NAVY, va="top")


def main() -> None:
    rng = np.random.default_rng(7)

    # Synthetic LS estimates: low-SNR samples acquire much larger RMS values.
    snr_db = np.linspace(-15, 25, 90)
    n_features = 256
    channel = (rng.normal(size=(snr_db.size, n_features))
               + 1j * rng.normal(size=(snr_db.size, n_features))) / np.sqrt(2)
    noise_sigma = 2.8 * 10 ** (-snr_db[:, None] / 20)
    noise = noise_sigma * (
        rng.normal(size=channel.shape) + 1j * rng.normal(size=channel.shape)
    ) / np.sqrt(2)
    h_ls = channel + noise
    h_norm = h_ls / np.maximum(rms(h_ls, axis=1, keepdims=True), 1e-12)
    raw_power = rms(h_ls, axis=1)
    normalized_power = rms(h_norm, axis=1)

    fig = plt.figure(figsize=(15, 9), facecolor="#F8FAFC")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.25], hspace=0.20, wspace=0.16)

    # Top: two-column conceptual comparison.
    ax_text = fig.add_subplot(grid[0, :])
    ax_text.axis("off")
    ax_text.text(0.5, 1.08, "Raw vs. Sample-wise RMS-normalized $H_{LS}$",
                 ha="center", va="top", fontsize=22, fontweight="bold", color=NAVY,
                 transform=ax_text.transAxes)
    ax_text.text(0.5, 0.99,
                 r"Normalization:  $\widetilde{H}=H/\mathrm{RMS}(H)$  (computed independently per sample)",
                 ha="center", va="top", fontsize=12, color=SLATE, transform=ax_text.transAxes)

    ax_text.text(0.255, 0.87, r"Raw / unnormalized $H_{LS}$", ha="center",
                 fontsize=15, fontweight="bold", color=ORANGE, transform=ax_text.transAxes)
    ax_text.text(0.745, 0.87, r"Sample-wise RMS normalized $\widetilde{H}$", ha="center",
                 fontsize=15, fontweight="bold", color=BLUE, transform=ax_text.transAxes)

    rows = [
        ("Input power", "Swells at low SNR ($1.0 \\rightarrow 3.5+$)", "Strictly 1.0 for every sample"),
        ("Gradient scale", "Dominated by noisy low-SNR samples", "Balanced across all SNR regimes"),
        ("Loss landscape", "Ill-conditioned; oscillating optimization", "Well-conditioned bowl; fast convergence"),
        ("Inter-sample bias", "Risk of noise leakage across mini-batches", "100% per-sample isolation"),
        ("Physical alignment", "Learns absolute noise scale", "Natural MMSE-like attenuation"),
    ]
    y_positions = [0.69, 0.53, 0.37, 0.21, 0.05]
    for y, (label, raw, norm) in zip(y_positions, rows):
        ax_text.text(0.02, y + 0.07, label.upper(), transform=ax_text.transAxes,
                     fontsize=8.1, fontweight="bold", color=SLATE, va="center")
        add_card(ax_text, 0.13, y, 0.35, 0.13, LIGHT_ORANGE, label, raw, ORANGE)
        add_card(ax_text, 0.52, y, 0.35, 0.13, LIGHT_BLUE, label, norm, BLUE)

    # Bottom-left: input scale by SNR.
    ax_power = fig.add_subplot(grid[1, 0])
    ax_power.plot(snr_db, raw_power, color=ORANGE, lw=2.6, label=r"Raw $H_{LS}$")
    ax_power.plot(snr_db, normalized_power, color=BLUE, lw=2.6,
                  label=r"Normalized $\widetilde{H}$")
    ax_power.axhline(1.0, color=BLUE, ls="--", alpha=0.35)
    ax_power.fill_between(snr_db, 0, raw_power, color=ORANGE, alpha=0.08)
    ax_power.set_title("Input RMS across SNR", fontsize=14, fontweight="bold", color=NAVY)
    ax_power.set_xlabel("SNR (dB)")
    ax_power.set_ylabel("Per-sample RMS")
    ax_power.set_ylim(0, max(4.2, raw_power.max() * 1.08))
    ax_power.grid(alpha=0.22)
    ax_power.legend(frameon=False)
    ax_power.annotate("Low-SNR samples dominate scale", xy=(snr_db[5], raw_power[5]),
                      xytext=(-3, raw_power.max() * 0.83),
                      arrowprops=dict(arrowstyle="->", color=ORANGE), color=ORANGE)

    # Bottom-right: schematic loss contours; anisotropy illustrates conditioning.
    ax_loss = fig.add_subplot(grid[1, 1])
    x = np.linspace(-2.6, 2.6, 250)
    y = np.linspace(-2.6, 2.6, 250)
    xx, yy = np.meshgrid(x, y)
    raw_loss = 0.12 * xx**2 + 3.5 * yy**2
    norm_loss = xx**2 + yy**2
    levels = [0.3, 0.7, 1.3, 2.2, 3.5, 5.2, 7.5]
    ax_loss.contour(xx - 1.25, yy, raw_loss, levels=levels, colors=ORANGE, linewidths=1.5)
    ax_loss.contour(xx + 1.35, yy, norm_loss, levels=levels, colors=BLUE, linewidths=1.5)
    ax_loss.text(-1.25, 2.35, "Raw: narrow ravine", ha="center", color=ORANGE,
                 fontsize=11, fontweight="bold")
    ax_loss.text(1.35, 2.35, "Normalized: balanced bowl", ha="center", color=BLUE,
                 fontsize=11, fontweight="bold")
    ax_loss.scatter([-1.25, 1.35], [0, 0], c=[ORANGE, BLUE], s=38, zorder=4)
    ax_loss.set_title("Schematic optimization geometry", fontsize=14,
                      fontweight="bold", color=NAVY)
    ax_loss.set_xlabel("Parameter direction 1")
    ax_loss.set_ylabel("Parameter direction 2")
    ax_loss.set_aspect("equal")
    ax_loss.grid(alpha=0.15)

    for ax in (ax_power, ax_loss):
        ax.spines[["top", "right"]].set_visible(False)

    fig.subplots_adjust(top=0.94, bottom=0.08, left=0.07, right=0.97)
    output = Path(__file__).with_name("ls_normalization_comparison.png")
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved figure to: {output.resolve()}")
    plt.close(fig)


if __name__ == "__main__":
    main()
