"""Illustrate loss conditioning and activation saturation.

Run:
    python artifacts/loss_conditioning_and_saturation.py

Output:
    artifacts/loss_conditioning_and_saturation.png

This is a conceptual illustration, not a benchmark from a trained model.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


NAVY = "#0F172A"
SLATE = "#475569"
ORANGE = "#F97316"
BLUE = "#2563EB"
GREEN = "#16A34A"
PALE_ORANGE = "#FFF7ED"
PALE_BLUE = "#EFF6FF"


def gradient_descent_path(
    hessian: np.ndarray,
    start: np.ndarray,
    learning_rate: float,
    steps: int,
) -> np.ndarray:
    """Return gradient-descent iterates for L(w) = 1/2 w^T H w."""
    point = start.astype(float).copy()
    path = [point.copy()]
    for _ in range(steps):
        point -= learning_rate * (hessian @ point)
        path.append(point.copy())
    return np.asarray(path)


def draw_loss_panel(
    ax: plt.Axes,
    hessian: np.ndarray,
    path: np.ndarray,
    title: str,
    subtitle: str,
    color: str,
    facecolor: str,
) -> None:
    x = np.linspace(-3.2, 3.2, 420)
    y = np.linspace(-3.2, 3.2, 420)
    xx, yy = np.meshgrid(x, y)
    points = np.stack([xx, yy], axis=-1)
    loss = 0.5 * np.einsum("...i,ij,...j->...", points, hessian, points)

    positive = loss[loss > 0]
    levels = np.geomspace(max(positive.min(), 0.03), np.percentile(loss, 68), 10)
    ax.set_facecolor(facecolor)
    ax.contour(xx, yy, loss, levels=levels, colors=color, linewidths=1.2, alpha=0.82)
    ax.plot(path[:, 0], path[:, 1], "o-", color=NAVY, lw=1.8, ms=3.5,
            markerfacecolor="white", markeredgewidth=1.1, zorder=5)
    ax.scatter(path[0, 0], path[0, 1], s=75, color=ORANGE, edgecolor="white",
               linewidth=1.2, zorder=6, label="Start")
    ax.scatter(0, 0, s=105, marker="*", color=GREEN, edgecolor="white",
               linewidth=0.8, zorder=6, label="Minimum")
    ax.annotate("start", path[0], xytext=(7, 8), textcoords="offset points",
                fontsize=8.5, color=SLATE)
    ax.annotate("minimum", (0, 0), xytext=(7, -14), textcoords="offset points",
                fontsize=8.5, color=GREEN)
    ax.set_title(title, fontsize=14, fontweight="bold", color=color, pad=15)
    ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9.2, color=SLATE)
    ax.set_xlabel(r"parameter $w_1$")
    ax.set_ylabel(r"parameter $w_2$")
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_aspect("equal")
    ax.grid(alpha=0.12)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    fig = plt.figure(figsize=(17, 6.8), facecolor="#F8FAFC")
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.18], wspace=0.27)

    # Strongly unequal curvature: one learning rate produces wall-to-wall oscillation.
    raw_hessian = np.diag([0.35, 8.0])
    raw_path = gradient_descent_path(
        raw_hessian, start=np.array([-2.7, 2.5]), learning_rate=0.235, steps=22
    )

    # Similar curvature in every direction: the same optimizer can move directly inward.
    normalized_hessian = np.diag([1.1, 1.0])
    normalized_path = gradient_descent_path(
        normalized_hessian, start=np.array([-2.7, 2.5]), learning_rate=0.34, steps=12
    )

    ax_raw = fig.add_subplot(grid[0, 0])
    draw_loss_panel(
        ax_raw,
        raw_hessian,
        raw_path,
        "Unnormalized inputs",
        "High condition number → zig-zag updates",
        ORANGE,
        PALE_ORANGE,
    )
    ax_raw.annotate(
        "Updates bounce between\nsteep valley walls",
        xy=raw_path[5],
        xytext=(-2.8, -2.15),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.5),
        fontsize=9.5,
        color=ORANGE,
        fontweight="bold",
    )

    ax_norm = fig.add_subplot(grid[0, 1])
    draw_loss_panel(
        ax_norm,
        normalized_hessian,
        normalized_path,
        "Sample-wise RMS normalized",
        "Similar curvature → direct, stable updates",
        BLUE,
        PALE_BLUE,
    )
    ax_norm.annotate(
        "A unified learning rate\nworks in both directions",
        xy=normalized_path[3],
        xytext=(-2.7, -2.0),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.5),
        fontsize=9.5,
        color=BLUE,
        fontweight="bold",
    )

    # Tanh and its derivative illustrate active and saturated pre-activation regimes.
    ax_act = fig.add_subplot(grid[0, 2])
    z = np.linspace(-6, 6, 800)
    tanh_z = np.tanh(z)
    tanh_grad = 1.0 - tanh_z**2

    ax_act.set_facecolor("#FFFFFF")
    ax_act.axvspan(-2, 2, color=BLUE, alpha=0.10, label=r"Typical target band $[-2,2]$")
    ax_act.axvspan(-6, -3, color=ORANGE, alpha=0.08)
    ax_act.axvspan(3, 6, color=ORANGE, alpha=0.08)
    ax_act.plot(z, tanh_z, color=BLUE, lw=2.5, label=r"activation: $\tanh(z)$")
    ax_act.plot(z, tanh_grad, color=GREEN, lw=2.5, label=r"gradient: $1-\tanh^2(z)$")
    ax_act.axhline(0, color=SLATE, lw=0.8, alpha=0.5)
    ax_act.axvline(0, color=SLATE, lw=0.8, alpha=0.35)
    ax_act.annotate(
        "active regime\nuseful gradients",
        xy=(0.8, 1 - np.tanh(0.8) ** 2),
        xytext=(-1.8, 0.25),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4),
        color=GREEN,
        fontsize=9.5,
        fontweight="bold",
    )
    ax_act.annotate(
        "saturation\nvanishing gradient",
        xy=(4.1, 1 - np.tanh(4.1) ** 2),
        xytext=(3.0, 0.42),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4),
        color=ORANGE,
        fontsize=9.5,
        fontweight="bold",
    )
    ax_act.text(
        0.5,
        0.03,
        "For ReLU-family units, controlled scale also\nreduces extreme activations and dead-unit risk.",
        transform=ax_act.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        color=SLATE,
        bbox=dict(boxstyle="round,pad=0.45", fc="#F1F5F9", ec="#CBD5E1"),
    )
    ax_act.set_title("Activation and gradient regime", fontsize=14,
                     fontweight="bold", color=NAVY, pad=15)
    ax_act.text(0.5, 1.015, "Controlled pre-activation scale limits saturation",
                transform=ax_act.transAxes, ha="center", va="bottom",
                fontsize=9.2, color=SLATE)
    ax_act.set_xlabel(r"pre-activation $z$")
    ax_act.set_ylabel("activation / local gradient")
    ax_act.set_xlim(-6, 6)
    ax_act.set_ylim(-1.12, 1.12)
    ax_act.grid(alpha=0.17)
    ax_act.legend(loc="lower left", bbox_to_anchor=(0.02, 0.16), frameon=False, fontsize=9)
    ax_act.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "RMS normalization conditions the loss landscape and limits saturation",
        fontsize=20,
        fontweight="bold",
        color=NAVY,
        y=0.985,
    )
    fig.text(
        0.5,
        0.02,
        "Conceptual illustration: exact geometry and activation statistics depend on the model, data, and initialization.",
        ha="center",
        fontsize=9,
        color=SLATE,
    )
    fig.subplots_adjust(top=0.85, bottom=0.11, left=0.055, right=0.98)

    output = Path(__file__).with_name("loss_conditioning_and_saturation.png")
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved figure to: {output.resolve()}")


if __name__ == "__main__":
    main()
