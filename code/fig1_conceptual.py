#!/usr/bin/env python3
"""Generate Figure 1: alternating-cycle decomposition and KL bar chart."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.serif": ["STIXGeneral", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8.2,
    "axes.titlesize": 8.2,
})

OUT_DIR = Path.cwd()


def draw_panel(
    ax,
    mstar_edges,
    alt_edges=None,
    highlight_cycle=None,
    shade_top=False,
    block_labels=False,
    title="",
    subtitle="",
):
    alt_edges = alt_edges or []
    highlight_cycle = highlight_cycle or []

    left_x, right_x = 0.0, 1.05
    y = np.array([0.92, 0.63, 0.31, 0.02])

    ALT_GRAY = "0.42"
    DASH = (0, (3.5, 1.8))

    if shade_top:
        box = FancyBboxPatch(
            (-0.07, 0.56),
            1.19,
            0.43,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor="0.93",
            edgecolor="0.62",
            linewidth=0.7,
            zorder=0,
        )
        ax.add_patch(box)

    for i, j in [(0, 1), (1, 0), (2, 3), (3, 2)]:
        ax.plot([left_x, right_x], [y[i], y[j]], color="0.84", lw=0.65, zorder=1)

    for i, j in mstar_edges:
        ax.plot([left_x, right_x], [y[i], y[j]], color="black", lw=1.65, zorder=2)

    for i, j in alt_edges:
        ax.plot([left_x, right_x], [y[i], y[j]], color=ALT_GRAY, lw=1.45, linestyle=DASH, zorder=2.5)

    for i, j, sign in highlight_cycle:
        if sign == +1:
            ax.plot([left_x, right_x], [y[i], y[j]], color="black", lw=2.3, zorder=3.5)
        else:
            ax.plot([left_x, right_x], [y[i], y[j]], color="0.20", lw=1.9, linestyle=(0, (4.2, 1.8)), zorder=3.5)

    for idx in range(4):
        ax.add_patch(Circle((left_x, y[idx]), 0.042, color="black", zorder=4))
        ax.add_patch(Circle((right_x, y[idx]), 0.042, color="black", zorder=4))
        ax.text(left_x - 0.13, y[idx], rf"$\ell_{idx+1}$", ha="right", va="center", fontsize=7.8)
        ax.text(right_x + 0.13, y[idx], rf"$r_{idx+1}$", ha="left", va="center", fontsize=7.8)

    if block_labels:
        ax.text(0.525, 1.00, r"$C_1\ (\Delta_1=1)$", ha="center", va="bottom", fontsize=7.3, color="0.12")
        ax.text(0.525, 0.39, r"$C_2\ (\Delta_2=3)$", ha="center", va="bottom", fontsize=7.3, color="0.32")

    ax.set_xlim(-0.36, 1.42)
    ax.set_ylim(-0.22, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8.1, pad=2.5, fontweight="bold")
    if subtitle:
        ax.text(0.525, -0.02, subtitle, ha="center", va="top", fontsize=7.3, color="0.15")


def main() -> None:
    fig = plt.figure(figsize=(3.32, 1.66))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.85], hspace=0.28, wspace=0.10)

    mstar = [(i, i) for i in range(4)]

    ax0 = fig.add_subplot(gs[0, 0])
    draw_panel(ax0, mstar_edges=mstar, title=r"(a) Optimal $M^{\star}$", subtitle=r"all $q_e = 1/2$")

    ax1 = fig.add_subplot(gs[0, 1])
    draw_panel(
        ax1,
        mstar_edges=mstar,
        alt_edges=[(0, 1), (1, 0), (2, 3), (3, 2)],
        block_labels=True,
        title=r"(b) Rival $M$",
        subtitle=r"flips $C_1$ & $C_2$",
    )

    ax2 = fig.add_subplot(gs[0, 2])
    draw_panel(
        ax2,
        mstar_edges=mstar,
        highlight_cycle=[(0, 0, +1), (0, 1, -1), (1, 1, +1), (1, 0, -1)],
        shade_top=True,
        title=r"(c) Single cycle $C_1$",
        subtitle=r"hardest confusion",
    )

    legend_handles = [
        Line2D([0], [0], color="black", lw=1.65, label=r"$M^{\star}$ edge"),
        Line2D([0], [0], color="0.42", lw=1.45, linestyle=(0, (3.5, 1.8)), label=r"swapped edge"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.52, 0.455),
        fontsize=7.3,
        handlelength=2.0,
        columnspacing=1.6,
    )

    ax_bar = fig.add_subplot(gs[1, :])
    pos_box = ax_bar.get_position()
    ax_bar.set_position([pos_box.x0 + 0.23, pos_box.y0 + 0.03, pos_box.width - 0.25, pos_box.height - 0.12])

    labels = [r"Flip $C_1$ only", r"Flip $C_1$ & $C_2$", r"Flip $C_2$ only"]
    values = [1 / 16, 1 / 2, 9 / 16]
    annots = [
        r"$\mathbf{1/16}$ ($\Delta{=}1, V{=}8$; hardest)",
        r"$1/2$ ($\Delta{=}4, V{=}16$)",
        r"$9/16$ ($\Delta{=}3, V{=}8$)",
    ]
    colors = ["0.08", "0.62", "0.62"]
    edges = ["black", "0.38", "0.38"]

    y_pos = np.arange(len(labels))
    ax_bar.barh(y_pos, values, height=0.52, color=colors, edgecolor=edges, linewidth=0.6, zorder=3)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=7.3)
    ax_bar.set_ylim(2.50, -0.55)
    for tick_lbl, is_first in zip(ax_bar.get_yticklabels(), [True, False, False]):
        if is_first:
            tick_lbl.set_fontweight("bold")

    ax_bar.set_xlim(0.0, 1.0)
    ax_bar.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_bar.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=6.9)
    ax_bar.tick_params(axis="x", length=2.4, width=0.6, pad=1.5)
    ax_bar.tick_params(axis="y", length=0, pad=4)
    ax_bar.grid(axis="x", linestyle=":", linewidth=0.5, color="0.80", zorder=0)

    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_linewidth(0.7)
    ax_bar.spines["bottom"].set_linewidth(0.7)

    for yp, val, txt, is_min in zip(y_pos, values, annots, [True, False, False]):
        ax_bar.text(
            val + 0.02,
            yp,
            txt,
            va="center",
            ha="left",
            fontsize=7.0,
            color="black" if is_min else "0.18",
        )

    fig.text(
        0.50,
        0.345,
        r"(d) Gaussian KL cost $\Delta^2 / (2 V(q))$ (smaller = harder)",
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
    )

    out_pdf = OUT_DIR / "fig1_conceptual.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    if shutil.which("gs"):
        tmp_pdf = out_pdf.with_suffix(".outlined.pdf")
        subprocess.run(
            ["gs", "-q", "-o", str(tmp_pdf), "-dNoOutputFonts", "-dCompatibilityLevel=1.4", "-sDEVICE=pdfwrite", str(out_pdf)],
            check=True,
        )
        tmp_pdf.replace(out_pdf)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
