#!/usr/bin/env python3
"""Generate Figure 1: alternating-cycle decomposition and KL cost reduction."""
from __future__ import annotations

from pathlib import Path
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
    "font.size": 8.4,
    "axes.titlesize": 8.4,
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

    # Allowed off-diagonal edges inside each 2x2 block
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
        ax.text(left_x - 0.13, y[idx], rf"$\ell_{idx+1}$", ha="right", va="center", fontsize=7.9)
        ax.text(right_x + 0.13, y[idx], rf"$r_{idx+1}$", ha="left", va="center", fontsize=7.9)

    if block_labels:
        ax.text(0.525, 1.00, r"$C_1\ (\Delta_1=1)$", ha="center", va="bottom", fontsize=7.4, color="0.12")
        ax.text(0.525, 0.39, r"$C_2\ (\Delta_2=3)$", ha="center", va="bottom", fontsize=7.4, color="0.32")

    ax.set_xlim(-0.36, 1.42)
    ax.set_ylim(-0.22, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8.3, pad=3, fontweight="bold")
    if subtitle:
        ax.text(0.525, -0.11, subtitle, ha="center", va="top", fontsize=7.6, color="0.15")


def main() -> None:
    fig = plt.figure(figsize=(3.32, 2.04))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.26, 0.84], hspace=0.02, wspace=0.10)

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

    # Bottom panel: clean legend strip + mini comparison table
    ax_bar = fig.add_subplot(gs[1, :])
    ax_bar.set_xlim(0.0, 1.0)
    ax_bar.set_ylim(-0.08, 1.12)
    ax_bar.axis("off")

    legend_handles = [
        Line2D([0], [0], color="black", lw=1.65, label=r"$M^{\star}$ edge"),
        Line2D([0], [0], color="0.42", lw=1.45, linestyle=(0, (3.5, 1.8)), label=r"swapped edge"),
    ]
    ax_bar.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.04),
        fontsize=7.7,
        handlelength=2.0,
        columnspacing=1.6,
    )

    # Table rules & centered numeric columns
    y_top_rule = 0.80
    y_hdr = 0.67
    y_mid_rule = 0.55
    y_rows = [0.43, 0.23, 0.03]
    y_bot_rule = -0.07

    x_name = 0.02
    x_gap = 0.39
    x_vq = 0.53
    x_kl = 0.68
    bar_x0 = 0.79
    bar_max_w = 0.185

    ax_bar.plot([0.01, 0.99], [y_top_rule, y_top_rule], color="black", lw=0.8)
    ax_bar.text(x_name, y_hdr, "Competitor", ha="left", va="center", fontsize=7.5, fontweight="bold")
    ax_bar.text(x_gap, y_hdr, r"Gap $\Delta$", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax_bar.text(x_vq, y_hdr, r"$V(q)$", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax_bar.text(x_kl, y_hdr, "KL cost", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax_bar.text(bar_x0 + bar_max_w / 2, y_hdr, "smaller = harder", ha="center", va="center", fontsize=6.7, style="italic", color="0.25")
    ax_bar.plot([0.01, 0.99], [y_mid_rule, y_mid_rule], color="black", lw=0.5)

    # Highlight winning hardest row (Flip C1 only)
    row_hl = FancyBboxPatch(
        (0.01, 0.335),
        0.98,
        0.19,
        boxstyle="square,pad=0.0",
        facecolor="0.92",
        edgecolor="none",
        zorder=0,
    )
    ax_bar.add_patch(row_hl)

    rows = [
        (r"Flip $C_1$ only", r"$1$", r"$8$", r"$\mathbf{1/16}$", 1 / 16, True),
        (r"Flip $C_1$ & $C_2$", r"$4$", r"$16$", r"$1/2$", 1 / 2, False),
        (r"Flip $C_2$ only", r"$3$", r"$8$", r"$9/16$", 9 / 16, False),
    ]
    max_kl = 9 / 16

    for y_r, (name, gap, vq, kl_txt, kl_val, is_min) in zip(y_rows, rows):
        weight = "bold" if is_min else "normal"
        ax_bar.text(x_name, y_r, name, ha="left", va="center", fontsize=7.5, fontweight=weight)
        ax_bar.text(x_gap, y_r, gap, ha="center", va="center", fontsize=7.5, fontweight=weight)
        ax_bar.text(x_vq, y_r, vq, ha="center", va="center", fontsize=7.5, fontweight=weight)
        ax_bar.text(x_kl, y_r, kl_txt, ha="center", va="center", fontsize=7.5, fontweight=weight)
        w = bar_max_w * (kl_val / max_kl)
        rect = FancyBboxPatch(
            (bar_x0, y_r - 0.042),
            w,
            0.084,
            boxstyle="square,pad=0.0",
            facecolor="black" if is_min else "0.62",
            edgecolor="black" if is_min else "0.42",
            lw=0.5,
            zorder=2,
        )
        ax_bar.add_patch(rect)

    ax_bar.plot([0.01, 0.99], [y_bot_rule, y_bot_rule], color="black", lw=0.8)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.02)
    out_pdf = OUT_DIR / "fig1_conceptual.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    import shutil, subprocess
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
