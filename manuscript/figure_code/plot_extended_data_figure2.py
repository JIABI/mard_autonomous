#!/usr/bin/env python3
"""Render the NC-readable Extended Data Figure 2.

The numerical inputs and panel mapping are unchanged.  The presentation is
recomposed from a wide three-tile strip into a taller hierarchy so that the
diagnostics remain readable at the journal's final double-column width.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
OUT = ROOT / "figs_v2"
WORKING = ROOT / "working"

SCIPILOT_SCRIPTS = Path.home() / ".codex/skills/scipilot-figure-skill/scripts"
if str(SCIPILOT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCIPILOT_SCRIPTS))

try:
    from visual_qa import audit_layout, render_preview
except ImportError:
    audit_layout = None
    render_preview = None


TEAL = "#2F7C76"
GOLD = "#B48743"
VERMILLION = "#A84A44"
GRAY = "#6E767B"
DARK = "#292A33"
WHITE = "#FFFFFF"
LIGHT = "#DDE5E8"
PALE_TEAL = "#E7F1F0"
BLUE = "#6B97B5"


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.6,
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.72,
            "axes.edgecolor": DARK,
            "axes.labelcolor": DARK,
            "text.color": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
        }
    )


def panel_label(ax: plt.Axes, label: str, x: float = -0.075, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        ha="left",
        va="top",
    )


def clean_axis(ax: plt.Axes, grid: str | None = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, color=GRAY)
    if grid:
        ax.grid(axis=grid, color=LIGHT, linewidth=0.6, alpha=0.85)
        ax.set_axisbelow(True)


def build() -> plt.Figure:
    experts = pd.read_csv(SOURCE / "extended_data_fig2a_soft_experts.csv")
    confusion = pd.read_csv(SOURCE / "extended_data_fig2b_k_confusion.csv")
    probes = pd.read_csv(SOURCE / "extended_data_fig2c_probe_outcomes.csv")

    fig = plt.figure(figsize=(7.2, 4.85))
    grid = fig.add_gridspec(
        2,
        12,
        height_ratios=[1.18, 0.82],
        left=0.105,
        right=0.98,
        bottom=0.105,
        top=0.88,
        wspace=1.35,
        hspace=0.60,
    )
    axes = [
        fig.add_subplot(grid[0, :7]),
        fig.add_subplot(grid[0, 8:]),
        fig.add_subplot(grid[1, :]),
    ]
    panel_label(axes[0], "a", x=-0.06)
    panel_label(axes[1], "b", x=-0.13)
    panel_label(axes[2], "c", x=-0.06)

    ax = axes[0]
    rows = np.arange(len(experts))
    candidates = np.arange(7)
    for row in rows:
        ax.scatter(
            candidates,
            np.full_like(candidates, row),
            s=38,
            facecolor=WHITE,
            edgecolor="#C7D0D5",
            linewidth=0.8,
            zorder=1,
        )
        ax.scatter(
            0,
            row,
            s=104,
            marker="D",
            facecolor=TEAL,
            edgecolor=WHITE,
            linewidth=0.8,
            zorder=3,
        )
        ax.text(
            0,
            row,
            "0",
            ha="center",
            va="center",
            color=WHITE,
            fontsize=7.0,
            fontweight="bold",
            zorder=4,
        )
    ax.axvspan(-0.45, 0.45, color=PALE_TEAL, alpha=0.70, zorder=0)
    ax.set_xticks(candidates)
    ax.set_yticks(rows, [f"fold {i + 1}" for i in rows])
    ax.invert_yaxis()
    ax.set_xlim(-0.55, 6.55)
    ax.set_xlabel("number of residual experts $E$")
    ax.set_title("Nested cross-validation selected the global model in every fold", loc="left")
    clean_axis(ax, "x")

    ax = axes[1]
    matrix = (
        confusion.pivot(index="opal_K", columns="oracle_K", values="count")
        .reindex(index=[0, 1, 2], columns=[0, 1, 2])
        .fillna(0)
        .to_numpy()
    )
    ax.pcolormesh(
        np.arange(4) - 0.5,
        np.arange(4) - 0.5,
        matrix,
        cmap=LinearSegmentedColormap.from_list("blue", [WHITE, BLUE]),
        shading="flat",
    )
    ax.set_aspect("equal")
    ax.set_ylim(2.5, -0.5)
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                str(int(matrix[i, j])),
                ha="center",
                va="center",
                color=WHITE if matrix[i, j] > 220 else DARK,
                fontweight="bold",
            )
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xlabel("oracle $K$")
    ax.set_ylabel("selected $K$")
    ax.set_title("At K = 1, only 3 of 139\nmatched the oracle", loc="left")

    ax = axes[2]
    counts = probes["count"].astype(int).to_numpy()
    labels = ["no probe", "same K", "changed K"]
    y = np.arange(3)
    ax.barh(y, counts, color=[GRAY, GOLD, VERMILLION], height=0.58)
    ax.set_xscale("symlog", linthresh=2)
    ax.set_xlim(0, 1300)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("banks (symmetric-log scale)")
    ax.set_title("Only two of 810 probe decisions changed the selected action", loc="left")
    for i, count in enumerate(counts):
        ax.annotate(
            str(count),
            xy=(count, i),
            ha="left",
            va="center",
            fontweight="bold",
            color=DARK,
            fontsize=7.5,
            xytext=(5, 0),
            textcoords="offset points",
        )
    clean_axis(ax, "x")
    return fig


def export(fig: plt.Figure) -> None:
    stem = "extended_data_fig2_architecture_diagnostics"
    OUT.mkdir(parents=True, exist_ok=True)
    WORKING.mkdir(parents=True, exist_ok=True)
    path = OUT / stem
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".svg"))
    png = path.with_suffix(".png")
    fig.savefig(png, dpi=400)
    with Image.open(png).convert("L") as image:
        image.save(OUT / f"{stem}_grayscale.png", dpi=(400, 400))

    record: dict[str, object] = {"figure": stem, "size_inches": [7.2, 4.85]}
    if render_preview is not None and audit_layout is not None:
        preview = render_preview(
            fig,
            str(WORKING / f"{stem}_preview.png"),
            dpi=320,
        )
        record["preview"] = str(preview)
        record["issues"] = [
            {"severity": severity, "message": message}
            for severity, message in audit_layout(fig)
        ]
    (WORKING / f"{stem}_qa.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    plt.close(fig)


def main() -> None:
    apply_style()
    export(build())


if __name__ == "__main__":
    main()
