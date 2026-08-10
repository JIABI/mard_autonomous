#!/usr/bin/env python3
"""Render the NC-readable Extended Data Figure 3.

The program reads the frozen source tables already deposited with the paper.
It changes only panel geometry and annotation: the exact-coverage result is the
hero panel, while the endpoint-count panel explains the finite denominators.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
OUT = ROOT / "figs_v2"
WORKING = ROOT / "working"

TEAL = "#2F7C76"
NAVY = "#315D82"
GOLD = "#B48743"
RUST = "#A84A44"
GREY = "#6E767B"
DARK = "#292A33"
LIGHT = "#DDE5E8"
WHITE = "#FFFFFF"


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.6,
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "axes.linewidth": 0.72,
            "axes.edgecolor": DARK,
            "axes.labelcolor": DARK,
            "text.color": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
        }
    )


def clean(ax: plt.Axes, grid: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=LIGHT, linewidth=0.48, alpha=0.72, zorder=0)
    ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.045,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        ha="left",
        va="top",
        clip_on=False,
    )


def build() -> plt.Figure:
    coverage = pd.read_csv(SOURCE / "extended_data_fig3a_exact_coverage.csv")
    endpoints = pd.read_csv(SOURCE / "extended_data_fig3b_endpoint_counts.csv")

    fig = plt.figure(figsize=(7.2, 4.85))
    grid = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.12, 0.88],
        left=0.095,
        right=0.91,
        bottom=0.10,
        top=0.95,
        hspace=0.58,
    )
    axa = fig.add_subplot(grid[0, 0])
    axb = fig.add_subplot(grid[1, 0])
    panel_label(axa, "a")
    panel_label(axb, "b")

    colours = [NAVY, TEAL, GOLD]
    markers = ["o", "s", "^"]
    pvals = sorted(coverage["channel_p"].unique())
    for pval, colour, marker in zip(pvals, colours, markers):
        data = coverage[coverage["channel_p"] == pval].sort_values("q")
        shortfall = 1000.0 * (1.0 - data["empirical_coverage"])
        axa.plot(
            data["q"],
            shortfall,
            color=colour,
            marker=marker,
            linewidth=1.45,
            markersize=4.3,
            markerfacecolor=WHITE,
            markeredgewidth=0.9,
        )
        axa.text(
            14.25,
            float(shortfall.iloc[-1]),
            f"channel accuracy {pval:.2f}",
            color=colour,
            fontsize=7.2,
            va="center",
            ha="left",
        )
    registered_shortfall = 1000.0 * (
        1.0 - float(coverage["registered_per_look_minimum"].iloc[0])
    )
    axa.axhline(registered_shortfall, color=RUST, linestyle="--", linewidth=1.0)
    axa.text(
        14.25,
        registered_shortfall,
        "registered maximum shortfall",
        color=RUST,
        fontsize=7.2,
        va="center",
        ha="left",
    )
    axa.set_xlim(1.5, 18.2)
    axa.set_ylim(-0.12, 3.35)
    axa.set_xticks(sorted(coverage["q"].unique()))
    axa.set_xlabel("pilot size q")
    axa.set_ylabel("coverage shortfall per 1,000")
    axa.set_title("Observed exact-pair coverage exceeded the registered target at every setting", loc="left")
    clean(axa)

    endpoint_order = [
        "H1_actionable_sensitivity",
        "H2_null_safe_specificity",
        "H3_nonactionable_safe_abstention",
    ]
    endpoint_labels = ["H1 sensitivity", "H2 NULL specificity", "H3 abstention"]
    endpoint_colours = [RUST, TEAL, NAVY]
    endpoint_markers = ["o", "s", "^"]
    for endpoint, label, colour, marker in zip(
        endpoint_order, endpoint_labels, endpoint_colours, endpoint_markers
    ):
        data = endpoints[endpoints["endpoint"] == endpoint].sort_values("q")
        axb.plot(
            data["q"],
            data["n"],
            color=colour,
            marker=marker,
            linewidth=1.45,
            markersize=4.1,
            markerfacecolor=WHITE,
            markeredgewidth=0.9,
        )
        axb.text(
            14.25,
            float(data["n"].iloc[-1]),
            label,
            color=colour,
            fontsize=7.2,
            va="center",
            ha="left",
        )
    axb.set_xlim(1.5, 18.2)
    axb.set_ylim(0, 4100)
    axb.set_xticks(sorted(endpoints["q"].unique()))
    axb.set_xlabel("pilot size q")
    axb.set_ylabel("evaluated campaigns")
    axb.set_title("Endpoint sample sizes varied with the realized truth strata", loc="left")
    clean(axb)
    return fig


def export(fig: plt.Figure) -> None:
    stem = "extended_data_fig3_exact_coverage"
    OUT.mkdir(parents=True, exist_ok=True)
    WORKING.mkdir(parents=True, exist_ok=True)
    base = OUT / stem
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".png"), dpi=450)
    with Image.open(base.with_suffix(".png")).convert("L") as image:
        image.save(OUT / f"{stem}_grayscale.png", dpi=(450, 450))
    (WORKING / f"{stem}_qa.json").write_text(
        json.dumps(
            {
                "figure": stem,
                "size_inches": [7.2, 4.85],
                "source_tables": [
                    "extended_data_fig3a_exact_coverage.csv",
                    "extended_data_fig3b_endpoint_counts.csv",
                ],
                "presentation_only": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    plt.close(fig)


def main() -> None:
    apply_style()
    export(build())


if __name__ == "__main__":
    main()
