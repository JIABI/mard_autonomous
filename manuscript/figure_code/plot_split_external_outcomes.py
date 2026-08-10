#!/usr/bin/env python3
"""Split the locked measured-outcome figure into two story-specific figures.

The plotting grammar, palette, type hierarchy, panel-label size and panel
geometry are inherited from the accepted NMI-style Figure 6.  Only the panel
grouping and panel titles change: Cell Painting becomes the first empirical
main figure, while CTRP remains a later target-alignment diagnostic.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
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
except ImportError:  # The figure remains reproducible without the QA helper.
    audit_layout = None
    render_preview = None


TEAL = "#2F7C76"
BLUE = "#315D82"
GOLD = "#B48743"
GREY = "#6E767B"
LIGHT = "#DDE5E8"
RED = "#A84A44"
DARK = "#292A33"


def apply_style() -> None:
    """Reproduce the existing NMI figure typography exactly."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9.6,
            "axes.labelsize": 9.8,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": None,
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    """Match the 14.5-pt panel labels used across the NMI figure set."""
    ax.text(
        -0.13,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=14.5,
        fontweight="bold",
        va="top",
    )


def new_two_panel_figure() -> tuple[plt.Figure, plt.Axes, plt.Axes]:
    """Keep each panel at the physical size used in the original 2x2 figure."""
    fig = plt.figure(figsize=(7.2, 3.10))
    gs = fig.add_gridspec(
        1,
        2,
        left=0.095,
        right=0.985,
        bottom=0.20,
        top=0.895,
        wspace=0.46,
    )
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    panel_label(axa, "a")
    panel_label(axb, "b")
    return fig, axa, axb


def finish_axes(*axes: plt.Axes) -> None:
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color=LIGHT, lw=0.55, alpha=0.75)
        ax.set_axisbelow(True)


def export(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    WORKING.mkdir(parents=True, exist_ok=True)
    path = OUT / stem
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".svg"))
    png = path.with_suffix(".png")
    fig.savefig(png, dpi=400)
    with Image.open(png).convert("L") as image:
        image.save(OUT / f"{stem}_grayscale.png", dpi=(400, 400))

    record: dict[str, object] = {"figure": stem, "size_inches": [7.2, 3.10]}
    if render_preview is not None and audit_layout is not None:
        preview = render_preview(fig, str(WORKING / f"{stem}_preview.png"), dpi=180)
        issues = audit_layout(fig)
        record["preview"] = str(preview)
        record["issues"] = [
            {"severity": severity, "message": message}
            for severity, message in issues
        ]
    (WORKING / f"{stem}_qa.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    plt.close(fig)


def draw_cell_painting() -> None:
    contract = pd.read_csv(SOURCE / "main_fig6c_cpg0012_final_contract.csv")
    comparators = pd.read_csv(SOURCE / "main_fig6d_cpg0012_comparators.csv")
    fig, axa, axb = new_two_panel_figure()

    rate_rows = contract[contract["metric"].ne("Executed value")].copy()
    y_positions = np.arange(len(rate_rows))[::-1]
    for yy, row in zip(y_positions, rate_rows.itertuples()):
        point = 100.0 * row.point_estimate
        bound = 100.0 * row.one_sided_bound
        criterion = 100.0 * row.criterion
        colour = TEAL if row.status == "pass" else RED
        axa.plot([point, bound], [yy, yy], color=colour, lw=2.0, zorder=2)
        axa.scatter(
            point,
            yy,
            s=38,
            color=colour,
            marker="o",
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label="point estimate" if yy == y_positions[0] else None,
        )
        axa.scatter(
            bound,
            yy,
            s=48,
            color=colour,
            marker="^" if row.direction == "upper" else "v",
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label="one-sided 95% bound" if yy == y_positions[0] else None,
        )
        axa.vlines(criterion, yy - 0.26, yy + 0.26, color=DARK, lw=1.2)
    axa.set_yticks(
        y_positions,
        ["False\nactivation", "False\ndiscovery", "Positive\nsensitivity"],
    )
    axa.set_xlim(0, 42.5)
    axa.set_ylim(-0.85, 2.55)
    axa.set_xlabel("rate (%)")
    axa.text(
        0.99,
        0.40,
        "FDP point 34.62% < 35%\n95% UCB 37.97% > 35%",
        transform=axa.transAxes,
        ha="right",
        va="center",
        color=RED,
        fontsize=7.8,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.88},
    )
    axa.text(
        0.01,
        0.025,
        "archive mean $1.948\\times10^{-3}$\n"
        "bootstrap BCa endpoint $1.229\\times10^{-3}>0$",
        transform=axa.transAxes,
        ha="left",
        va="bottom",
        color=TEAL,
        fontsize=7.7,
        fontweight="bold",
    )
    axa.legend(frameon=False, loc="upper right", handletextpad=0.45)
    axa.set_title(
        "Target calibration recovers an active branch",
        loc="left",
        fontweight="bold",
    )

    label_offsets = {
        "Always fallback": (7, 7),
        "Opal final gate": (8, 8),
        "Risk-only gate": (8, 8),
        "Simple uncertainty": (-8, -20),
        "Expected net benefit": (-42, 14),
        "Forced activation": (-8, -28),
    }
    display_names = {
        "Always fallback": "Fallback",
        "Opal final gate": "OPAL",
        "Risk-only gate": "Risk-only",
        "Simple uncertainty": "Uncertainty",
        "Expected net benefit": "ENB",
        "Forced activation": "Forced",
    }
    marker_map = {
        "Always fallback": "X",
        "Forced activation": "^",
        "Simple uncertainty": "s",
        "Expected net benefit": "D",
        "Risk-only gate": "P",
        "Opal final gate": "*",
    }
    colour_map = {
        "Always fallback": GREY,
        "Forced activation": RED,
        "Simple uncertainty": BLUE,
        "Expected net benefit": GOLD,
        "Risk-only gate": BLUE,
        "Opal final gate": TEAL,
    }
    for row in comparators.itertuples():
        x = 100.0 * row.false_activation_95_ucb
        y = 100.0 * row.activation_coverage
        axb.scatter(
            x,
            y,
            s=105 if row.method == "Opal final gate" else 48,
            marker=marker_map[row.method],
            color=colour_map[row.method],
            edgecolor="white",
            linewidth=0.65,
            zorder=3,
        )
        dx, dy = label_offsets[row.method]
        axb.annotate(
            display_names[row.method],
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx >= 0 else "right",
            va="bottom" if dy >= 0 else "top",
            fontsize=7.0,
            color=DARK,
            arrowprops={"arrowstyle": "-", "color": LIGHT, "lw": 0.55},
        )
    axb.axvline(7.5, color=RED, ls="--", lw=1.25)
    axb.text(
        7.1,
        103,
        "false-activation\nUCB limit 7.5%",
        ha="right",
        va="top",
        color=RED,
        fontsize=7.7,
    )
    axb.set_xscale("log")
    axb.set_xlim(0.045, 135)
    axb.set_ylim(-4, 108)
    axb.set_xlabel("false-activation 95% UCB (%) — log scale")
    axb.set_ylabel("activation coverage (%)")
    axb.set_title(
        "OPAL activates below the risk limit",
        loc="left",
        fontweight="bold",
    )

    finish_axes(axa, axb)
    export(fig, "main_fig2_cell_painting_authorization")


def draw_ctrp() -> None:
    tau = pd.read_csv(SOURCE / "main_fig6a_calibration_thresholds.csv")
    scores = pd.read_csv(SOURCE / "main_fig6b_score_headroom.csv")
    fig, axa, axb = new_two_panel_figure()

    axa.plot(
        tau["tau"],
        tau["false_activation_cp_upper"],
        color=BLUE,
        marker="o",
        lw=1.8,
        ms=4.5,
    )
    axa.axhline(0.05, color=RED, ls="--", lw=1.25)
    axa.axvline(0.5, color=TEAL, ls="-", lw=1.35)
    for threshold, annotation, text_xy in [
        (0.0, "6/236; UCB 0.065", (0.48, 0.071)),
        (0.5, "0/236; UCB 0.022", (0.78, 0.029)),
    ]:
        row = tau.loc[np.isclose(tau["tau"], threshold)].iloc[0]
        axa.annotate(
            annotation,
            (threshold, row["false_activation_cp_upper"]),
            xytext=text_xy,
            textcoords="data",
            fontsize=7.7,
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.7},
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.94},
        )
    axa.text(
        0.98,
        0.96,
        r"frozen $\tau=0.5$",
        transform=axa.transAxes,
        ha="right",
        va="top",
        color=TEAL,
        fontsize=8.2,
        fontweight="bold",
    )
    axa.set(
        xlabel=r"candidate threshold $\tau$",
        ylabel="99.5% NULL-risk upper bound",
        ylim=(0, 0.078),
    )
    axa.set_title("Target risk calibration selects the gate", loc="left", fontweight="bold")

    order = ["NULL", "AMBIGUOUS", "POSITIVE"]
    colours = {"NULL": GREY, "AMBIGUOUS": GOLD, "POSITIVE": TEAL}
    ymap = {name: i for i, name in enumerate(order)}
    rng = np.random.default_rng(20260727)
    for group in order:
        frame = scores[scores["truth_stratum_evaluation_only"].eq(group)]
        yy = np.full(len(frame), ymap[group]) + rng.normal(0, 0.055, len(frame))
        axb.scatter(
            frame["score"],
            yy,
            s=20 if group == "NULL" else 52,
            color=colours[group],
            alpha=0.38 if group == "NULL" else 0.92,
            marker={"NULL": "o", "AMBIGUOUS": "D", "POSITIVE": "^"}[group],
            edgecolor="none",
        )
    axb.axvline(0.5, color=RED, ls="--", lw=1.3)
    max_score = float(scores["score"].max())
    axb.annotate(
        f"maximum score {max_score:.4f}",
        xy=(max_score, 0),
        xytext=(max_score - 0.02, 0.65),
        ha="right",
        va="bottom",
        fontsize=8.0,
        color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.8},
    )
    axb.text(
        0.495,
        2.36,
        r"$\tau=0.5$",
        ha="right",
        va="top",
        color=RED,
        fontsize=8.1,
        fontweight="bold",
    )
    axb.set_yticks(
        range(3),
        ["NULL\n$n=244$", "ambiguous\n$n=3$", "positive\n$n=7$"],
    )
    axb.set_xlim(-0.015, 0.525)
    axb.set_ylim(-0.45, 2.45)
    axb.set_xlabel("observable-only score")
    axb.set_title(
        "Source-trained score misses target opportunity",
        loc="left",
        fontweight="bold",
    )

    finish_axes(axa, axb)
    export(fig, "main_fig6_target_alignment")


def main() -> None:
    apply_style()
    draw_cell_painting()
    # CTRP remains in Extended Data Fig. 7; draw_ctrp() is retained for audit
    # and reconstruction but is not part of the main-figure build.


if __name__ == "__main__":
    main()
