#!/usr/bin/env python3
"""Draw Main Fig. 6 from frozen CTRP and cpg0012 source-data tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


HERE = Path(__file__).resolve().parents[1]
SOURCE = HERE / "figure_source_data"
OUT = HERE / "figs_v2"

TEAL = "#2F7C76"
BLUE = "#315D82"
GOLD = "#B48743"
GREY = "#6E767B"
LIGHT = "#DDE5E8"
RED = "#A84A44"
DARK = "#292A33"


def style() -> None:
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
    ax.text(
        -0.13,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
    )


def load_source() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tau = pd.read_csv(SOURCE / "main_fig6a_calibration_thresholds.csv")
    scores = pd.read_csv(SOURCE / "main_fig6b_score_headroom.csv")
    contract = pd.read_csv(SOURCE / "main_fig6c_cpg0012_final_contract.csv")
    comparators = pd.read_csv(SOURCE / "main_fig6d_cpg0012_comparators.csv")
    return tau, scores, contract, comparators


def draw() -> None:
    style()
    tau, scores, contract, comparators = load_source()
    fig = plt.figure(figsize=(7.2, 6.20))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.095,
        right=0.985,
        bottom=0.090,
        top=0.965,
        hspace=0.52,
        wspace=0.46,
    )
    axa, axb, axc, axd = [
        fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)
    ]
    for ax, letter in zip([axa, axb, axc, axd], "abcd"):
        panel_label(ax, letter)

    # a | Frozen CTRP calibration.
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
    for threshold, text, text_xy in [
        (0.0, "6/236; UCB 0.065", (0.48, 0.071)),
        (0.5, "0/236; UCB 0.022", (0.78, 0.029)),
    ]:
        row = tau.loc[np.isclose(tau["tau"], threshold)].iloc[0]
        axa.annotate(
            text,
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
    axa.set_title("CTRP risk calibration", loc="left", fontweight="bold")

    # b | CTRP observable score versus evaluation-only opportunity stratum.
    order = ["NULL", "AMBIGUOUS", "POSITIVE"]
    colors = {"NULL": GREY, "AMBIGUOUS": GOLD, "POSITIVE": TEAL}
    ymap = {name: i for i, name in enumerate(order)}
    rng = np.random.default_rng(20260727)
    for group in order:
        frame = scores[scores["truth_stratum_evaluation_only"].eq(group)]
        yy = np.full(len(frame), ymap[group]) + rng.normal(0, 0.055, len(frame))
        axb.scatter(
            frame["score"],
            yy,
            s=20 if group == "NULL" else 52,
            color=colors[group],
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
        range(3), ["NULL\n$n=244$", "ambiguous\n$n=3$", "positive\n$n=7$"]
    )
    axb.set_xlim(-0.015, 0.525)
    axb.set_ylim(-0.45, 2.45)
    axb.set_xlabel("observable-only score")
    axb.set_title("CTRP scores miss opportunity", loc="left", fontweight="bold")

    # c | cpg0012 final rates: display every point and its one-sided bound.
    rate_rows = contract[contract["metric"].ne("Executed value")].copy()
    y_positions = np.arange(len(rate_rows))[::-1]
    for yy, row in zip(y_positions, rate_rows.itertuples()):
        point = 100.0 * row.point_estimate
        bound = 100.0 * row.one_sided_bound
        criterion = 100.0 * row.criterion
        colour = TEAL if row.status == "pass" else RED
        axc.plot([point, bound], [yy, yy], color=colour, lw=2.0, zorder=2)
        axc.scatter(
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
        axc.scatter(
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
        axc.vlines(criterion, yy - 0.26, yy + 0.26, color=DARK, lw=1.2)
    axc.set_yticks(y_positions, ["False\nactivation", "False\ndiscovery", "Positive\nsensitivity"])
    axc.set_xlim(0, 42.5)
    axc.set_ylim(-0.85, 2.55)
    axc.set_xlabel("rate (%)")
    axc.text(
        0.99,
        0.40,
        "FDP point 34.62% < 35%\n95% UCB 37.97% > 35%",
        transform=axc.transAxes,
        ha="right",
        va="center",
        color=RED,
        fontsize=7.8,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.88},
    )
    value = contract.loc[contract["metric"].eq("Executed value")].iloc[0]
    axc.text(
        0.01,
        0.025,
        f"executed-value BCa LCB {value['one_sided_bound']:.6f} > 0",
        transform=axc.transAxes,
        ha="left",
        va="bottom",
        color=TEAL,
        fontsize=7.7,
        fontweight="bold",
    )
    axc.legend(
        frameon=False,
        loc="upper right",
        handletextpad=0.45,
    )
    axc.set_title("cpg0012 final: six of seven checks", loc="left", fontweight="bold")

    # d | Every comparator appears as one raw method-level point.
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
        "Opal final gate": "Opal",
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
        axd.scatter(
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
        axd.annotate(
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
    axd.axvline(7.5, color=RED, ls="--", lw=1.25)
    axd.text(
        7.1,
        103,
        "false-activation\nUCB limit 7.5%",
        ha="right",
        va="top",
        color=RED,
        fontsize=7.7,
    )
    axd.set_xscale("log")
    axd.set_xlim(0.045, 135)
    axd.set_ylim(-4, 108)
    axd.set_xlabel("false-activation 95% UCB (%) — log scale")
    axd.set_ylabel("activation coverage (%)")
    axd.set_title("Common-contract risk–coverage", loc="left", fontweight="bold")

    for ax in [axa, axb, axc, axd]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color=LIGHT, lw=0.55, alpha=0.75)
        ax.set_axisbelow(True)

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "main_fig6_external_measured_outcomes"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    png = stem.with_suffix(".png")
    fig.savefig(png, dpi=400)
    plt.close(fig)

    with Image.open(png).convert("L") as image:
        image.save(
            OUT / "main_fig6_external_measured_outcomes_grayscale.png",
            dpi=(400, 400),
        )


if __name__ == "__main__":
    draw()
