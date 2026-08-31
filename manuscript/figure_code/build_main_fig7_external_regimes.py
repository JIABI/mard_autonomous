#!/usr/bin/env python3
"""Build the external-regimes figure from bundled CTRP and LINCS--LJP data.

The figure supports one conclusion: external measured archives expose distinct
operational boundaries, with CTRP retaining fallback and LINCS--LJP retaining
positive mean value only through broad acquisition.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
OUT = ROOT / "figures"

# Mandatory publication/export settings: editable SVG text and TrueType PDF text.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"

NAVY = "#315D82"
TEAL = "#2F7C76"
TEAL_LIGHT = "#9BC8C2"
GOLD = "#B48743"
VERMILLION = "#A84A44"
GRAY = "#6E767B"
MID_GRAY = "#A7ADB0"
LIGHT_GRAY = "#DDE5E8"
PALE_BLUE = "#EEF3F7"
PALE_TEAL = "#EDF5F3"
DARK = "#292A33"


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.size": 7.4,
            "axes.labelsize": 7.6,
            "axes.titlesize": 8.3,
            "axes.titleweight": "bold",
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "savefig.transparent": False,
        }
    )


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ctrp = pd.read_csv(SOURCE / "extended_data_fig7b_score_headroom.csv", keep_default_na=False)
    calibration = pd.read_csv(SOURCE / "lincs_calibration_candidates_publication.csv")
    aggregate = json.loads(
        (SOURCE / "lincs_partition_aggregates_publication.json").read_text()
    )

    ctrp["stratum"] = ctrp["truth_stratum_evaluation_only"].replace("", "NULL")
    assert len(ctrp) == 254
    assert ctrp["stratum"].value_counts().to_dict() == {
        "NULL": 244,
        "POSITIVE": 7,
        "AMBIGUOUS": 3,
    }
    assert ctrp["active"].astype(str).str.lower().eq("false").all()
    assert ctrp["fallback"].astype(str).str.lower().eq("true").all()
    assert np.isclose(float(ctrp["score"].max()), 0.3454241963716524)

    assert len(calibration) == 29
    selected = aggregate["calibration_reconstitution"]["selected"]
    assert selected["threshold_index_zero_based"] == 11
    assert np.isclose(selected["threshold"], -0.06)
    selected_row = calibration.loc[
        calibration["threshold_index_zero_based"].eq(11)
    ].iloc[0]
    assert np.isclose(selected_row["frozen_threshold_value"], selected["threshold"])
    assert np.isclose(
        selected_row["component_equal_activation_fraction"],
        selected["component_equal_activation_fraction"],
    )
    assert np.isclose(selected_row["fdp_point_estimate"], selected["fdp_point_estimate"])
    assert np.isclose(selected_row["aggregate_value"], selected["aggregate_value"])
    assert aggregate["calibration_reconstitution"]["candidate_count"] == 29
    assert aggregate["calibration_reconstitution"]["eligible_candidate_count_under_point_rule"] == 14

    certification = aggregate["certification"]
    final = aggregate["final"]
    assert certification["selected_primary_episodes"] == 790
    assert final["selected_primary_episodes"] == 860
    assert certification["activated_components"] == certification["evaluated_components"] == 21
    assert final["activated_components"] == final["evaluated_components"] == 21
    assert certification["fdp_point_pass"] and certification["value_mean_pass"]
    assert final["fdp_point_pass"] and final["value_mean_pass"]
    assert np.isclose(certification["fdp_point_limit"], 0.45)
    assert np.isclose(final["fdp_point_limit"], 0.45)
    assert certification["technical"]["groups_evaluated"] == 12
    assert final["technical"]["groups_evaluated"] == 12
    return ctrp, calibration, aggregate


def panel_label(fig: plt.Figure, ax: plt.Axes, label: str, dx: float = 0.040) -> None:
    box = ax.get_position()
    fig.text(
        max(0.006, box.x0 - dx),
        min(0.988, box.y1 + 0.014),
        label.upper(),
        fontsize=9.3,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=DARK,
    )


def clean_axis(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    *,
    weight: str = "normal",
    fontsize: float = 6.9,
) -> None:
    patch = mpl.patches.FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.85,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=DARK,
        linespacing=1.04,
    )


def draw_chain_arrow(ax: plt.Axes, x0: float, x1: float, y: float, color: str) -> None:
    ax.annotate(
        "",
        xy=(x1, y),
        xytext=(x0, y),
        arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": color, "shrinkA": 0, "shrinkB": 0},
    )


def draw_panel_a(ax: plt.Axes, ctrp: pd.DataFrame, aggregate: dict) -> None:
    clean_axis(ax)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("External measured archives resolve to distinct operating states", loc="left", pad=4)
    ax.text(
        0.995,
        0.93,
        "LINCS–LJP: 105 components · 4,049 episodes · 42/21/21/21 component-disjoint split",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color=TEAL,
    )

    # CTRP: decision-time metadata feed a frozen ranker; every locked family retains K=2.
    ax.text(0.005, 0.72, "CTRP", color=NAVY, fontsize=7.3, fontweight="bold", va="center")
    y = 0.68
    ctrp_boxes = [
        (0.085, 0.16, "Observable\nmetadata"),
        (0.285, 0.13, "Frozen\nscore"),
        (0.458, 0.14, "$K\\in\\{1,2,4\\}$"),
        (
            0.64,
            0.35,
            f"max score {ctrp['score'].max():.3f} < $\\tau=0.5$\n"
            "0/254 active · fallback",
        ),
    ]
    for i, (x, width, text) in enumerate(ctrp_boxes):
        draw_box(
            ax,
            x,
            y - 0.12,
            width,
            0.24,
            text,
            PALE_BLUE if i < 3 else "white",
            NAVY if i < 3 else GRAY,
            weight="bold" if i == 3 else "normal",
            fontsize=7.0 if i == 3 else 6.8,
        )
        if i < len(ctrp_boxes) - 1:
            draw_chain_arrow(ax, x + width + 0.012, ctrp_boxes[i + 1][0] - 0.012, y, NAVY)

    # LINCS--LJP: 3 h expression informs optional 24 h acquisition and 72 h GR prediction.
    selected = aggregate["calibration_reconstitution"]["selected"]
    certification = aggregate["certification"]
    final = aggregate["final"]
    ax.text(0.005, 0.27, "LINCS–LJP", color=TEAL, fontsize=7.3, fontweight="bold", va="center")
    y = 0.23
    lincs_boxes = [
        (0.085, 0.14, "3 h L1000\n$X$"),
        (0.265, 0.18, "Acquire 24 h\nL1000 $Z$?"),
        (0.485, 0.14, "Predict 72 h\nGR $M$"),
        (
            0.665,
            0.325,
            f"{100 * selected['component_equal_activation_fraction']:.1f}% → "
            f"{100 * certification['component_equal_activation_fraction']:.0f}% → "
            f"{100 * final['component_equal_activation_fraction']:.0f}%\n"
            "final 860/860 · broad",
        ),
    ]
    for i, (x, width, text) in enumerate(lincs_boxes):
        draw_box(
            ax,
            x,
            y - 0.12,
            width,
            0.24,
            text,
            PALE_TEAL if i < 3 else "white",
            TEAL,
            weight="bold" if i == 3 else "normal",
            fontsize=7.0 if i == 3 else 6.8,
        )
        if i < len(lincs_boxes) - 1:
            draw_chain_arrow(ax, x + width + 0.012, lincs_boxes[i + 1][0] - 0.012, y, TEAL)


def draw_panel_b(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    calibration: pd.DataFrame,
) -> list[plt.Axes]:
    grid = spec.subgridspec(3, 1, hspace=0.08)
    axes = [fig.add_subplot(grid[row, 0]) for row in range(3)]
    x = calibration["threshold_index_zero_based"].to_numpy()
    selected_index = 11
    metrics = [
        ("component_equal_activation_fraction", "Activation", (0, 1.06), [0, 0.5, 1.0]),
        ("fdp_point_estimate", "FDP point", (0, 1.06), [0, 0.45, 1.0]),
        ("aggregate_value", "Mean value", (-0.003, 0.044), [0, 0.02, 0.04]),
    ]

    for row, (ax, (column, ylabel, ylim, yticks)) in enumerate(zip(axes, metrics)):
        y = calibration[column].to_numpy(dtype=float)
        ax.plot(x, y, color=TEAL, linewidth=1.05, marker="o", markersize=2.35, zorder=2)
        ax.axvline(selected_index, color=GOLD, linewidth=1.05, linestyle=(0, (2, 2)), zorder=1)
        selected_value = float(
            calibration.loc[
                calibration["threshold_index_zero_based"].eq(selected_index), column
            ].iloc[0]
        )
        ax.scatter(
            [selected_index],
            [selected_value],
            marker="*",
            s=62,
            color=GOLD,
            edgecolor="white",
            linewidth=0.55,
            zorder=4,
        )
        if column == "fdp_point_estimate":
            ax.axhline(0.45, color=VERMILLION, linestyle="--", linewidth=0.9, zorder=1)
            ax.text(28.35, 0.463, "0.45 point criterion", ha="right", va="bottom", fontsize=6.0, color=VERMILLION)
        if column == "aggregate_value":
            ax.axhline(0, color=MID_GRAY, linestyle="--", linewidth=0.75, zorder=1)
        ax.set_xlim(-0.6, 28.6)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, fontsize=6.35, labelpad=2)
        ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.42, alpha=0.72)
        ax.set_axisbelow(True)
        if row < 2:
            ax.tick_params(labelbottom=False)
            ax.spines["bottom"].set_visible(False)
        else:
            tick_indices = [0, 4, 8, 11, 14, 18, 22, 28]
            threshold_lookup = calibration.set_index("threshold_index_zero_based")["frozen_threshold_value"]
            labels = [f"{threshold_lookup.loc[i]:g}" for i in tick_indices]
            ax.set_xticks(tick_indices, labels)
            ax.set_xlabel("Frozen threshold $\\tau$ (29 candidates)", labelpad=2)

    axes[0].set_title("LINCS–LJP calibration spans acquisition regimes", loc="left", pad=4)
    axes[0].text(
        selected_index + 0.65,
        0.70,
        "selected $\\tau=-0.06$\n94.1% activation",
        fontsize=6.1,
        color=GOLD,
        fontweight="bold",
        ha="left",
        va="center",
    )
    axes[1].text(selected_index + 0.65, 0.36, "FDP 0.427", fontsize=6.0, color=GOLD, fontweight="bold")
    axes[2].text(selected_index + 0.65, 0.0382, "value 0.037", fontsize=6.0, color=GOLD, fontweight="bold")
    return axes


def draw_panel_c(ax: plt.Axes, aggregate: dict) -> None:
    certification = aggregate["certification"]
    final = aggregate["final"]
    x = np.arange(2)
    point = np.array([certification["fdp_point_estimate"], final["fdp_point_estimate"]])
    upper = np.array(
        [
            certification["fdp_ucb_95_uncertainty_only"],
            final["fdp_ucb_95_uncertainty_only"],
        ]
    )

    ax.vlines(x, point, upper, color=MID_GRAY, linewidth=1.3, zorder=1)
    ax.scatter(x, point, s=42, color=[TEAL, NAVY], edgecolor="white", linewidth=0.6, zorder=3, label="FDP point")
    ax.scatter(x, upper, s=40, marker="D", facecolor="white", edgecolor=[TEAL, NAVY], linewidth=1.0, zorder=3, label="95% UCB")
    ax.axhspan(0.30, 0.45, color=PALE_TEAL, alpha=0.70, zorder=0)
    ax.axhline(0.45, color=VERMILLION, linestyle="--", linewidth=1.0, zorder=2)
    for xi, yi, color in zip(x, point, [TEAL, NAVY]):
        ax.text(xi, yi - 0.016, f"{yi:.3f}", ha="center", va="top", fontsize=6.4, color=color, fontweight="bold")
    for xi, yi, color in zip(x, upper, [TEAL, NAVY]):
        ax.text(xi, yi + 0.012, f"{yi:.3f}", ha="center", va="bottom", fontsize=6.0, color=color)
    ax.text(1.40, 0.455, "0.45 point criterion", ha="right", va="bottom", fontsize=6.0, color=VERMILLION)
    ax.set(
        xlim=(-0.45, 1.45),
        ylim=(0.30, 0.715),
        ylabel="Component-equal FDP",
    )
    ax.set_xticks(x, ["Certification", "Final"])
    ax.set_title("Certification and final FDP summaries", loc="left", pad=4)
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.42, alpha=0.72)
    ax.set_axisbelow(True)
    ax.text(
        0.50,
        0.56,
        "filled = FDP point\nopen = 95% UCB",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.0,
        color=GRAY,
    )


def draw_panel_d(ax: plt.Axes, aggregate: dict) -> None:
    certification = aggregate["certification"]
    final = aggregate["final"]
    x = np.arange(2)
    means = np.array([certification["value_mean"], final["value_mean"]])
    lows = np.array(
        [
            certification["technical"]["leave_one_group_out_value_min"],
            final["technical"]["leave_one_group_out_value_min"],
        ]
    )
    highs = np.array(
        [
            certification["technical"]["leave_one_group_out_value_max"],
            final["technical"]["leave_one_group_out_value_max"],
        ]
    )
    yerr = np.vstack([means - lows, highs - means])

    ax.axhspan(0, 0.052, color=PALE_TEAL, alpha=0.60, zorder=0)
    ax.axhline(0, color=VERMILLION, linestyle="--", linewidth=1.0, zorder=1)
    ax.errorbar(
        x,
        means,
        yerr=yerr,
        fmt="none",
        ecolor=MID_GRAY,
        elinewidth=1.35,
        capsize=4,
        capthick=1.0,
        zorder=2,
        label="12-group leave-one-out range",
    )
    ax.scatter(x, means, s=44, color=[TEAL, NAVY], edgecolor="white", linewidth=0.6, zorder=3, label="Mean value")
    for xi, yi, color in zip(x, means, [TEAL, NAVY]):
        ax.text(xi, yi + 0.0035, f"{yi:.3f}", ha="center", va="bottom", fontsize=6.4, color=color, fontweight="bold")
    ax.text(1.40, 0.0009, "value > 0", ha="right", va="bottom", fontsize=6.0, color=VERMILLION)
    ax.set(
        xlim=(-0.45, 1.45),
        ylim=(-0.003, 0.055),
        ylabel="Component-equal mean value",
    )
    ax.set_xticks(x, ["Certification", "Final"])
    ax.set_title("Certification and final mean value", loc="left", pad=4)
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.42, alpha=0.72)
    ax.set_axisbelow(True)
    ax.text(
        0.50,
        0.28,
        "whisker = 12-group leave-one-out range",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.0,
        color=GRAY,
    )


def build() -> plt.Figure:
    ctrp, calibration, aggregate = load_inputs()
    apply_style()

    fig = plt.figure(figsize=(7.2, 5.8), facecolor="white")
    outer = fig.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.985,
        bottom=0.080,
        top=0.950,
        width_ratios=[1.34, 1.0],
        height_ratios=[0.34, 1.0],
        wspace=0.37,
        hspace=0.42,
    )

    axa = fig.add_subplot(outer[0, :])
    draw_panel_a(axa, ctrp, aggregate)
    b_axes = draw_panel_b(fig, outer[1, 0], calibration)
    right = outer[1, 1].subgridspec(2, 1, hspace=0.58)
    axc = fig.add_subplot(right[0, 0])
    axd = fig.add_subplot(right[1, 0])
    draw_panel_c(axc, aggregate)
    draw_panel_d(axd, aggregate)

    panel_label(fig, axa, "A", dx=0.037)
    panel_label(fig, b_axes[0], "B", dx=0.044)
    panel_label(fig, axc, "C", dx=0.045)
    panel_label(fig, axd, "D", dx=0.045)
    return fig


def export(fig: plt.Figure) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "fig7_external_regimes"
    pdf_metadata = {
        "Title": "External measured archives reveal fallback and broad-acquisition regimes",
        "Subject": "Main Figure 7",
        "Creator": "Reproducible matplotlib build",
    }
    svg_metadata = {
        "Title": "External measured archives reveal fallback and broad-acquisition regimes",
        "Description": "Main Figure 7",
        "Creator": "Reproducible matplotlib build",
    }
    fig.savefig(stem.with_suffix(".pdf"), metadata=pdf_metadata)
    fig.savefig(stem.with_suffix(".svg"), metadata=svg_metadata)
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    color = Image.open(stem.with_suffix(".png")).convert("RGB")
    color.convert("L").convert("RGB").save(
        OUT / "fig7_external_regimes_grayscale.png",
        dpi=(600, 600),
    )
    plt.close(fig)


if __name__ == "__main__":
    # The evidence-redesign package uses the audited balanced Fig. 7 build.
    # Keep this historical filename as a canonical entry point without
    # maintaining two independent implementations of the submission figure.
    from build_redesigned_main_figures import build_fig7

    build_fig7()
