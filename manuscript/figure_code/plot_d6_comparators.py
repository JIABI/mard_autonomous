#!/usr/bin/env python3
"""Plot the frozen retrospective D6 comparator battery."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1] / "OPAL_G3"
ANALYSIS = (
    PROJECT
    / "outputs"
    / "opal_frontier_g3_d6_comparator_reanalysis_v1"
    / "summary"
)
FIG = ROOT / "fig2"
SOURCE = ROOT / "figure_source_data"


def main() -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    operating_source = ANALYSIS / "01_comparator_operating_characteristics.csv"
    paired_source = ANALYSIS / "02_paired_differences_vs_d6.csv"
    shutil.copyfile(operating_source, SOURCE / "extended_data_fig6a_operating_characteristics.csv")
    shutil.copyfile(paired_source, SOURCE / "extended_data_fig6b_paired_differences.csv")
    data = pd.read_csv(operating_source)
    paired = pd.read_csv(paired_source)

    labels = {
        "always_abstain": "Always abstain",
        "always_activate": "Always activate",
        "zero_score": "Zero score",
        "gaussian95_tuning": "Gaussian 95%",
        "empirical95_tuning": "Empirical 95%",
        "risk_controlled_d6": "Risk controlled",
        "oracle_regime_label": "Oracle label",
    }
    colours = {
        "always_abstain": "#8D969A",
        "always_activate": "#8D969A",
        "zero_score": "#5D82A3",
        "gaussian95_tuning": "#2F7C76",
        "empirical95_tuning": "#A56E45",
        "risk_controlled_d6": "#B48743",
        "oracle_regime_label": "#6C4E70",
    }
    markers = {
        "always_abstain": "s",
        "always_activate": "s",
        "zero_score": "o",
        "gaussian95_tuning": "D",
        "empirical95_tuning": "^",
        "risk_controlled_d6": "*",
        "oracle_regime_label": "P",
    }
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.labelsize": 10.2,
            "legend.fontsize": 8.6,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "axes.linewidth": 0.85,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.25, 3.75))

    for _, row in data.iterrows():
        name = row["comparator"]
        x = float(row["false_activation_rate"])
        y = float(row["sensitivity"])
        xerr = np.array(
            [[x - float(row["fpr_ci95_lo"])], [float(row["fpr_ci95_hi"]) - x]]
        )
        yerr = np.array(
            [[y - float(row["sensitivity_ci95_lo"])], [float(row["sensitivity_ci95_hi"]) - y]]
        )
        ax0.errorbar(
            x,
            y,
            xerr=xerr,
            yerr=yerr,
            fmt=markers[name],
            ms=10 if name == "risk_controlled_d6" else 6.5,
            color=colours[name],
            mec="white",
            mew=0.55,
            capsize=2,
            lw=1,
            label=labels[name],
            zorder=5 if name == "risk_controlled_d6" else 3,
        )
    ax0.axvline(0.05, color="#9EA5A8", ls="--", lw=1)
    ax0.text(0.053, 0.055, "risk limit", rotation=90, color="#6E767B", va="bottom")
    ax0.set_xscale("symlog", linthresh=0.0025, linscale=0.8)
    ax0.set_xlim(-0.0005, 1.15)
    ax0.set_ylim(-0.04, 1.06)
    ax0.set_xlabel("NULL false-activation rate")
    ax0.set_ylabel("Positive-mechanism sensitivity")
    ax0.grid(color="#D8DDDF", lw=0.55, alpha=0.85)
    ax0.spines[["top", "right"]].set_visible(False)
    ax0.text(-0.13, 1.08, "a", transform=ax0.transAxes, fontweight="bold",
             fontsize=14, va="top")

    order = [
        "always_abstain",
        "zero_score",
        "gaussian95_tuning",
        "empirical95_tuning",
        "oracle_regime_label",
    ]
    subset = paired.set_index("comparator").loc[order].reset_index()
    y_positions = np.arange(len(subset))[::-1]
    for y, (_, row) in zip(y_positions, subset.iterrows()):
        name = row["comparator"]
        point = float(row["sensitivity_difference"])
        lo = float(row["sensitivity_difference_ci95_lo"])
        hi = float(row["sensitivity_difference_ci95_hi"])
        ax1.errorbar(
            point,
            y,
            xerr=np.array([[point - lo], [hi - point]]),
            fmt=markers[name],
            ms=7,
            capsize=2.5,
            color=colours[name],
            mec="white",
            mew=0.55,
            lw=1.2,
        )
        fpr_delta = float(row["fpr_difference"])
        ax1.text(
            0.62,
            y,
            f"{fpr_delta:+.3f}",
            ha="right",
            va="center",
            color="#4D5558",
            fontsize=8.2,
        )
    ax1.axvline(0, color="#6E767B", lw=1)
    ax1.set_yticks(y_positions)
    ax1.set_yticklabels([labels[name] for name in order])
    ax1.axvline(0.50, color="#D8DDDF", lw=0.7)
    ax1.set_xlim(-0.77, 0.66)
    ax1.set_ylim(-0.7, len(order) - 0.3)
    ax1.set_xlabel(r"$\Delta$ sensitivity vs risk-controlled rule")
    ax1.text(
        0.62,
        len(order) - 0.08,
        r"$\Delta$FPR",
        ha="right",
        va="bottom",
        color="#4D5558",
        fontsize=8.5,
        fontweight="bold",
    )
    ax1.grid(axis="x", color="#D8DDDF", lw=0.55)
    ax1.spines[["top", "right", "left"]].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.text(-0.13, 1.08, "b", transform=ax1.transAxes, fontweight="bold",
             fontsize=14, va="top")

    handles, legend_labels = ax0.get_legend_handles_labels()
    fig.legend(
        handles, legend_labels,
        loc="lower center", bbox_to_anchor=(0.5, 0.015),
        ncol=4, frameon=False, fontsize=7.7,
        columnspacing=0.9, handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.27, top=0.94, wspace=0.42)
    target = FIG / "extended_data_fig6_risk_comparators"
    fig.savefig(target.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(target.with_suffix(".png"), dpi=360, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
