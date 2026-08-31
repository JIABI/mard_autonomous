#!/usr/bin/env python3
"""Render the descriptive physical-archive constructibility figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
OUT = ROOT / "fig2"

TEAL = "#2F7C76"
NAVY = "#315D82"
GOLD = "#B48743"
RUST = "#A6533C"
GRAY = "#AAB2B6"
DARK = "#20282D"
WHITE = "#FFFFFF"
PALE = "#EEF3F2"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


DISPLAY_NAMES = {
    "wt_changepoints_v1": "WT change-points",
    "wt_walks_v1": "WT walks",
    "lt_walks_v1": "LT walks",
    "lt_test_v1": "LT test",
    "wt_intake_impulse_v1": "WT intake impulse",
    "lt_interventions_standard_v1": "LT interventions",
    "lt_malus_v1": "LT Malus",
    "lt_validate_v1": "LT validation",
    "wt_validate_v1": "WT validation",
    "wt_bernoulli_v1": "WT Bernoulli",
    "wt_test_v1": "WT test",
    "wt_pressure_control_v1": "WT pressure control",
    "lt_spice_v1": "LT SPICE",
}

COMPARATOR_NAMES = {
    "K0": r"$K_0$",
    "fixed_K1": "fixed $K=1$",
    "fixed_K2": "fixed $K=2$",
    "greedy": "greedy proxy",
    "one_se": "one-SE proxy",
    "archive_oracle_NON_DEPLOYABLE": "archive oracle\n(non-deployable)",
}


def clean_axis(ax: plt.Axes, grid: str | None = "x") -> None:
    ax.tick_params(length=3, color=GRAY)
    if grid:
        ax.grid(axis=grid, color="#DCE2E4", linewidth=0.6, alpha=0.85)
        ax.set_axisbelow(True)


def panel(ax: plt.Axes, letter: str) -> None:
    ax.text(
        -0.13,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
        ha="left",
        color=DARK,
    )


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().eq("true")


def main() -> None:
    task = pd.read_csv(SOURCE / "extended_data_fig8a_study4p_constructibility.csv")
    loss = pd.read_csv(SOURCE / "extended_data_fig8c_study4p_predictive_loss.csv")
    invariance = pd.read_csv(SOURCE / "extended_data_fig8d_study4p_prefix_invariance.csv").iloc[0]
    provenance = pd.read_csv(SOURCE / "extended_data_fig8e_study4p_mapping_provenance.csv")
    no_go = pd.read_csv(SOURCE / "extended_data_fig8f_study4p_no_go.csv").iloc[0]

    task["display_name"] = task["dataset_id"].map(DISPLAY_NAMES)
    task["inference_eligible"] = as_bool(task["independent_session_inference_eligible"])
    ordered = task.sort_values(["n_sessions", "display_name"], ascending=[True, True]).copy()

    fig = plt.figure(figsize=(7.2, 5.75))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.1, 1],
        height_ratios=[1.15, 1],
        wspace=0.62,
        hspace=0.58,
    )
    axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)]
    for ax, letter in zip(axes, "abcd"):
        panel(ax, letter)

    # a | Independent physical-session support.
    ax = axes[0]
    ypos = np.arange(len(ordered))
    colors = np.where(ordered["inference_eligible"], TEAL, GRAY)
    ax.barh(ypos, ordered["n_sessions"], color=colors, height=0.68)
    ax.set_yticks(ypos, ordered["display_name"])
    ax.set_xlabel("archived experiment sessions")
    ax.set_title("Independent-session support", loc="left", fontweight="bold")
    for y, value in zip(ypos, ordered["n_sessions"]):
        ax.text(value + 0.8, y, f"{int(value)}", va="center", fontsize=7.5, color=DARK)
    ax.scatter([], [], marker="s", color=TEAL, label="experiment-level split")
    ax.scatter([], [], marker="s", color=GRAY, label="descriptive time split")
    ax.legend(frameon=False, loc="lower right", handletextpad=0.4)
    ax.set_xlim(0, max(64, ordered["n_sessions"].max() * 1.12))
    clean_axis(ax)

    # b | Per-archive constructibility diagnostics.
    ax = axes[1]
    heat = (
        ordered.set_index("display_name")[["finite_score_rate", "active_rate", "ood_rate"]]
        .rename(
            columns={
                "finite_score_rate": "finite score",
                "active_rate": "proxy active",
                "ood_rate": "OOD",
            }
        )
        .iloc[::-1]
    )
    heat_values = heat.to_numpy()
    image = ax.pcolormesh(
        np.arange(heat_values.shape[1] + 1) - 0.5,
        np.arange(heat_values.shape[0] + 1) - 0.5,
        heat_values,
        cmap=LinearSegmentedColormap.from_list("constructibility", [WHITE, PALE, TEAL]),
        vmin=0,
        vmax=1,
        shading="flat",
    )
    ax.set_ylim(heat_values.shape[0] - 0.5, -0.5)
    ax.set_yticks(np.arange(len(heat)), heat.index)
    ax.set_xticks(np.arange(3), heat.columns)
    ax.tick_params(axis="x", rotation=25)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            value = heat.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7.0,
                color=WHITE if value >= 0.68 else DARK,
                fontweight="bold" if value >= 0.68 else "normal",
            )
    ax.set_title("Pilot-only proxy execution", loc="left", fontweight="bold")
    cbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.025)
    cbar.set_label("session fraction")
    for spine in ax.spines.values():
        spine.set_visible(False)

    # c | Descriptive archival predictive loss.
    ax = axes[2]
    loss = loss.copy()
    loss["display_name"] = loss["comparator"].map(COMPARATOR_NAMES)
    loss_order = [
        "K0",
        "fixed_K1",
        "fixed_K2",
        "greedy",
        "one_se",
        "archive_oracle_NON_DEPLOYABLE",
    ]
    loss["order"] = loss["comparator"].map({name: i for i, name in enumerate(loss_order)})
    loss = loss.sort_values("order", ascending=False)
    y = np.arange(len(loss))
    mean = loss["descriptive_mean_normalized_loss"].to_numpy()
    lo = loss["session_bootstrap_lo"].to_numpy()
    hi = loss["session_bootstrap_hi"].to_numpy()
    point_colors = [
        GRAY if name == "archive_oracle_NON_DEPLOYABLE" else NAVY if name == "K0" else TEAL
        for name in loss["comparator"]
    ]
    for yi, m, lower, upper, col in zip(y, mean, lo, hi, point_colors):
        ax.plot([lower, upper], [yi, yi], color=col, lw=1.4)
        ax.scatter([m], [yi], color=col, s=27, zorder=3, edgecolor=WHITE, linewidth=0.5)
    k0_mean = float(loss.loc[loss["comparator"] == "K0", "descriptive_mean_normalized_loss"].iloc[0])
    ax.axvline(k0_mean, color=NAVY, ls=":", lw=1)
    ax.set_yticks(y, loss["display_name"])
    ax.set_xlabel("normalized archival predictive loss (lower is better)")
    ax.set_title("Archival predictive loss", loc="left", fontweight="bold")
    ax.set_xlim(0.12, 0.62)
    clean_axis(ax)

    # d | What the archive analysis did and did not establish.
    ax = axes[3]
    n_datasets = len(task)
    executable = int((task["constructibility"] == "SCORE_AND_ACTION_CONSTRUCTIBLE").sum())
    n_audited = int(invariance["n_sessions_audited"])
    mismatch_total = int(
        invariance["n_action_mismatches"]
        + invariance["n_score_mismatches"]
        + invariance["n_fallback_reason_mismatches"]
        + invariance["n_nondeterministic_replays"]
    )
    exact_replays = n_audited if mismatch_total == 0 else n_audited - mismatch_total
    physical_mappings = int(
        as_bool(provenance["mapping_defensible_for_physical_action_claim"]).sum()
    )
    prospective_evidence_eligible = int(
        min(no_go["tasks_with_ge_104_sessions"], no_go["tasks_with_logged_propensities"])
    )
    rows = [
        ("schema-executable", executable / n_datasets, f"{executable}/{n_datasets}"),
        ("prefix-only replay", exact_replays / n_audited, f"{exact_replays}/{n_audited}"),
        ("documented physical $K$", physical_mappings / n_datasets, f"{physical_mappings}/{n_datasets}"),
        (
            "prospective execution\nevidence eligible",
            prospective_evidence_eligible / n_datasets,
            f"{prospective_evidence_eligible}/{n_datasets}",
        ),
    ]
    labels = [r[0] for r in rows][::-1]
    values = np.array([r[1] for r in rows][::-1])
    fractions = [r[2] for r in rows][::-1]
    yy = np.arange(len(rows))
    ax.hlines(yy, 0, 1, color="#DCE2E4", lw=1.2)
    for yi, value, fraction in zip(yy, values, fractions):
        col = TEAL if value == 1 else RUST if value == 0 else GOLD
        ax.scatter(value, yi, s=65, color=col, edgecolor=WHITE, linewidth=0.7, zorder=3)
        offset = -0.055 if value == 1 else 0.055
        ax.text(
            value + offset,
            yi + 0.20,
            fraction,
            ha="right" if value == 1 else "left",
            va="bottom",
            fontsize=7.8,
            color=col,
            fontweight="bold",
        )
    ax.set_yticks(yy, labels)
    ax.set_xticks([0, 1], ["not established", "established"])
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.55, len(rows) - 0.35)
    ax.set_title("Evidence boundary", loc="left", fontweight="bold")
    clean_axis(ax, "x")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "extended_data_fig8_study4p_constructibility.pdf", dpi=600)
    fig.savefig(OUT / "extended_data_fig8_study4p_constructibility.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
