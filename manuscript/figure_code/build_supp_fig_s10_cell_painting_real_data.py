#!/usr/bin/env python3
"""Build current Supplementary Figure S11 from frozen real Cell Painting data.

The script and output stem retain ``s10`` as a legacy provenance identifier;
two evidence figures inserted earlier in the Supplement now make this Fig. S11.

The script stages only the columns needed for the figure, records deterministic
source bindings, and then renders four evidence-bearing panels:

1. frozen predicted gain versus measured realized gain for final-test units;
2. selected versus nonselected empirical gain distributions;
3. plate-block bootstrap and leave-one-block-out stability;
4. fixed-assignment value across acquisition costs.

Technical failures are retained as a separate count/score strip. They are never
assigned an artificial realized-gain value.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
STAGE_DIR = PACKAGE_ROOT / "figure_source_data"
FIGURE_DIR = PACKAGE_ROOT / "figures"

ASSIGNMENT_SOURCE = (
    REPO_ROOT
    / "CODE_AND_RESULTS/OPAL_G3/governance/opal_cpg0012_v5_final_test_freeze"
    / "final_preoutcome_assignments.csv"
)
OUTCOME_SOURCE = (
    REPO_ROOT
    / "CODE_AND_RESULTS/OPAL_G3/outputs/opal_cpg0012_v5_final_test"
    / "final_outcomes.csv"
)
COMPARATOR_SOURCE = (
    REPO_ROOT
    / "CODE_AND_RESULTS/OPAL_G3/outputs/opal_cpg0012_v5_final_test"
    / "final_comparator_battery.csv"
)
POSTHOC_ROOT = (
    REPO_ROOT
    / "ZENODO_COMPLETE_EXPERIMENT_DATA_21859443_20260810/STAGING"
    / "OPAL_COMPLETE_EXPERIMENT_DATA_V1_3_0/04_CPG0012_POSTHOC_ANALYSES"
)
BOOTSTRAP_SOURCE = (
    POSTHOC_ROOT
    / "plate_block_sensitivity/opal_plate_block_percentile_bootstrap_draws.csv"
)
LOO_SOURCE = POSTHOC_ROOT / "plate_block_sensitivity/opal_leave_one_block_out.csv"
COST_SOURCE = (
    POSTHOC_ROOT
    / "fixed_assignment_cost_sensitivity/fixed_assignment_cost_sweep.csv"
)

UNIT_STAGE = STAGE_DIR / "supp_fig_s10_cell_painting_units.csv"
BOOTSTRAP_STAGE = STAGE_DIR / "supp_fig_s10_block_bootstrap_executed_value.csv"
LOO_STAGE = STAGE_DIR / "supp_fig_s10_leave_one_block_out_executed_value.csv"
COST_STAGE = STAGE_DIR / "supp_fig_s10_fixed_assignment_value_by_cost.csv"
REFERENCE_STAGE = STAGE_DIR / "supp_fig_s10_opal_reference_metrics.csv"
MANIFEST_STAGE = STAGE_DIR / "supp_fig_s10_source_manifest.json"
STAGED_INPUTS = (
    UNIT_STAGE,
    BOOTSTRAP_STAGE,
    LOO_STAGE,
    COST_STAGE,
    REFERENCE_STAGE,
    MANIFEST_STAGE,
)

OUTPUT_STEM = FIGURE_DIR / "supp_fig_s10_cell_painting_real_data_validation"

# Color roles remain distinct through both hue and line/marker style.
TEAL = "#007C78"
TEAL_LIGHT = "#A8D9D4"
NAVY = "#315D82"
SKY = "#56B4E9"
GOLD = "#B48743"
VERMILLION = "#B04A3A"
PURPLE = "#8B6FA9"
DARK = "#26282B"
GRAY = "#70777B"
MID_GRAY = "#A9B0B3"
LIGHT_GRAY = "#DDE3E5"
PALE_GRAY = "#F1F3F4"


def apply_style() -> None:
    """Apply full-width Science Advances-compatible typography."""

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.default": "regular",
            "font.size": 7.4,
            "axes.labelsize": 7.6,
            "axes.titlesize": 8.2,
            "axes.titleweight": "bold",
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "savefig.transparent": False,
        }
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_source(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, float_format="%.12g")
    temporary.replace(path)


def stage_sources() -> None:
    """Create compact plotting tables from canonical frozen sources."""

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    assignments = pd.read_csv(ASSIGNMENT_SOURCE)
    outcomes = pd.read_csv(OUTCOME_SOURCE)
    comparator = pd.read_csv(COMPARATOR_SOURCE)
    bootstrap = pd.read_csv(BOOTSTRAP_SOURCE)
    leave_one_out = pd.read_csv(LOO_SOURCE)
    cost = pd.read_csv(COST_SOURCE)

    if len(assignments) != 11265 or assignments["unit_id"].nunique() != 11265:
        raise ValueError("Expected 11,265 unique frozen assignment rows")
    if len(outcomes) != 11265 or outcomes["unit_id"].nunique() != 11265:
        raise ValueError("Expected 11,265 unique final outcome rows")

    units = assignments.merge(
        outcomes,
        on=["unit_id", "partition", "feature_complete"],
        how="inner",
        validate="one_to_one",
    )
    units = units[
        [
            "unit_id",
            "partition",
            "feature_complete",
            "predicted_gain",
            "opal_v5_final_test_active",
            "outcome_status",
            "truth",
            "gain",
        ]
    ].rename(
        columns={
            "opal_v5_final_test_active": "opal_selected",
            "gain": "realized_gain",
        }
    )
    units["measured_outcome"] = units["outcome_status"].eq("MEASURED")

    measured_count = int(units["measured_outcome"].sum())
    failure_count = int((~units["measured_outcome"]).sum())
    selected_count = int(units["opal_selected"].sum())
    selected_measured_count = int(
        (units["opal_selected"] & units["measured_outcome"]).sum()
    )
    if (measured_count, failure_count, selected_count, selected_measured_count) != (
        11002,
        263,
        595,
        586,
    ):
        raise ValueError("Final-unit outcome or selection counts changed")
    if units.loc[units["measured_outcome"], "realized_gain"].isna().any():
        raise ValueError("A measured outcome is missing realized gain")
    if units.loc[~units["measured_outcome"], "realized_gain"].notna().any():
        raise ValueError("A technical failure has an unexpected realized gain")

    bootstrap_stage = bootstrap[["executed_value"]].copy()
    loo_stage = leave_one_out[["removed_plate_map_name", "executed_value"]].copy()
    cost_stage = cost[
        [
            "cost",
            "method",
            "n_primary",
            "n_active",
            "activation_coverage",
            "mean_executed_gain_least_favourable",
            "executed_value_95_bca_lcb",
            "assignments_fixed_from_cost",
            "gate_retrained",
            "gate_reselected",
        ]
    ].copy()
    if len(bootstrap_stage) != 20000:
        raise ValueError("Expected 20,000 plate-block bootstrap draws")
    if len(loo_stage) != 80:
        raise ValueError("Expected 80 leave-one-block-out estimates")
    if len(cost_stage) != 198 or cost_stage["cost"].nunique() != 33:
        raise ValueError("Expected six rules across 33 fixed-assignment costs")
    if cost_stage["gate_retrained"].any() or cost_stage["gate_reselected"].any():
        raise ValueError("Cost sweep unexpectedly retrains or reselects a gate")
    if not np.isclose(cost_stage["assignments_fixed_from_cost"], 0.02).all():
        raise ValueError("Cost sweep assignments are not frozen at cost 0.02")

    reference = comparator.loc[
        comparator["method"].eq("opal_v5_final_test"),
        [
            "method",
            "n_primary",
            "n_active",
            "activation_coverage",
            "mean_executed_gain_worst_case",
            "executed_value_95_bca_lcb",
            "additional_wells_authorized",
        ],
    ].copy()
    if len(reference) != 1:
        raise ValueError("Expected one frozen OPAL comparator row")

    atomic_csv(units, UNIT_STAGE)
    atomic_csv(bootstrap_stage, BOOTSTRAP_STAGE)
    atomic_csv(loo_stage, LOO_STAGE)
    atomic_csv(cost_stage, COST_STAGE)
    atomic_csv(reference, REFERENCE_STAGE)

    measured = units.loc[units["measured_outcome"]].copy()
    source_paths = [
        ASSIGNMENT_SOURCE,
        OUTCOME_SOURCE,
        COMPARATOR_SOURCE,
        BOOTSTRAP_SOURCE,
        LOO_SOURCE,
        COST_SOURCE,
    ]
    staged_paths = [
        UNIT_STAGE,
        BOOTSTRAP_STAGE,
        LOO_STAGE,
        COST_STAGE,
        REFERENCE_STAGE,
    ]
    manifest = {
        "artifact": "Supplementary Figure S11 (legacy s10 filename retained)",
        "evidence_class": "real Cell Painting final-test and archived post hoc results",
        "canonical_sources": {
            relative_source(path): {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in source_paths
        },
        "staged_tables": {
            path.name: {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "rows": int(pd.read_csv(path).shape[0]),
            }
            for path in staged_paths
        },
        "verified_counts": {
            "final_units": int(len(units)),
            "measured_outcomes": measured_count,
            "technical_failures": failure_count,
            "feature_complete_technical_failures": int(
                ((~units["measured_outcome"]) & units["feature_complete"]).sum()
            ),
            "feature_incomplete_technical_failures": int(
                ((~units["measured_outcome"]) & (~units["feature_complete"])).sum()
            ),
            "opal_selected_total": selected_count,
            "opal_selected_measured": selected_measured_count,
            "block_bootstrap_draws": int(len(bootstrap_stage)),
            "leave_one_block_out_estimates": int(len(loo_stage)),
            "cost_grid_points_per_rule": int(cost_stage["cost"].nunique()),
        },
        "descriptive_statistics": {
            "pearson_predicted_vs_realized_measured": float(
                measured["predicted_gain"].corr(measured["realized_gain"])
            ),
            "selected_measured_gain_mean": float(
                measured.loc[measured["opal_selected"], "realized_gain"].mean()
            ),
            "nonselected_measured_gain_mean": float(
                measured.loc[~measured["opal_selected"], "realized_gain"].mean()
            ),
            "block_bootstrap_executed_value_percentile_2p5": float(
                bootstrap_stage["executed_value"].quantile(0.025)
            ),
            "block_bootstrap_executed_value_percentile_97p5": float(
                bootstrap_stage["executed_value"].quantile(0.975)
            ),
            "leave_one_block_out_executed_value_min": float(
                loo_stage["executed_value"].min()
            ),
            "leave_one_block_out_executed_value_max": float(
                loo_stage["executed_value"].max()
            ),
        },
    }
    temporary_manifest = MANIFEST_STAGE.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_manifest.replace(MANIFEST_STAGE)


def load_staged() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    units = pd.read_csv(UNIT_STAGE)
    bootstrap = pd.read_csv(BOOTSTRAP_STAGE)
    leave_one_out = pd.read_csv(LOO_STAGE)
    cost = pd.read_csv(COST_STAGE)
    reference = pd.read_csv(REFERENCE_STAGE)
    return units, bootstrap, leave_one_out, cost, reference


def panel_label(fig: plt.Figure, ax: plt.Axes, label: str, dx: float = 0.118) -> None:
    del fig
    ax.text(
        -dx,
        1.045,
        label,
        transform=ax.transAxes,
        fontsize=9.4,
        fontweight="bold",
        ha="left",
        va="center",
        color=DARK,
        clip_on=False,
    )


def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.sort(values)
    probabilities = np.arange(1, len(ordered) + 1, dtype=float) / len(ordered)
    return ordered, probabilities


def draw_panel_a(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    units: pd.DataFrame,
) -> tuple[plt.Axes, plt.Axes]:
    grid = spec.subgridspec(2, 1, height_ratios=[5.0, 1.02], hspace=0.03)
    ax = fig.add_subplot(grid[0, 0])
    strip = fig.add_subplot(grid[1, 0], sharex=ax)

    measured = units.loc[units["measured_outcome"]].copy()
    not_selected = measured.loc[~measured["opal_selected"]]
    selected = measured.loc[measured["opal_selected"]]

    ax.scatter(
        not_selected["predicted_gain"],
        not_selected["realized_gain"],
        s=5.0,
        color=GRAY,
        alpha=0.22,
        linewidths=0,
        label=f"Not selected, n={len(not_selected):,}",
        zorder=1,
    )
    ax.scatter(
        selected["predicted_gain"],
        selected["realized_gain"],
        s=9.0,
        color=TEAL,
        alpha=0.64,
        linewidths=0,
        label=f"OPAL selected, n={len(selected):,}",
        zorder=2,
    )
    ax.axhline(0, color=DARK, linewidth=0.65, linestyle=(0, (3, 2)), zorder=0)
    ax.set_xlim(-0.070, 0.115)
    ax.set_ylim(-0.73, 0.68)
    ax.set_ylabel("Realized gain")
    ax.set_title("Frozen scores versus realized gain (11,265 units)", loc="left", pad=4)
    ax.tick_params(axis="x", labelbottom=False)
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.45, alpha=0.7)
    ax.legend(loc="upper left", handletextpad=0.35, borderaxespad=0.2)

    pearson = measured["predicted_gain"].corr(measured["realized_gain"])
    ax.text(
        0.985,
        0.035,
        f"n={len(measured):,} measured\nPearson r={pearson:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        color=DARK,
    )

    failures = units.loc[~units["measured_outcome"]]
    scored_failures = failures.loc[failures["feature_complete"]]
    incomplete_failures = failures.loc[~failures["feature_complete"]]
    strip.scatter(
        scored_failures.loc[~scored_failures["opal_selected"], "predicted_gain"],
        np.full((~scored_failures["opal_selected"]).sum(), -0.43),
        marker="|",
        s=40,
        linewidths=0.75,
        color=GRAY,
        alpha=0.7,
    )
    strip.scatter(
        scored_failures.loc[scored_failures["opal_selected"], "predicted_gain"],
        np.full(scored_failures["opal_selected"].sum(), -0.43),
        marker="|",
        s=52,
        linewidths=1.1,
        color=TEAL,
        alpha=0.95,
    )
    strip.set_ylim(-1.05, 1.25)
    strip.set_yticks([])
    strip.set_xlabel("Frozen predicted gain")
    strip.spines["left"].set_visible(False)
    strip.spines["right"].set_visible(False)
    strip.spines["top"].set_visible(False)
    strip.text(
        0.005,
        0.98,
        f"Technical failures (n={len(failures)}): {len(scored_failures)} scored, "
        f"including {int(scored_failures['opal_selected'].sum())} selected (ticks)\n"
        f"{len(incomplete_failures)} feature-incomplete; no realized gain assigned",
        transform=strip.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=DARK,
        linespacing=1.08,
    )
    return ax, strip


def draw_panel_b(ax: plt.Axes, units: pd.DataFrame) -> None:
    measured = units.loc[units["measured_outcome"]]
    summaries: dict[bool, tuple[int, float, float]] = {}
    groups = [
        (False, "Not selected", GRAY, (0, (3, 2))),
        (True, "OPAL selected", TEAL, "solid"),
    ]
    for selected_flag, label, color, linestyle in groups:
        values = measured.loc[
            measured["opal_selected"].eq(selected_flag), "realized_gain"
        ].to_numpy()
        x, y = ecdf(values)
        mean = float(np.mean(values))
        median = float(np.median(values))
        summaries[selected_flag] = (len(values), mean, median)
        ax.plot(
            x,
            y,
            color=color,
            linewidth=1.45 if selected_flag else 1.15,
            linestyle=linestyle,
        )
        ax.scatter(
            [mean],
            [0.035 if selected_flag else 0.075],
            color=color,
            s=18,
            marker="v" if selected_flag else "o",
            edgecolors="white",
            linewidths=0.35,
            zorder=4,
        )

    ax.axvline(0, color=DARK, linewidth=0.65, linestyle=(0, (3, 2)))
    ax.set_xlim(-0.72, 0.67)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Measured realized gain")
    ax.set_ylabel("Empirical cumulative probability")
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
    ax.set_title("Selection enriches gain, with broad overlap", loc="left", pad=4)
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.45, alpha=0.7)
    nonselected_n, nonselected_mean, nonselected_median = summaries[False]
    selected_n, selected_mean, selected_median = summaries[True]
    ax.text(
        0.025,
        0.965,
        f"Not selected (n={nonselected_n:,})\n"
        f"mean={nonselected_mean:.3f}; median={nonselected_median:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=GRAY,
        linespacing=1.08,
    )
    ax.text(
        0.025,
        0.855,
        f"OPAL selected (n={selected_n:,})\n"
        f"mean={selected_mean:.3f}; median={selected_median:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=TEAL,
        linespacing=1.08,
    )


def draw_panel_c(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    bootstrap: pd.DataFrame,
    leave_one_out: pd.DataFrame,
    reference: pd.DataFrame,
) -> tuple[plt.Axes, plt.Axes]:
    grid = spec.subgridspec(2, 1, height_ratios=[4.6, 1.05], hspace=0.04)
    ax = fig.add_subplot(grid[0, 0])
    strip = fig.add_subplot(grid[1, 0], sharex=ax)

    draws = bootstrap["executed_value"].to_numpy() * 1000.0
    loo = leave_one_out["executed_value"].to_numpy() * 1000.0
    observed = float(reference["mean_executed_gain_worst_case"].iloc[0]) * 1000.0
    low, high = np.quantile(draws, [0.025, 0.975])

    ax.axvspan(low, high, color=TEAL_LIGHT, alpha=0.32, linewidth=0)
    ax.hist(
        draws,
        bins=52,
        color=TEAL_LIGHT,
        edgecolor=TEAL,
        linewidth=0.35,
        alpha=0.88,
    )
    ax.axvline(0, color=DARK, linewidth=0.65, linestyle=(0, (3, 2)))
    ax.axvline(observed, color=TEAL, linewidth=1.4)
    ax.set_ylabel("Block-bootstrap draws")
    ax.set_title("Plate-block perturbations preserve central value", loc="left", pad=4)
    ax.tick_params(axis="x", labelbottom=False)
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.45, alpha=0.7)
    ax.text(
        0.015,
        0.95,
        f"20,000 draws\ncentral 95%: {low:.3f} to {high:.3f}\n"
        f"full sample: {observed:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=DARK,
    )

    strip.scatter(
        loo,
        np.zeros_like(loo),
        marker="|",
        s=58,
        linewidths=0.85,
        color=NAVY,
        alpha=0.78,
    )
    strip.axvline(observed, color=TEAL, linewidth=1.4)
    strip.set_ylim(-0.75, 0.75)
    strip.set_yticks([])
    strip.set_xlabel(r"Executed value per final unit ($\times 10^{-3}$)")
    strip.spines["left"].set_visible(False)
    strip.spines["right"].set_visible(False)
    strip.spines["top"].set_visible(False)
    strip.text(
        0.005,
        0.88,
        f"Leave one plate-map block out (n={len(loo)}): "
        f"{loo.min():.3f} to {loo.max():.3f}",
        transform=strip.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=NAVY,
    )
    ax.set_xlim(min(-2.65, draws.min() - 0.15), max(4.35, draws.max() + 0.15))
    return ax, strip


def draw_panel_d(ax: plt.Axes, cost: pd.DataFrame) -> None:
    display = {
        "always_fallback": ("Fallback", DARK, (0, (1.2, 2.0)), "s"),
        "forced_activation": ("Forced", VERMILLION, (0, (4.0, 2.0)), "x"),
        "simple_uncertainty_gate": ("Uncertainty", SKY, (0, (5.0, 2.0, 1.2, 2.0)), "^"),
        "expected_net_benefit": ("Expected net benefit", GOLD, "solid", "D"),
        "risk_only_gate": ("Risk-only", NAVY, (0, (2.0, 1.5)), "v"),
        "opal_v5_final_test": ("OPAL", TEAL, "solid", "o"),
    }
    plot_order = [
        "forced_activation",
        "simple_uncertainty_gate",
        "expected_net_benefit",
        "risk_only_gate",
        "always_fallback",
        "opal_v5_final_test",
    ]
    handles: list[Line2D | Patch] = []
    for method in plot_order:
        group = cost.loc[cost["method"].eq(method)].sort_values("cost")
        label, color, linestyle, marker = display[method]
        linewidth = 1.75 if method == "opal_v5_final_test" else 1.0
        alpha = 1.0 if method == "opal_v5_final_test" else 0.82
        ax.plot(
            group["cost"],
            group["mean_executed_gain_least_favourable"] * 1000.0,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            marker=marker,
            markersize=3.0 if method == "opal_v5_final_test" else 2.4,
            markevery=4,
            alpha=alpha,
            zorder=4 if method == "opal_v5_final_test" else 2,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                marker=marker,
                markersize=3.3,
                label=label,
            )
        )

        if method == "opal_v5_final_test":
            point = group["mean_executed_gain_least_favourable"].to_numpy() * 1000.0
            lower = group["executed_value_95_bca_lcb"].to_numpy() * 1000.0
            ax.fill_between(
                group["cost"].to_numpy(),
                lower,
                point,
                color=TEAL_LIGHT,
                alpha=0.48,
                linewidth=0,
                zorder=1,
            )

    handles.append(Patch(facecolor=TEAL_LIGHT, edgecolor="none", alpha=0.65, label="OPAL to 95% BCA LCB"))
    ax.axhline(0, color=DARK, linewidth=0.65, linestyle=(0, (3, 2)), zorder=0)
    ax.axvline(0.02, color=MID_GRAY, linewidth=0.85, linestyle=(0, (2, 2)), zorder=0)

    opal_current = cost.loc[
        cost["method"].eq("opal_v5_final_test") & np.isclose(cost["cost"], 0.02)
    ].iloc[0]
    ax.scatter(
        [0.02],
        [opal_current["mean_executed_gain_least_favourable"] * 1000.0],
        s=24,
        color=TEAL,
        edgecolor="white",
        linewidth=0.45,
        zorder=6,
    )
    ax.text(
        0.0215,
        float(opal_current["mean_executed_gain_least_favourable"] * 1000.0) + 1.0,
        "Frozen cost 0.02",
        fontsize=7.2,
        color=TEAL,
        ha="left",
        va="bottom",
    )

    ax.set_xlim(0, 0.08)
    ax.set_ylim(-60, 40)
    ax.set_xlabel("Acquisition cost per activated unit")
    ax.set_ylabel(r"Least-favourable executed value ($\times 10^{-3}$)")
    ax.set_title("Fixed assignments expose cost sensitivity", loc="left", pad=4)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}"))
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.45, alpha=0.7)
    ax.legend(
        handles=handles,
        loc="upper right",
        ncol=1,
        columnspacing=0.9,
        handlelength=2.1,
        handletextpad=0.45,
        labelspacing=0.25,
        borderaxespad=0.25,
    )
    ax.text(
        0.985,
        0.035,
        "Assignments fixed at cost 0.02; no retraining or reselection",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        color=GRAY,
    )


def build_figure(
    units: pd.DataFrame,
    bootstrap: pd.DataFrame,
    leave_one_out: pd.DataFrame,
    cost: pd.DataFrame,
    reference: pd.DataFrame,
) -> plt.Figure:
    apply_style()
    fig = plt.figure(figsize=(7.0, 6.15), layout="constrained")
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.08, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.12,
        hspace=0.14,
    )

    ax_a, _ = draw_panel_a(fig, grid[0, 0], units)
    ax_b = fig.add_subplot(grid[0, 1])
    draw_panel_b(ax_b, units)
    ax_c, _ = draw_panel_c(fig, grid[1, 0], bootstrap, leave_one_out, reference)
    ax_d = fig.add_subplot(grid[1, 1])
    draw_panel_d(ax_d, cost)

    panel_label(fig, ax_a, "A")
    panel_label(fig, ax_b, "B")
    panel_label(fig, ax_c, "C")
    panel_label(fig, ax_d, "D")
    return fig


def save_outputs(fig: plt.Figure) -> None:
    pdf = OUTPUT_STEM.with_suffix(".pdf")
    svg = OUTPUT_STEM.with_suffix(".svg")
    png = OUTPUT_STEM.with_suffix(".png")
    grayscale = OUTPUT_STEM.with_name(OUTPUT_STEM.name + "_grayscale").with_suffix(".png")

    fig.savefig(pdf)
    fig.savefig(svg)
    fig.savefig(png, dpi=600)
    with Image.open(png) as image:
        gray = ImageOps.grayscale(image)
        gray.save(grayscale, dpi=(600, 600), compress_level=6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--restage-from-canonical",
        action="store_true",
        help=(
            "Recreate the compact plotting tables from the canonical private/evidence "
            "workspace. The public release normally renders the deposited staged tables."
        ),
    )
    arguments = parser.parse_args()
    if arguments.restage_from_canonical:
        stage_sources()
    else:
        missing = [path for path in STAGED_INPUTS if not path.is_file()]
        if missing:
            names = ", ".join(path.name for path in missing)
            raise FileNotFoundError(f"Missing deposited staged inputs: {names}")
    data = load_staged()
    figure = build_figure(*data)
    save_outputs(figure)
    plt.close(figure)

    for path in [
        UNIT_STAGE,
        BOOTSTRAP_STAGE,
        LOO_STAGE,
        COST_STAGE,
        REFERENCE_STAGE,
        MANIFEST_STAGE,
        OUTPUT_STEM.with_suffix(".pdf"),
        OUTPUT_STEM.with_suffix(".svg"),
        OUTPUT_STEM.with_suffix(".png"),
        OUTPUT_STEM.with_name(OUTPUT_STEM.name + "_grayscale").with_suffix(".png"),
    ]:
        print(f"{path.relative_to(PACKAGE_ROOT)}\t{path.stat().st_size}")


if __name__ == "__main__":
    main()
