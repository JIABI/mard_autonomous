#!/usr/bin/env python3
"""Plot frozen HTE03/HTE04 CTRP results without modifying evidence outputs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
OPAL = ROOT / "OPAL_G3"
CAL = OPAL / "outputs" / "opal_hte03_ctrp_calibration_v1"
LOCKED = OPAL / "outputs" / "opal_hte04_ctrp_independent_evaluation_v1"
OUT = HERE / "figs_v2"
SOURCE = HERE / "figure_source_data"

TEAL = "#2F7C76"
BLUE = "#315D82"
GOLD = "#B48743"
GREY = "#6E767B"
LIGHT = "#DDE5E8"
RED = "#A84A44"


def style() -> None:
    mpl.rcParams.update({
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
        "savefig.bbox": "tight",
    })


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.13, 1.08, label, transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top",
    )


def prepare() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    SOURCE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    tau = pd.read_csv(CAL / "raw" / "tau_calibration_ledger.csv")
    tau_source = tau[[
        "tau", "n_null_families", "false_activations",
        "false_activation_cp_upper", "risk_target", "total_activations",
        "active_selection_rate", "qualifies_risk_rule", "selected_threshold",
    ]].copy()
    for name in (
        "main_fig6a_calibration_thresholds.csv",
        "extended_data_fig7a_calibration_thresholds.csv",
    ):
        tau_source.to_csv(SOURCE / name, index=False)

    assignments = pd.read_csv(
        LOCKED / "raw" / "locked_policy_assignment_frozen.csv",
        dtype={"family_id": str},
    )
    primary = pd.read_csv(
        LOCKED / "raw" / "locked_family_primary_evaluation.csv",
        dtype={"family_id": str},
        keep_default_na=False,
    )
    merged = assignments[[
        "family_id", "candidate_action", "selected_action", "score", "active",
        "fallback",
    ]].merge(
        primary[[
            "family_id", "truth_stratum_evaluation_only",
            "oracle_headroom", "paired_gain_vs_fixed",
        ]],
        on="family_id", validate="one_to_one",
    )
    for name in (
        "main_fig6b_score_headroom.csv",
        "extended_data_fig7b_score_headroom.csv",
    ):
        merged.to_csv(SOURCE / name, index=False)

    values = pd.concat([
        merged[["family_id", "truth_stratum_evaluation_only", "oracle_headroom"]]
        .rename(columns={"oracle_headroom": "value"})
        .assign(metric="Full-state oracle headroom"),
        merged[["family_id", "truth_stratum_evaluation_only", "paired_gain_vs_fixed"]]
        .rename(columns={"paired_gain_vs_fixed": "value"})
        .assign(metric="Executed gain vs fixed K2"),
    ], ignore_index=True)
    for name in (
        "main_fig6c_measured_value_distributions.csv",
        "extended_data_fig7c_measured_value_distributions.csv",
    ):
        values.to_csv(SOURCE / name, index=False)

    summary = json.loads(
        (LOCKED / "reports" / "locked_evaluation_summary.json").read_text()
    )
    stratum_summary = pd.read_csv(
        LOCKED / "raw" / "locked_summary_by_stratum.csv"
    )
    all_row = stratum_summary[
        stratum_summary["lambda"].eq(0.01)
        & stratum_summary["truth_stratum"].eq("ALL")
    ].iloc[0]
    intervals = pd.DataFrame([
        {
            "endpoint": "NULL false activation",
            "n": summary["null_risk"]["n_null"],
            "events": summary["null_risk"]["false_activations"],
            "point": summary["null_risk"]["point"],
            "lower": 0.0,
            "upper": summary["null_risk"]["exact_cp_upper"],
            "interval": "one-sided 99.5% exact upper bound",
            "binding": True,
        },
        {
            "endpoint": "All-family activation",
            "n": summary["n_locked_families"],
            "events": summary["active_count"],
            "point": float(all_row["active_rate"]),
            "lower": float(all_row["active_rate_ci_lo"]),
            "upper": float(all_row["active_rate_ci_hi"]),
            "interval": "two-sided 95% exact interval",
            "binding": False,
        },
        {
            "endpoint": "POSITIVE sensitivity",
            "n": summary["positive_sensitivity_estimation_only"]["n_positive"],
            "events": summary["positive_sensitivity_estimation_only"]["active"],
            "point": summary["positive_sensitivity_estimation_only"]["point"],
            "lower": summary["positive_sensitivity_estimation_only"][
                "exact_95_ci_lo"
            ],
            "upper": summary["positive_sensitivity_estimation_only"][
                "exact_95_ci_hi"
            ],
            "interval": "two-sided 95% exact interval",
            "binding": False,
        },
    ])
    for name in (
        "main_fig6d_endpoint_intervals.csv",
        "extended_data_fig7d_endpoint_intervals.csv",
    ):
        intervals.to_csv(SOURCE / name, index=False)
    return tau_source, merged, values, intervals


def plot() -> None:
    style()
    tau, merged, values, intervals = prepare()
    fig = plt.figure(figsize=(7.2, 6.10))
    gs = fig.add_gridspec(2, 2, hspace=0.74, wspace=0.78, width_ratios=[1.0, 1.14])
    axa, axb, axc, axd = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]

    # a: calibration risk curve
    axa.plot(
        tau["tau"], tau["false_activation_cp_upper"],
        color=BLUE, marker="o", lw=2, ms=5,
    )
    axa.axhline(0.05, color=RED, ls="--", lw=1.4, label="Risk limit 0.05")
    axa.axvline(0.5, color=TEAL, ls="-", lw=1.6, label=r"Frozen $\tau=0.5$")
    axa.scatter(
        [0.5],
        tau.loc[tau["selected_threshold"].astype(bool), "false_activation_cp_upper"],
        s=85, marker="*", color=TEAL, edgecolor="white", linewidth=0.7, zorder=4,
    )
    for row in tau.itertuples():
        if row.tau in {0.0, 0.5}:
            axa.annotate(
                f"{int(row.false_activations)}/{int(row.n_null_families)}",
                (row.tau, row.false_activation_cp_upper),
                xytext=(5, 8), textcoords="offset points", fontsize=8.5,
            )
    axa.set(
        xlabel=r"Candidate threshold $\tau$",
        ylabel="99.5% NULL-risk upper bound",
        ylim=(0, 0.076),
    )
    axa.legend(frameon=False, loc="upper right")
    panel_label(axa, "a")

    # b: observable score versus outcome-defined opportunity
    colors = {"NULL": GREY, "AMBIGUOUS": GOLD, "POSITIVE": TEAL}
    markers = {"NULL": "o", "AMBIGUOUS": "D", "POSITIVE": "^"}
    for group in ["NULL", "AMBIGUOUS", "POSITIVE"]:
        frame = merged[
            merged["truth_stratum_evaluation_only"].eq(group)
        ]
        axb.scatter(
            frame["score"], frame["oracle_headroom"],
            s=28 if group == "NULL" else 55,
            c=colors[group], marker=markers[group],
            alpha=0.48 if group == "NULL" else 0.9,
            linewidth=0, label=f"{group} (n={len(frame)})",
        )
    axb.axvline(0.5, color=RED, ls="--", lw=1.4)
    axb.text(
        0.492, 0.97, r"activation threshold $\tau=0.5$",
        transform=axb.get_xaxis_transform(), ha="right", va="top",
        fontsize=8.5, color=RED,
    )
    axb.set(
        xlabel="Frozen observable-only score",
        ylabel="measured full-state headroom",
        xlim=(-0.015, 0.53),
    )
    axb.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20),
        ncol=3, columnspacing=0.9, handletextpad=0.4,
    )
    panel_label(axb, "b")

    # c: available versus recovered value, separated horizontally so the
    # zero-gain distribution does not collapse under the headroom tail.
    positions = {"Full-state oracle headroom": 0, "Executed gain vs fixed K2": 1}
    rng = np.random.default_rng(20260727)
    for metric, position in positions.items():
        frame = values[values["metric"].eq(metric)]
        jitter = rng.normal(0, 0.045, len(frame))
        axc.scatter(
            frame["value"],
            np.full(len(frame), position) + jitter,
            c=[
                colors[value]
                for value in frame["truth_stratum_evaluation_only"]
            ],
            s=18, alpha=0.45, linewidth=0,
        )
        axc.boxplot(
            frame["value"], positions=[position], widths=0.34, vert=False,
            showfliers=False, patch_artist=True,
            boxprops={"facecolor": LIGHT, "edgecolor": BLUE},
            medianprops={"color": BLUE, "linewidth": 1.6},
            whiskerprops={"color": BLUE},
            capprops={"color": BLUE},
        )
    axc.axvline(0, color="#222222", lw=0.8)
    axc.set_yticks([0, 1], ["Full-state\nheadroom", "Executed gain\nvs fixed $K=2$"])
    axc.set_xscale("symlog", linthresh=0.01, linscale=0.8)
    axc.set_xlim(-0.001, 0.58)
    axc.set_xlabel("Measured value contrast (symlog)")
    axc.text(
        0.98, 0.96,
        "Mean headroom = 0.0132\nMean executed gain = 0",
        transform=axc.transAxes, ha="right", va="top", fontsize=8.8,
    )
    panel_label(axc, "c")

    # d: exact rates and bounds
    y = np.arange(len(intervals))[::-1]
    for index, row in enumerate(intervals.itertuples()):
        yy = y[index]
        color = TEAL if row.binding else BLUE
        axd.errorbar(
            row.point, yy,
            xerr=np.array([[row.point - row.lower], [row.upper - row.point]]),
            fmt="o", color=color, ecolor=color,
            elinewidth=2, capsize=4, ms=6,
        )
        axd.text(
            0.49, yy,
            f"{int(row.events)}/{int(row.n)}; upper {row.upper:.3f}",
            va="center", ha="right", fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.94},
        )
    axd.axvline(0.05, color=RED, ls="--", lw=1.3)
    axd.text(
        0.052, 1.04, "binding risk limit",
        transform=axd.get_xaxis_transform(), color=RED,
        ha="left", va="bottom", fontsize=8.5,
    )
    axd.set_yticks(y, ["NULL false\nactivation", "all-family\nactivation", "POSITIVE\nsensitivity"])
    axd.set(xlabel="Activation probability", xlim=(-0.01, 0.51), ylim=(-0.65, 2.65))
    axd.text(
        0.98, 0.66,
        "Paired gain = 0\none-sided 97.5% lower bound = 0",
        transform=axd.transAxes, ha="right", va="center", fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.94},
    )
    panel_label(axd, "d")

    fig.savefig(OUT / "extended_data_fig7_ctrp_diagnostics.pdf")
    fig.savefig(OUT / "extended_data_fig7_ctrp_diagnostics.png", dpi=400)
    plt.close(fig)


def plot_main_figure(
    tau: pd.DataFrame,
    merged: pd.DataFrame,
    intervals: pd.DataFrame,
) -> None:
    """Main-text view of measured opportunity versus the frozen policy score."""
    # Use the full double-column canvas.  The previous 0.78/0.70 inter-panel
    # spacing compressed each plotting area relative to the other main figures.
    fig = plt.figure(figsize=(7.2, 6.20))
    gs = fig.add_gridspec(
        2, 2,
        left=0.095, right=0.985, bottom=0.090, top=0.965,
        hspace=0.52, wspace=0.46,
    )
    axa, axb, axc, axd = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for ax, letter in zip([axa, axb, axc, axd], "abcd"):
        panel_label(ax, letter)

    # a | Calibration changed the policy.
    axa.plot(
        tau["tau"], tau["false_activation_cp_upper"],
        color=BLUE, marker="o", lw=1.8, ms=4.5,
    )
    axa.axhline(0.05, color=RED, ls="--", lw=1.25)
    axa.axvline(0.5, color=TEAL, ls="-", lw=1.35)
    for threshold, text, text_xy in [
        (0.0, "6/236; UCB 0.065", (0.48, 0.071)),
        (0.5, "0/236; UCB 0.022", (0.78, 0.029)),
    ]:
        row = tau.loc[np.isclose(tau["tau"], threshold)].iloc[0]
        axa.annotate(
            text, (threshold, row["false_activation_cp_upper"]),
            xytext=text_xy, textcoords="data", fontsize=7.7,
            ha="left", va="center",
            arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.7},
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.94),
        )
    axa.text(0.98, 0.96, r"frozen $\tau=0.5$", transform=axa.transAxes,
             ha="right", va="top", color=TEAL, fontsize=8.2, fontweight="bold")
    axa.set(
        xlabel=r"candidate threshold $\tau$",
        ylabel="99.5% NULL-risk upper bound",
        ylim=(0, 0.078),
    )
    axa.set_title("Risk-constrained calibration", loc="left", fontweight="bold")

    # b | The frozen observable-policy score does not rank measured opportunity.
    order = ["NULL", "AMBIGUOUS", "POSITIVE"]
    colors = {"NULL": GREY, "AMBIGUOUS": GOLD, "POSITIVE": TEAL}
    ymap = {name: i for i, name in enumerate(order)}
    rng = np.random.default_rng(20260727)
    for group in order:
        frame = merged[merged["truth_stratum_evaluation_only"].eq(group)]
        yy = np.full(len(frame), ymap[group]) + rng.normal(0, 0.055, len(frame))
        axb.scatter(
            frame["score"], yy,
            s=20 if group == "NULL" else 52,
            color=colors[group], alpha=0.38 if group == "NULL" else 0.92,
            edgecolor="none",
        )
    axb.axvline(0.5, color=RED, ls="--", lw=1.3)
    max_score = float(merged["score"].max())
    axb.annotate(
        f"maximum score {max_score:.4f}",
        xy=(max_score, 0), xytext=(max_score - 0.02, 0.65),
        ha="right", va="bottom", fontsize=8.0, color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.8},
    )
    axb.text(0.495, 2.36, r"$\tau=0.5$", ha="right", va="top",
             color=RED, fontsize=8.1, fontweight="bold")
    axb.set_yticks(range(3), ["NULL\n$n=244$", "ambiguous\n$n=3$", "positive\n$n=7$"])
    axb.set_xlim(-0.015, 0.525)
    axb.set_ylim(-0.45, 2.45)
    axb.set_xlabel("observable-only score")
    axb.set_title("Frozen scores do not rank headroom", loc="left", fontweight="bold")

    # c | The outcome-defined opportunity is nevertheless substantial.
    groups = [
        merged[merged["truth_stratum_evaluation_only"].eq(group)]["oracle_headroom"]
        for group in order
    ]
    # A horizontal symlog display reveals the small NULL/ambiguous distributions
    # without compressing the much larger POSITIVE opportunity.
    bp = axc.boxplot(
        groups, positions=np.arange(3), widths=0.46, showfliers=False,
        vert=False,
        patch_artist=True,
        boxprops={"facecolor": "#E7ECEE", "edgecolor": BLUE},
        medianprops={"color": BLUE, "linewidth": 1.4},
        whiskerprops={"color": BLUE}, capprops={"color": BLUE},
    )
    for j, (group, vals) in enumerate(zip(order, groups)):
        axc.scatter(
            vals,
            np.full(len(vals), j) + rng.normal(0, 0.055, len(vals)),
            s=18 if group == "NULL" else 46, color=colors[group],
            alpha=0.35 if group == "NULL" else 0.9, edgecolor="none",
        )
    pos_mean = float(groups[-1].mean())
    axc.vlines(pos_mean, 1.72, 2.28, color=TEAL, lw=2.0)
    axc.annotate(
        f"positive mean {pos_mean:.3f}",
        xy=(pos_mean, 2.0), xytext=(0.085, 2.36),
        ha="left", va="bottom", color=TEAL, fontsize=7.8, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.8},
    )
    axc.set_yticks(range(3), ["NULL", "ambiguous", "positive"])
    axc.set_xscale("symlog", linthresh=0.01, linscale=0.8)
    axc.set_xlim(-0.001, 0.58)
    axc.set_xlabel("measured full-state opportunity (symlog)")
    axc.set_title("Measured opportunity persists", loc="left", fontweight="bold")

    # d | The locked claim separates risk control from value recovery.
    endpoint_labels = ["NULL false\nactivation", "all-family\nactivation", "positive-family\nsensitivity"]
    yy = np.arange(len(intervals))[::-1]
    for index, row in enumerate(intervals.itertuples()):
        color = TEAL if row.binding else BLUE
        axd.errorbar(
            row.point, yy[index],
            xerr=np.array([[row.point - row.lower], [row.upper - row.point]]),
            fmt="o", color=color, ecolor=color, elinewidth=1.8,
            capsize=3.5, ms=5.5,
        )
        axd.text(
            0.465, yy[index], f"{int(row.events)}/{int(row.n)}",
            va="center", ha="right", fontsize=8.1,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.94),
        )
    axd.axvline(0.05, color=RED, ls="--", lw=1.2)
    axd.set_yticks(yy, ["NULL false\nactivation", "all-family\nactivation", "positive\nsensitivity"])
    axd.set_xlim(-0.01, 0.49)
    axd.set_ylim(-0.55, 2.55)
    axd.set_xlabel("activation probability")
    axd.set_title("Locked risk and value endpoints", loc="left", fontweight="bold")
    axd.text(
        0.98, 0.30,
        "executed gain = 0\njoint value claim not supported",
        transform=axd.transAxes, ha="right", va="bottom",
        fontsize=7.7, color=RED,
    )

    for ax in [axa, axb, axc, axd]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#DDE4E7", lw=0.55, alpha=0.75)
        ax.set_axisbelow(True)
    fig.savefig(OUT / "main_fig6_external_measured_outcomes.pdf")
    fig.savefig(OUT / "main_fig6_external_measured_outcomes.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    style()
    tau_data, merged_data, _, interval_data = prepare()
    plot_main_figure(tau_data, merged_data, interval_data)
    plot()
