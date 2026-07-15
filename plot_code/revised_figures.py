"""Generate the evidence-first figures for the revised MRAD main text and SI.

All panels are computed from the numbered, frozen CSV files in
``output/statistics``.  No plotted value is entered by hand.  The script writes
vector PDFs to ``figs/revised`` and mirrored delivery copies to
``output/figures/revised``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import math

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
STAT = ROOT / "output" / "statistics"
FIG = ROOT / "figs" / "revised"
OUT = ROOT / "output" / "figures" / "revised"

FILES = {
    1: "1_Development_Bank_Ledger_empirical.csv",
    2: "2_Supplementary_Data_1_empirical.csv",
    3: "3_Supplementary_Data_2_empirical.csv",
    4: "4_Bank_Twin_Registry.csv",
    5: "5_Projection_Trajectory.csv",
    6: "6_Projection_Curvature.csv",
    7: "7_Certificate_Scan.csv",
    8: "8_Canonical_Refinement_Trajectory.csv",
    9: "9_Deployment_Decision_Trajectory.csv",
    10: "10_Deployment_Episode_Outcome.csv",
    11: "11_Prospective_Drift_Policy_Ledger.csv",
    12: "12_Run_Manifest.csv",
    13: "13_irec_bank_summary.csv",
    14: "14_certificate_alpha_summary.csv",
    15: "15_canonical_refinement_audit.csv",
    16: "16_transport_summary.csv",
    17: "17_margin_prediction_summary.csv",
    18: "18_prospective_prediction_summary.csv",
    19: "19_gate_roc_drift_summary.csv",
}


# Restrained, colour-blind-aware palette.  These are deliberately low-chroma
# print colours rather than screen primaries.  Semantic colour is always paired
# with a label, marker, line style or position, so the figures remain readable
# in greyscale and for readers with colour-vision deficiency.
INK = "#27343D"
GRID = "#D8DEE2"
MUTED = "#6F7980"
TEAL = "#2F7C76"
TEAL_LIGHT = "#8CB9B4"
NAVY = "#466B8A"
OCHRE = "#B48743"
VERMILION = "#A76759"
PURPLE = "#71819A"  # desaturated blue-grey; avoids a conspicuous violet
GREY = "#81888C"
PALE_GREY = "#C9CED1"

CLASS_ORDER = [
    "Immobile",
    "Mobile substitutable",
    "Boundary",
    "Mobile non-substitutable",
]
CLASS_SHORT = {
    "Immobile": "Immobile",
    "Mobile substitutable": "Mobile\nsubstitutable",
    "Boundary": "Boundary",
    "Mobile non-substitutable": "Mobile non-\nsubstitutable",
}
CLASS_COLORS = {
    "Immobile": GREY,
    "Mobile substitutable": NAVY,
    "Boundary": OCHRE,
    "Mobile non-substitutable": TEAL,
}
VERDICT_ORDER = ["ADMIT", "BAND", "REJECT"]
VERDICT_COLORS = {"ADMIT": TEAL, "BAND": OCHRE, "REJECT": GREY}
POLICY_LABELS = {
    "privileged_reference": "Privileged reference",
    "MRAD_gated": "MRAD (gated)",
    "MRAD_ungated": "MRAD (ungated)",
    "nonmyopic_sequential": "Non-myopic sequential",
    "full_latent_PF": "Full-latent PF",
    "flexible_one_look": "Flexible one-look",
    "myopic_EIG": "Myopic EIG",
    "frozen_fallback": "Frozen fallback",
    "random_acquisition": "Random acquisition",
}
POLICY_COLORS = {
    "privileged_reference": INK,
    "MRAD_gated": TEAL,
    "MRAD_ungated": TEAL_LIGHT,
    "nonmyopic_sequential": OCHRE,
    "full_latent_PF": PURPLE,
    "flexible_one_look": NAVY,
    "myopic_EIG": VERMILION,
    "frozen_fallback": GREY,
    "random_acquisition": PALE_GREY,
}


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 10.0,
            "axes.labelsize": 10.1,
            "axes.titlesize": 10.1,
            "axes.titleweight": "bold",
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.7,
            "axes.linewidth": 0.75,
            "lines.linewidth": 1.35,
            "lines.markersize": 5.2,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def load() -> dict[int, pd.DataFrame]:
    return {i: pd.read_csv(STAT / name) for i, name in FILES.items()}


def panel(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        -0.13,
        1.04,
        letter,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=13.0,
        fontweight="bold",
        color=INK,
    )
    ax.set_title(title, loc="left", pad=7)


def finish(ax: plt.Axes, grid: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.55, alpha=0.75, zorder=0)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, name: str) -> None:
    for directory in dict.fromkeys((FIG, OUT)):
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / name, bbox_inches="tight", pad_inches=0.055)
    plt.close(fig)


def jitter(n: int, width: float = 0.13, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(20260714 + seed + n)
    return rng.uniform(-width, width, n)


def mean_ci(values: pd.Series | np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    m = float(x.mean())
    if len(x) < 2 or np.allclose(x, m):
        return m, m, m
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def bank_policy(policy: pd.DataFrame) -> pd.DataFrame:
    return (
        policy.groupby(
            ["bank_id", "bank_class", "final_verdict", "policy"], as_index=False
        )["identification_rate"]
        .mean()
        .pivot(
            index=["bank_id", "bank_class", "final_verdict"],
            columns="policy",
            values="identification_rate",
        )
        .reset_index()
    )


def certificate_bank(data: dict[int, pd.DataFrame]) -> pd.DataFrame:
    key = ["bank_id", "twin_id", "episode", "time"]
    lam = data[5].groupby(key).lambda_t.first().rename("lambda_t").reset_index()
    z = data[7].merge(lam, on=key, validate="many_to_one")
    z["term"] = z.lambda_t * z.psi_t
    return (
        z.groupby(["bank_id", "episode", "alpha"], as_index=False).term.sum()
        .groupby(["bank_id", "alpha"], as_index=False).term.mean()
        .rename(columns={"term": "I_cert"})
    )


def roc_points(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-score)
    yy = y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    tpr = np.r_[0, tp / max(tp[-1], 1)]
    fpr = np.r_[0, fp / max(fp[-1], 1)]
    ranks = pd.Series(score).rank(method="average").to_numpy()
    n1 = int(y.sum())
    n0 = len(y) - n1
    auc = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return fpr, tpr, auc


def draw_violin_points(
    ax: plt.Axes,
    groups: list[np.ndarray],
    colors: list[str],
    positions: np.ndarray | None = None,
    horizontal: bool = False,
    seed: int = 0,
) -> None:
    if positions is None:
        positions = np.arange(1, len(groups) + 1)
    vp = ax.violinplot(
        groups,
        positions=positions,
        widths=0.74,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        vert=not horizontal,
    )
    for body, color in zip(vp["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.18)
        body.set_linewidth(0.8)
    for i, (pos, vals, color) in enumerate(zip(positions, groups, colors)):
        vals = np.asarray(vals)
        jj = jitter(len(vals), 0.12, seed + i)
        if horizontal:
            ax.scatter(vals, pos + jj, s=18, facecolor=color, edgecolor="white", lw=0.35, alpha=0.82, zorder=3)
            med = float(np.median(vals))
            ax.plot([med, med], [pos - 0.19, pos + 0.19], color=INK, lw=1.5, zorder=4)
        else:
            ax.scatter(pos + jj, vals, s=18, facecolor=color, edgecolor="white", lw=0.35, alpha=0.82, zorder=3)
            med = float(np.median(vals))
            ax.plot([pos - 0.19, pos + 0.19], [med, med], color=INK, lw=1.5, zorder=4)


def figure_1(data: dict[int, pd.DataFrame]) -> None:
    gate = data[2].query("cohort == 'confirmatory'")[
        ["bank_id", "bank_class", "final_verdict"]
    ]
    s = gate.merge(data[13], on="bank_id", validate="one_to_one")
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.2), constrained_layout=True)

    ax = axs[0, 0]
    groups = [
        s.loc[s.bank_class.eq(c), "debiased_cross_fit_I_rec"].to_numpy()
        for c in CLASS_ORDER
    ]
    draw_violin_points(ax, groups, [CLASS_COLORS[c] for c in CLASS_ORDER], seed=10)
    ax.set_yscale("log")
    ax.set_ylim(3e-4, 1.7)
    ax.set_xticks(range(1, 5), [CLASS_SHORT[c] for c in CLASS_ORDER])
    ax.set_ylabel(r"Cross-fit $I_{\mathrm{rec}}$")
    panel(ax, "a", "Recoverable innovation by bank class")
    finish(ax, "y")

    ax = axs[0, 1]
    for c in CLASS_ORDER:
        z = s[s.bank_class.eq(c)]
        ax.scatter(
            z.debiased_cross_fit_I_rec,
            z.held_out_R_L_minus_R_A,
            s=28,
            c=CLASS_COLORS[c],
            edgecolor="white",
            lw=0.4,
            alpha=0.84,
            label=CLASS_SHORT[c].replace("\n", " "),
        )
    lo, hi = 4e-4, 1.5
    ax.plot([lo, hi], [lo, hi], color=INK, lw=0.9, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Direct cross-fit $I_{\mathrm{rec}}$")
    ax.set_ylabel(r"Held-out $\mathcal{R}_L-\mathcal{R}_A$")
    ax.legend(frameon=False, ncol=2, loc="upper left", handletextpad=0.4, columnspacing=0.9)
    panel(ax, "b", "Projection identity holds bank by bank")
    finish(ax, "both")

    proj = data[5].merge(
        gate[["bank_id", "bank_class"]], on="bank_id", validate="many_to_one"
    )

    # An overlaid immobile trajectory is scientifically correct but visually
    # uninformative because a_L and a_A are expected to coincide.  Panel c
    # instead exposes their absolute separation using every recorded row.  The
    # lines join the three observed decision times; no smoothing is performed.
    ax = axs[1, 0]
    proj["projection_separation"] = (proj.a_A - proj.a_L).abs()
    marker_map = {"Immobile": "o", "Mobile non-substitutable": "s"}
    for c in ["Immobile", "Mobile non-substitutable"]:
        q = (
            proj.loc[proj.bank_class.eq(c)]
            .groupby("time").projection_separation
            .agg(
                median="median",
                q1=lambda x: x.quantile(0.25),
                q3=lambda x: x.quantile(0.75),
            )
            .reset_index()
        )
        ax.errorbar(
            q.time,
            q["median"],
            yerr=[q["median"] - q.q1, q.q3 - q["median"]],
            color=CLASS_COLORS[c],
            marker=marker_map[c],
            mfc="white" if c == "Immobile" else CLASS_COLORS[c],
            mec=CLASS_COLORS[c],
            mew=1.1,
            capsize=3,
            lw=1.35,
            label=CLASS_SHORT[c].replace("\n", " "),
        )
    ax.set_yscale("log")
    ax.set_xticks(sorted(proj.time.unique()))
    ax.set_xlabel("Decision time")
    ax.set_ylabel(r"Median $|a_t^A-a_t^L|$ [IQR]")
    ax.legend(frameon=False, loc="center right", handletextpad=0.5)
    panel(ax, "c", "Adaptive--one-look separation")
    finish(ax, "both")

    # Keep one raw, unsmoothed history-informative trajectory as a transparent
    # example of what generates the aggregate separation in panel c.
    ax = axs[1, 1]
    c = "Mobile non-substitutable"
    z = s[s.bank_class.eq(c)].copy()
    med = z.debiased_cross_fit_I_rec.median()
    bank = z.iloc[(z.debiased_cross_fit_I_rec - med).abs().argmin()].bank_id
    tr = data[5].query(
        "bank_id == @bank and episode == 1 and coordinate == 'c1' and fit_rep == 1"
    ).sort_values("time")
    ax.plot(tr.time, tr.r_t, color=INK, marker="o", label=r"True ridge $r_t$")
    ax.plot(tr.time, tr.a_L, color=NAVY, marker="s", label=r"One-look $a_t^L$")
    ax.plot(tr.time, tr.a_A, color=TEAL, marker="^", label=r"Adaptive $a_t^A$")
    ax.set_xticks(sorted(tr.time.unique()))
    ax.set_xlabel("Decision time")
    ax.set_ylabel("Ridge coordinate c1")
    ax.text(0.02, 0.04, bank, transform=ax.transAxes, color=MUTED, fontsize=8.2)
    ax.legend(frameon=False, loc="upper left", handletextpad=0.5)
    panel(ax, "d", "History-informative trajectory")
    finish(ax, "y")
    save(fig, "fig1.pdf")


def figure_2(data: dict[int, pd.DataFrame]) -> None:
    cb = certificate_bank(data)
    c14 = data[14].sort_values("alpha")
    gate = data[2].query("cohort == 'confirmatory'")[
        ["bank_id", "bank_class", "final_verdict"]
    ]
    s = gate.merge(data[13], on="bank_id", validate="one_to_one")
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.0), constrained_layout=True)

    ax = axs[0, 0]
    rows = []
    for alpha, g in cb.groupby("alpha"):
        rows.append((alpha, *mean_ci(g.I_cert)))
    q = pd.DataFrame(rows, columns=["alpha", "mean", "low", "high"]).sort_values("alpha")
    ax.errorbar(
        q.alpha,
        q["mean"],
        yerr=[q["mean"] - q.low, q.high - q["mean"]],
        color=TEAL,
        marker="o",
        capsize=3,
        lw=1.5,
    )
    ax.axhline(0, color=INK, lw=0.75)
    ax.set_xscale("log")
    ax.set_xticks(q.alpha, [f"{x:g}" for x in q.alpha])
    ax.set_xlabel(r"Miscoverage level $\alpha$")
    ax.set_ylabel(r"Mean $I_{\mathrm{cert}}(\alpha)$ [95% CI]")
    panel(ax, "a", "Certificates remain non-empty")
    finish(ax, "y")

    ax = axs[0, 1]
    ax.plot(c14.mean_w, c14.non_empty_fraction, color=OCHRE, marker="o")
    for row in c14.itertuples():
        ax.annotate(
            rf"$\alpha$={row.alpha:g}",
            (row.mean_w, row.non_empty_fraction),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.7,
            color=MUTED,
        )
    ax.set_xlabel(r"Mean confidence radius $w_t(\alpha)$")
    ax.set_ylabel("Non-empty certificate fraction")
    ax.set_ylim(0, 0.68)
    panel(ax, "b", "Wider confidence sets reduce certified margin")
    finish(ax, "both")

    ax = axs[1, 0]
    y = s.final_verdict.eq("ADMIT").astype(int).to_numpy()
    fpr, tpr, auc = roc_points(y, s.debiased_cross_fit_I_rec.to_numpy())
    ax.step(fpr, tpr, where="post", color=TEAL, lw=1.8)
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.text(0.96, 0.08, f"AUC = {auc:.3f}", ha="right", color=INK, fontsize=9.0)
    panel(ax, "c", "Recoverability partly predicts admission")
    finish(ax, "both")

    ax = axs[1, 1]
    groups = [
        s.loc[s.final_verdict.eq(v), "debiased_cross_fit_I_rec"].to_numpy()
        for v in VERDICT_ORDER
    ]
    draw_violin_points(
        ax,
        groups,
        [VERDICT_COLORS[v] for v in VERDICT_ORDER],
        positions=np.arange(1, 4),
        horizontal=True,
        seed=20,
    )
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 1.7)
    ax.set_yticks(range(1, 4), VERDICT_ORDER)
    ax.set_xlabel(r"Cross-fit $I_{\mathrm{rec}}$")
    panel(ax, "d", "BAND banks are recoverable but not qualified")
    finish(ax, "x")
    save(fig, "fig2.pdf")


def _forest(
    ax: plt.Axes,
    labels: list[str],
    entries: list[tuple[float, float, float, str, str]],
    xlabel: str,
) -> None:
    y = np.arange(len(labels))[::-1]
    for yy, (m, lo, hi, color, marker) in zip(y, entries):
        ax.plot([lo, hi], [yy, yy], color=color, lw=1.5, zorder=2)
        ax.scatter(m, yy, c=color, marker=marker, s=34, edgecolor="white", lw=0.45, zorder=3)
    ax.set_yticks(y, labels)
    ax.set_xlabel(xlabel)
    finish(ax, "x")


def figure_3(data: dict[int, pd.DataFrame]) -> None:
    b = bank_policy(data[3])
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.2), constrained_layout=True)

    key_pols = [
        "privileged_reference",
        "MRAD_gated",
        "nonmyopic_sequential",
        "full_latent_PF",
        "flexible_one_look",
        "frozen_fallback",
    ]
    ax = axs[0, 0]
    labels, entries = [], []
    for p in key_pols:
        labels.append(POLICY_LABELS[p])
        entries.append((*mean_ci(b[p]), POLICY_COLORS[p], "o"))
    _forest(ax, labels, entries, "Identification rate [95% CI]")
    ax.set_xlim(0.64, 0.87)
    panel(ax, "a", "Confirmatory comparator performance")

    ax = axs[0, 1]
    labels, entries = [], []
    for scope, mask, marker in [
        ("ADMIT", b.final_verdict.eq("ADMIT"), "o"),
        ("All banks", np.ones(len(b), dtype=bool), "s"),
    ]:
        for comp in ["flexible_one_look", "nonmyopic_sequential", "full_latent_PF"]:
            d = b.loc[mask, "MRAD_gated"] - b.loc[mask, comp]
            labels.append(f"{scope}: {POLICY_LABELS[comp]}")
            color = TEAL if scope == "ADMIT" else NAVY
            entries.append((*mean_ci(d), color, marker))
    _forest(ax, labels, entries, "MRAD minus comparator [95% CI]")
    ax.axvline(0, color=INK, lw=0.8)
    panel(ax, "b", "Adaptive value depends on qualification")

    ax = axs[1, 0]
    s16 = data[16].iloc[0]
    contributions = [
        (r"$+\rho_+$", s16.rho_plus_clock, TEAL),
        (r"$-\rho_-$", -s16.rho_minus_clock, VERMILION),
        (r"$-\epsilon_{nr}^{M}$", -s16.eps_nr_M, OCHRE),
        (r"$-\epsilon_{nr}^{C}$", -s16.eps_nr_C, OCHRE),
        (r"$-\epsilon_{clock}^{M}$", -s16.eps_clock_M, PURPLE),
        (r"$-\epsilon_{clock}^{C}$", -s16.eps_clock_C, PURPLE),
    ]
    start = 0.0
    for i, (lab, val, color) in enumerate(contributions):
        end = start + val
        ax.plot([start, end], [i, i], color=color, lw=6.0, solid_capstyle="butt")
        ax.scatter([start, end], [i, i], c=[INK, color], s=[12, 23], zorder=3)
        start = end
    ax.axvline(s16.LB, color=TEAL, lw=1.2, ls="--")
    ax.axvline(
        s16.Delta_V_empirical_full_mode,
        color=INK,
        lw=1.2,
    )
    ax.set_yticks(range(len(contributions)), [x[0] for x in contributions])
    ax.invert_yaxis()
    ax.set_xlabel("Cumulative value contribution")
    ax.text(
        0.03,
        0.04,
        f"Bound {s16.LB:.3f}\nObserved {s16.Delta_V_empirical_full_mode:.3f}",
        transform=ax.transAxes,
        va="bottom",
        fontsize=8.7,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
    )
    panel(ax, "c", "The transport audit is non-vacuous")
    finish(ax, "x")

    ax = axs[1, 1]
    outcome = data[10].pivot(
        index=["bank_id", "episode", "common_seed"],
        columns=["policy", "mode"],
        values="V",
    )
    improvement = (
        outcome[("MRAD", "full")] - outcome[("flexible_one_look", "full")]
    ).groupby("bank_id").mean()
    margin = data[9].groupby("bank_id").raw_G_t.mean()
    verdict = data[2].query("cohort == 'confirmatory'").set_index("bank_id").final_verdict
    for v in VERDICT_ORDER:
        ids = improvement.index[verdict.loc[improvement.index].eq(v)]
        ax.scatter(
            margin.loc[ids],
            improvement.loc[ids],
            c=VERDICT_COLORS[v],
            s=27,
            edgecolor="white",
            lw=0.4,
            alpha=0.82,
            label=v,
        )
    rho, p = stats.spearmanr(margin.loc[improvement.index], improvement)
    ax.axhline(0, color=INK, lw=0.75)
    ax.set_xlabel(r"Mean shadow margin $\mathfrak{G}$")
    ax.set_ylabel("Observed improvement")
    ax.text(0.97, 0.95, rf"Spearman $\rho={rho:.2f}$, $P={p:.2f}$", transform=ax.transAxes, ha="right", va="top")
    ax.legend(frameon=False, ncol=3, loc="lower center")
    panel(ax, "d", "Shadow margin is weakly predictive")
    finish(ax, "both")
    save(fig, "fig3.pdf")


def figure_4(data: dict[int, pd.DataFrame]) -> None:
    b = bank_policy(data[3])
    d = b.MRAD_gated - b.flexible_one_look
    admit = b.final_verdict.eq("ADMIT")
    c = float(admit.mean())
    dc = float(d[admit].mean())
    dr = float(d[~admit].mean())
    cond_contrib = c * dc
    route_contrib = (1 - c) * dr
    total = float(d.mean())
    s18 = data[18].iloc[0]
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.0), constrained_layout=True)

    ax = axs[0, 0]
    vals = [cond_contrib, route_contrib, total]
    labs = [r"$cD_{cond}$", r"$(1-c)D_{route}$", r"$G_{policy}$"]
    cols = [TEAL, OCHRE, INK]
    y = np.arange(3)[::-1]
    for yy, val, col in zip(y, vals, cols):
        ax.plot([0, val], [yy, yy], color=col, lw=2.2)
        ax.scatter(val, yy, c=col, s=48, edgecolor="white", lw=0.5, zorder=3)
        label_x = val - 0.0007 if val >= 0 else val + 0.0005
        label_ha = "right" if val >= 0 else "left"
        ax.text(label_x, yy, f"{val:+.4f}", ha=label_ha, va="center", color=col, fontsize=8.7)
    ax.axvline(0, color=INK, lw=0.75)
    ax.set_yticks(y, labs)
    ax.set_xlabel("Contribution to all-bank value")
    panel(ax, "a", "Coverage-weighted population value")
    finish(ax, "x")

    ax = axs[0, 1]
    yy = [1, 0]
    ax.scatter(s18.derived_prediction, yy[0], c=NAVY, marker="D", s=48, zorder=3)
    ax.errorbar(
        s18.actual_future_delta_V,
        yy[1],
        xerr=[[s18.actual_future_delta_V - s18.actual_future_delta_V_95_CI_lower], [s18.actual_future_delta_V_95_CI_upper - s18.actual_future_delta_V]],
        fmt="o",
        color=TEAL,
        capsize=4,
        ms=6,
    )
    ax.plot(
        [s18.actual_future_delta_V, s18.derived_prediction],
        [0, 1],
        color=MUTED,
        lw=0.9,
        ls=":",
    )
    ax.axvline(0, color=INK, lw=0.75)
    ax.set_yticks(yy, ["Frozen calibration\nprediction", "Future cohort\nobserved"])
    ax.set_xlabel("MRAD minus flexible one-look")
    panel(ax, "b", "Drift attenuates calibration value")
    finish(ax, "x")

    ax = axs[1, 0]
    drift = data[11].copy()
    drift["rate"] = drift.success_count / drift.evaluation_episodes
    wide = drift.pivot(index="bank_id", columns="policy", values="rate")
    dd = (wide.MRAD_gated - wide.flexible_one_look).sort_values().to_numpy()
    ecdf = np.arange(1, len(dd) + 1) / len(dd)
    ax.step(dd, ecdf, where="post", color=TEAL, lw=1.8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Future-cohort bank difference")
    ax.set_ylabel("Empirical cumulative fraction")
    ax.text(0.97, 0.08, f"Positive banks: {(dd > 0).sum()}/{len(dd)}", transform=ax.transAxes, ha="right")
    panel(ax, "c", "Future benefit distribution")
    finish(ax, "both")

    ax = axs[1, 1]
    labels, entries = [], []
    for cls in CLASS_ORDER:
        z = b[b.bank_class.eq(cls)]
        labels.append(CLASS_SHORT[cls].replace("\n", " "))
        entries.append((*mean_ci(z.MRAD_gated - z.flexible_one_look), CLASS_COLORS[cls], "o"))
    _forest(ax, labels, entries, "MRAD minus flexible one-look [95% CI]")
    ax.axvline(0, color=INK, lw=0.8)
    panel(ax, "d", "Value localizes by bank class")
    save(fig, "fig4.pdf")


def extended_1(data: dict[int, pd.DataFrame]) -> None:
    d = data[1].copy().sort_values("stage_a_metric")
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.2), constrained_layout=True)

    ax = axs[0, 0]
    for verdict in ["BAND", "ADMIT"]:
        z = d[d.final_verdict.eq(verdict)]
        ax.scatter(
            np.arange(len(z)) + (0 if verdict == "BAND" else len(d[d.final_verdict.eq("BAND")])),
            z.stage_a_metric,
            c=VERDICT_COLORS[verdict],
            s=30,
            edgecolor="white",
            lw=0.4,
            label=verdict,
        )
    ax.axhline(d.stage_a_threshold.iloc[0], color=INK, ls="--", lw=0.9)
    ax.set_xlabel("Development bank (ordered)")
    ax.set_ylabel("Stage-A metric")
    ax.legend(frameon=False)
    panel(ax, "a", "Development banks clear the structural screen")
    finish(ax, "y")

    for ax, stem, letter, title in [
        (axs[0, 1], "stage_b", "b", "Opportunity intervals determine the development split"),
        (axs[1, 0], "stage_c", "c", "Capture intervals support deployment"),
    ]:
        z = d.sort_values(f"{stem}_estimate").reset_index(drop=True)
        y = np.arange(len(z))
        colors = [VERDICT_COLORS[v] for v in z.final_verdict]
        for i, row in z.iterrows():
            ax.plot([row[f"{stem}_ci_low"], row[f"{stem}_ci_high"]], [i, i], color=colors[i], lw=1.1)
        ax.scatter(z[f"{stem}_estimate"], y, c=colors, s=18, edgecolor="white", lw=0.35)
        ax.axvline(0, color=INK, lw=0.75)
        ax.set_xlabel("Recorded contrast [interval]")
        ax.set_ylabel("Development bank (ordered)")
        ax.set_yticks([])
        panel(ax, letter, title)
        finish(ax, "x")

    ax = axs[1, 1]
    expected = ["ADMIT", "BAND"]
    observed = ["ADMIT", "BAND"]
    mat = pd.crosstab(d.expected_verdict, d.final_verdict).reindex(index=expected, columns=observed, fill_value=0)
    ax.imshow(mat.to_numpy(), cmap=mpl.colors.LinearSegmentedColormap.from_list("beige_teal", ["#F3F0E8", TEAL]), aspect="auto")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(mat.iloc[i, j]), ha="center", va="center", color=INK, fontweight="bold")
    ax.set_xticks(range(2), observed)
    ax.set_yticks(range(2), expected)
    ax.set_xlabel("Recorded verdict")
    ax.set_ylabel("Frozen expected verdict")
    panel(ax, "d", "Expected and recorded verdicts agree")
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, "ed_fig1.pdf")


def extended_2(data: dict[int, pd.DataFrame]) -> None:
    g = data[2].copy()
    c = g.query("cohort == 'confirmatory'")
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.1), constrained_layout=True)

    ax = axs[0, 0]
    markers = {"Immobile": "o", "Mobile substitutable": "s", "Boundary": "D", "Mobile non-substitutable": "^"}
    for verdict in VERDICT_ORDER:
        for cls in CLASS_ORDER:
            z = c[c.final_verdict.eq(verdict) & c.bank_class.eq(cls)]
            if len(z):
                ax.scatter(
                    z["opportunity_lcb_0.975"],
                    z["capture_lcb_0.975"],
                    c=VERDICT_COLORS[verdict],
                    marker=markers[cls],
                    s=32,
                    edgecolor="white",
                    lw=0.4,
                    alpha=0.82,
                )
    ax.axvline(0.12, color=INK, ls="--", lw=0.85)
    ax.axhline(0, color=INK, ls="--", lw=0.85)
    ax.set_xlabel("Opportunity lower bound")
    ax.set_ylabel("Capture lower bound")
    legend = [Line2D([0], [0], marker="o", color="none", markerfacecolor=VERDICT_COLORS[v], markeredgecolor="white", label=v, markersize=6) for v in VERDICT_ORDER]
    ax.legend(handles=legend, frameon=False, ncol=3, loc="upper left")
    panel(ax, "a", "Dual gates separate opportunity from capture")
    finish(ax, "both")

    for ax, stem, letter, title in [
        (axs[0, 1], "opportunity", "b", "Opportunity probes track high-budget references"),
        (axs[1, 0], "capture", "c", "Capture probes track high-budget references"),
    ]:
        for verdict in VERDICT_ORDER:
            z = c[c.final_verdict.eq(verdict)]
            ax.scatter(z[f"{stem}_reference"], z[f"{stem}_hat"], c=VERDICT_COLORS[verdict], s=26, edgecolor="white", lw=0.35, alpha=0.82, label=verdict)
        lo = min(c[f"{stem}_reference"].min(), c[f"{stem}_hat"].min())
        hi = max(c[f"{stem}_reference"].max(), c[f"{stem}_hat"].max())
        ax.plot([lo, hi], [lo, hi], color=INK, ls="--", lw=0.85)
        r = stats.pearsonr(c[f"{stem}_reference"], c[f"{stem}_hat"]).statistic
        ax.text(0.96, 0.08, rf"$r={r:.2f}$", transform=ax.transAxes, ha="right")
        ax.set_xlabel("High-budget reference")
        ax.set_ylabel("Probe estimate")
        panel(ax, letter, title)
        finish(ax, "both")

    ax = axs[1, 1]
    rows = []
    for cohort, z in g.groupby("cohort", sort=False):
        k = int(z.false_admission_conservative.sum())
        n = len(z)
        rate = k / n
        upper = 1.0 if k == n else float(stats.beta.ppf(0.95, k + 1, n - k))
        rows.append((cohort.replace("_", " "), rate, upper, n))
    y = np.arange(len(rows))[::-1]
    for yy, (lab, rate, upper, n) in zip(y, rows):
        ax.plot([rate, upper], [yy, yy], color=NAVY, lw=1.5)
        ax.scatter(rate, yy, c=TEAL, s=36, zorder=3)
        ax.text(upper + 0.004, yy, f"n={n}", va="center", fontsize=8.0, color=MUTED)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(-0.005, max(r[2] for r in rows) + 0.045)
    ax.set_xlabel("Within-generator disagreement fraction and one-sided 95% upper bound")
    panel(ax, "d", "Designed-cohort disagreement bound")
    finish(ax, "x")
    save(fig, "ed_fig2.pdf")


def _q_eigenvalues(q: pd.DataFrame) -> pd.DataFrame:
    key = ["bank_id", "twin_id", "episode", "time"]
    rows = []
    for k, g in q.groupby(key, sort=False):
        mat = np.zeros((3, 3))
        for row in g.itertuples():
            mat[int(row.i), int(row.j)] = row.Q_ij
        ev = np.linalg.eigvalsh(mat)
        rows.append((*k, *ev))
    return pd.DataFrame(rows, columns=key + ["eig1", "eig2", "eig3"])


def extended_3(data: dict[int, pd.DataFrame]) -> None:
    gate = data[2].query("cohort == 'confirmatory'")[["bank_id", "bank_class"]]
    s = gate.merge(data[13], on="bank_id")
    cb = certificate_bank(data)
    eig = _q_eigenvalues(data[6])
    can = data[8]
    delta = can.J_refined - can.J_base
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.2), constrained_layout=True)

    ax = axs[0, 0]
    for cls in CLASS_ORDER:
        z = s[s.bank_class.eq(cls)]
        ax.scatter(z.naive_plug_in_I_rec, z.debiased_cross_fit_I_rec, c=CLASS_COLORS[cls], s=26, edgecolor="white", lw=0.35, alpha=0.8)
    lo, hi = 3e-4, 1.4
    ax.plot([lo, hi], [lo, hi], color=INK, ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Naive plug-in $I_{\mathrm{rec}}$")
    ax.set_ylabel(r"Cross-fit $I_{\mathrm{rec}}$")
    panel(ax, "a", "Cross-fitting removes plug-in variance")
    finish(ax, "both")

    ax = axs[0, 1]
    ax.hist(eig.eig1, bins=32, color=NAVY, alpha=0.74, edgecolor="white", lw=0.35)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Smallest eigenvalue of $Q_t$")
    ax.set_ylabel("Trajectory-time blocks")
    panel(ax, "b", "Recorded curvatures are positive semidefinite")
    finish(ax, "y")

    ax = axs[1, 0]
    alphas = sorted(cb.alpha.unique())
    groups = [cb.loc[cb.alpha.eq(a), "I_cert"].to_numpy() for a in alphas]
    draw_violin_points(ax, groups, [TEAL] * len(groups), positions=np.arange(1, len(groups) + 1), seed=45)
    ax.set_xticks(range(1, len(alphas) + 1), [f"{a:g}" for a in alphas])
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"Bank-level $I_{\mathrm{cert}}(\alpha)$")
    panel(ax, "c", "Certificate gains vary across banks")
    finish(ax, "y")

    ax = axs[1, 1]
    z = can.replacement_flag.eq(1)
    take = np.linspace(0, z.sum() - 1, min(1800, z.sum()), dtype=int)
    xs = can.loc[z, "S_margin"].to_numpy()[take]
    ys = delta[z].to_numpy()[take]
    ax.scatter(xs, ys, c=TEAL, s=9, alpha=0.28, edgecolor="none")
    mx = max(xs.max(), ys.max())
    ax.plot([0, mx], [0, mx], color=INK, ls="--", lw=0.9)
    ax.set_xlabel("Certified margin $S$")
    ax.set_ylabel(r"Observed $J_{refined}-J_{base}$")
    panel(ax, "d", "Refinement respects the pathwise bound")
    finish(ax, "both")
    save(fig, "ed_fig3.pdf")


def extended_4(data: dict[int, pd.DataFrame]) -> None:
    b = bank_policy(data[3])
    policy = data[3]
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.4), constrained_layout=True)

    ax = axs[0, 0]
    policies = list(POLICY_LABELS)
    labels, entries = [], []
    for p in policies:
        labels.append(POLICY_LABELS[p])
        entries.append((*mean_ci(b[p]), POLICY_COLORS[p], "o"))
    _forest(ax, labels, entries, "All-bank identification rate [95% CI]")
    ax.set_xlim(0.24, 0.88)
    panel(ax, "a", "Full-ledger ordering")

    ax = axs[0, 1]
    seed = policy.groupby(["evaluation_seed", "policy"], as_index=False).identification_rate.mean()
    for p in ["MRAD_gated", "flexible_one_look", "nonmyopic_sequential", "full_latent_PF"]:
        z = seed[seed.policy.eq(p)]
        ax.plot(z.evaluation_seed, z.identification_rate, marker="o", color=POLICY_COLORS[p], label=POLICY_LABELS[p])
    ax.set_xticks(sorted(seed.evaluation_seed.unique()))
    ax.set_xlabel("Evaluation seed")
    ax.set_ylabel("All-bank identification rate")
    ax.legend(frameon=False, ncol=2, loc="best")
    panel(ax, "b", "Seed-level means")
    finish(ax, "y")

    ax = axs[1, 0]
    for p in ["flexible_one_look", "nonmyopic_sequential", "full_latent_PF"]:
        x = np.sort((b.MRAD_gated - b[p]).to_numpy())
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", color=POLICY_COLORS[p], label=POLICY_LABELS[p])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Bank-level MRAD difference")
    ax.set_ylabel("Empirical cumulative fraction")
    ax.legend(frameon=False, loc="lower right")
    panel(ax, "c", "Contrast distributions")
    finish(ax, "both")

    ax = axs[1, 1]
    groups = []
    for verdict in VERDICT_ORDER:
        z = b[b.final_verdict.eq(verdict)]
        groups.append((z.MRAD_gated - z.MRAD_ungated).to_numpy())
    draw_violin_points(ax, groups, [VERDICT_COLORS[v] for v in VERDICT_ORDER], seed=70)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(1, 4), VERDICT_ORDER)
    ax.set_ylabel("Gated minus ungated MRAD")
    panel(ax, "d", "Routing effect by verdict")
    finish(ax, "y")
    save(fig, "ed_fig4.pdf")


def extended_5(data: dict[int, pd.DataFrame]) -> None:
    gate = data[2].query("cohort == 'confirmatory'")
    s = gate.merge(data[13], on="bank_id")
    outcome = data[10]
    drift = data[11].copy(); drift["rate"] = drift.success_count / drift.evaluation_episodes
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.2), constrained_layout=True)

    ax = axs[0, 0]
    for v in VERDICT_ORDER:
        z = s[s.final_verdict.eq(v)]
        ax.scatter(z.debiased_cross_fit_I_rec, z["opportunity_lcb_0.975"], c=VERDICT_COLORS[v], s=28, edgecolor="white", lw=0.35, alpha=0.8, label=v)
    ax.axhline(0.12, color=INK, ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"Cross-fit $I_{\mathrm{rec}}$")
    ax.set_ylabel("Opportunity lower bound")
    ax.legend(frameon=False, ncol=3)
    panel(ax, "a", "Opportunity vs recoverability")
    finish(ax, "both")

    ax = axs[0, 1]
    for v in VERDICT_ORDER:
        z = s[s.final_verdict.eq(v)]
        ax.scatter(z.debiased_cross_fit_I_rec, z["capture_lcb_0.975"], c=VERDICT_COLORS[v], s=28, edgecolor="white", lw=0.35, alpha=0.8)
    ax.axhline(0, color=INK, ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"Cross-fit $I_{\mathrm{rec}}$")
    ax.set_ylabel("Capture lower bound")
    panel(ax, "b", "Capture vs recoverability")
    finish(ax, "both")

    ax = axs[1, 0]
    wide = drift.pivot(index="bank_id", columns="policy", values="rate")
    ids = wide.index[:24]
    for i, bank in enumerate(ids):
        ax.plot([0, 1], [wide.loc[bank, "flexible_one_look"], wide.loc[bank, "MRAD_gated"]], color=PALE_GREY, lw=0.7)
        ax.scatter([0, 1], [wide.loc[bank, "flexible_one_look"], wide.loc[bank, "MRAD_gated"]], c=[NAVY, TEAL], s=13, edgecolor="white", lw=0.25)
    ax.set_xticks([0, 1], ["Flexible\none-look", "MRAD"])
    ax.set_ylabel("Future-cohort identification rate")
    panel(ax, "c", "Paired drift outcomes")
    finish(ax, "y")

    ax = axs[1, 1]
    z = outcome.groupby(["policy", "mode"]).V.mean().unstack("mode")
    modes = ["clock_only", "ridge_frozen", "full"]
    x = np.arange(3)
    for policy_name, color, marker in [("MRAD", TEAL, "o"), ("flexible_one_look", NAVY, "s")]:
        ax.plot(x, [z.loc[policy_name, m] for m in modes], color=color, marker=marker, label=policy_name.replace("_", " "))
    ax.set_xticks(x, ["Clock", "Ridge-complete", "Full"])
    ax.set_ylabel("Mean calibrated value")
    ax.legend(frameon=False)
    panel(ax, "d", "Transport residuals")
    finish(ax, "y")
    save(fig, "ed_fig5.pdf")


def supplementary_1(data: dict[int, pd.DataFrame]) -> None:
    reg = data[4]
    numbered = [(i, FILES[i], len(data[i])) for i in range(1, 20)]
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.0), constrained_layout=True)
    panels = [
        (axs[0, 0], reg.split_role.value_counts(), "a", "Twin registry by frozen split role", TEAL),
        (axs[0, 1], reg.instrument_id.value_counts(), "b", "Twin registry by instrument", NAVY),
        (axs[1, 0], reg.bank_class_frozen.value_counts(), "c", "Twin registry by frozen class", OCHRE),
    ]
    for ax, counts, letter, title, color in panels:
        counts = counts.sort_values()
        y = np.arange(len(counts))
        ax.hlines(y, 0, counts.to_numpy(), color=color, lw=1.8)
        ax.scatter(counts.to_numpy(), y, c=color, s=38)
        ax.set_yticks(y, [str(x).replace("-", "-") for x in counts.index])
        ax.set_xlabel("Twins")
        for yy, value in zip(y, counts):
            ax.text(value + max(counts) * 0.025, yy, str(value), va="center", fontsize=8)
        panel(ax, letter, title); finish(ax, "x")
    ax = axs[1, 1]
    y = np.arange(19)
    rows = [r[2] for r in numbered]
    ax.scatter(rows, y, c=[TEAL if i <= 12 else NAVY for i in range(1, 20)], s=25)
    ax.set_xscale("log")
    ax.set_yticks(y, [str(i) for i in range(1, 20)])
    ax.set_xlabel("Rows (log scale)")
    ax.set_ylabel("Numbered CSV")
    panel(ax, "d", "CSV files preserve observation granularity")
    finish(ax, "x")
    save(fig, "si_fig_s1.pdf")


def supplementary_2(data: dict[int, pd.DataFrame]) -> None:
    gate = data[2].query("cohort == 'confirmatory'")[["bank_id", "bank_class"]]
    s = gate.merge(data[13], on="bank_id")
    proj = data[5]
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.0), constrained_layout=True)
    for ax, cls, letter in zip(axs.flat, CLASS_ORDER, ["a", "b", "c", "d"]):
        z = s[s.bank_class.eq(cls)]
        med = z.debiased_cross_fit_I_rec.median()
        bank = z.iloc[(z.debiased_cross_fit_I_rec - med).abs().argmin()].bank_id
        tr = proj.query("bank_id == @bank and episode == 1 and coordinate == 'c1' and fit_rep == 1").sort_values("time")
        ax.plot(tr.time, tr.r_t, color=INK, marker="o", label="True ridge")
        ax.plot(tr.time, tr.a_L, color=NAVY, marker="s", label="One-look")
        ax.plot(tr.time, tr.a_A, color=TEAL, marker="^", label="Adaptive")
        ax.set_xticks(sorted(tr.time.unique()))
        ax.set_xlabel("Decision time")
        ax.set_ylabel("Coordinate c1")
        ax.text(0.02, 0.04, bank, transform=ax.transAxes, fontsize=8, color=MUTED)
        panel(ax, letter, CLASS_SHORT[cls].replace("\n", " "))
        finish(ax, "y")
    axs[0, 0].legend(frameon=False, ncol=3, loc="best")
    save(fig, "si_fig_s2.pdf")


def supplementary_3(data: dict[int, pd.DataFrame]) -> None:
    cb = certificate_bank(data)
    gate = data[2].query("cohort == 'confirmatory'")[["bank_id", "bank_class"]]
    cb = cb.merge(gate, on="bank_id")
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.2), constrained_layout=True)
    ax = axs[0, 0]
    for cls in CLASS_ORDER:
        rows = []
        for alpha, z in cb[cb.bank_class.eq(cls)].groupby("alpha"):
            rows.append((alpha, *mean_ci(z.I_cert)))
        q = pd.DataFrame(rows, columns=["alpha", "m", "lo", "hi"]).sort_values("alpha")
        ax.plot(q.alpha, q.m, marker="o", color=CLASS_COLORS[cls], label=CLASS_SHORT[cls].replace("\n", " "))
    ax.set_xscale("log"); ax.set_xticks(sorted(cb.alpha.unique()), [f"{x:g}" for x in sorted(cb.alpha.unique())])
    ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"Mean $I_{cert}$")
    ax.legend(frameon=False, ncol=1, loc="lower right")
    panel(ax, "a", "Recoverable classes carry certificate mass"); finish(ax, "y")

    ax = axs[0, 1]
    summary = data[14].sort_values("alpha")
    ax.plot(summary.alpha, summary.non_empty_fraction, marker="o", color=OCHRE)
    ax.set_xscale("log"); ax.set_xticks(summary.alpha, [f"{x:g}" for x in summary.alpha])
    ax.set_xlabel(r"$\alpha$"); ax.set_ylabel("Non-empty fraction")
    panel(ax, "b", "Narrower sets certify more paths"); finish(ax, "both")

    ax = axs[1, 0]
    z = data[7]
    for alpha in sorted(z.alpha.unique()):
        vals = z.loc[z.alpha.eq(alpha), "psi_t"]
        ax.plot(np.sort(vals), np.arange(1, len(vals) + 1) / len(vals), label=f"{alpha:g}")
    ax.set_xlabel(r"Local certificate $\psi_t$")
    ax.set_ylabel("Empirical cumulative fraction")
    ax.legend(title=r"$\alpha$", frameon=False, ncol=2)
    panel(ax, "c", "Local margins include a point mass at zero"); finish(ax, "both")

    ax = axs[1, 1]
    counts = data[7].groupby("alpha").covered.agg(["sum", "count"]).sort_index()
    ax.scatter(counts.index, counts["sum"] / counts["count"], c=TEAL, s=38)
    ax.plot(counts.index, 1 - counts.index, color=NAVY, marker="s", label="Nominal")
    ax.set_xscale("log"); ax.set_xticks(counts.index, [f"{x:g}" for x in counts.index])
    ax.set_ylim(0.75, 1.01); ax.set_xlabel(r"$\alpha$"); ax.set_ylabel("Coverage fraction")
    ax.legend(frameon=False)
    panel(ax, "d", "Stored coverage is constructed"); finish(ax, "y")
    save(fig, "si_fig_s3.pdf")


def supplementary_4(data: dict[int, pd.DataFrame]) -> None:
    c = data[8]; delta = c.J_refined - c.J_base; z = c.replacement_flag.eq(1); slack = delta[z] - c.loc[z, "S_margin"]
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 5.8), constrained_layout=True)
    panels = [
        (axs[0, 0], c.S_margin, TEAL, "a", "Recorded robust margins"),
        (axs[0, 1], delta, NAVY, "b", "Observed canonical improvements"),
        (axs[1, 0], slack, OCHRE, "c", "Slack above the certified bound"),
    ]
    for ax, vals, color, letter, title in panels:
        ax.hist(vals, bins=38, color=color, alpha=0.76, edgecolor="white", lw=0.35)
        ax.set_xlabel(title); ax.set_ylabel("Paths")
        panel(ax, letter, title); finish(ax, "y")
    ax = axs[1, 1]
    repl = c.groupby("path_id").replacement_flag.mean()
    ax.plot(repl.index, repl.to_numpy(), marker="o", color=PURPLE)
    ax.set_xlabel("Alpha-path index (wide to narrow sets)")
    ax.set_ylabel("Replacement fraction")
    panel(ax, "d", "Refinement follows the certificate trade-off"); finish(ax, "both")
    save(fig, "si_fig_s4.pdf")


def supplementary_5(data: dict[int, pd.DataFrame]) -> None:
    o = data[10]
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.0), constrained_layout=True)
    modes = ["clock_only", "ridge_frozen", "full"]
    for ax, policy, letter, color in [(axs[0, 0], "MRAD", "a", TEAL), (axs[0, 1], "flexible_one_look", "b", NAVY)]:
        groups = [o.loc[o.policy.eq(policy) & o["mode"].eq(m), "V"].to_numpy() for m in modes]
        draw_violin_points(ax, groups, [color] * 3, seed=90)
        ax.set_xticks(range(1, 4), ["Clock", "Ridge", "Full"])
        ax.set_ylabel("Calibrated value")
        panel(ax, letter, policy.replace("_", " ")); finish(ax, "y")
    W = o.pivot(index=["bank_id", "episode", "common_seed"], columns=["policy", "mode"], values="V")
    ax = axs[1, 0]
    dc = W[("MRAD", "clock_only")] - W[("flexible_one_look", "clock_only")]
    ax.hist(dc, bins=35, color=TEAL, alpha=0.78, edgecolor="white", lw=0.35)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Paired clock difference"); ax.set_ylabel("Episodes")
    panel(ax, "c", "Every paired episode gains clock value"); finish(ax, "y")
    ax = axs[1, 1]
    labels = [r"$\epsilon_{nr}^M$", r"$\epsilon_{nr}^C$", r"$\epsilon_{clock}^M$", r"$\epsilon_{clock}^C$"]
    s = data[16].iloc[0]; vals = [s.eps_nr_M, s.eps_nr_C, s.eps_clock_M, s.eps_clock_C]
    y = np.arange(4)[::-1]
    ax.hlines(y, 0, vals, color=[TEAL, NAVY, TEAL, NAVY], lw=1.8)
    ax.scatter(vals, y, c=[TEAL, NAVY, TEAL, NAVY], s=38)
    ax.set_yticks(y, labels); ax.set_xlabel("Absolute value residual")
    panel(ax, "d", "Transport residuals are balanced across policies"); finish(ax, "x")
    save(fig, "si_fig_s5.pdf")


def supplementary_6(data: dict[int, pd.DataFrame]) -> None:
    b = bank_policy(data[3]); drift = data[11].copy(); drift["rate"] = drift.success_count / drift.evaluation_episodes
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 6.0), constrained_layout=True)
    ax = axs[0, 0]
    for cls in CLASS_ORDER:
        z = b[b.bank_class.eq(cls)]; x = z.MRAD_gated - z.flexible_one_look
        ax.scatter(jitter(len(x), 0.1, len(x)) + CLASS_ORDER.index(cls) + 1, x, c=CLASS_COLORS[cls], s=23, edgecolor="white", lw=0.35, alpha=0.82)
        m, lo, hi = mean_ci(x); pos = CLASS_ORDER.index(cls) + 1
        ax.errorbar(pos, m, yerr=[[m-lo], [hi-m]], fmt="D", color=INK, capsize=3, ms=4)
    ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(range(1,5), [CLASS_SHORT[c] for c in CLASS_ORDER]); ax.set_ylabel("MRAD minus flexible one-look")
    panel(ax, "a", "Class-specific policy effects"); finish(ax, "y")
    ax = axs[0, 1]
    for v in VERDICT_ORDER:
        z=b[b.final_verdict.eq(v)]; x=z.MRAD_gated-z.flexible_one_look
        ax.scatter(jitter(len(x),0.1,len(x)+5)+VERDICT_ORDER.index(v)+1,x,c=VERDICT_COLORS[v],s=23,edgecolor="white",lw=0.35,alpha=0.82)
        m,lo,hi=mean_ci(x);pos=VERDICT_ORDER.index(v)+1;ax.errorbar(pos,m,yerr=[[m-lo],[hi-m]],fmt="D",color=INK,capsize=3,ms=4)
    ax.axhline(0,color=INK,lw=0.8);ax.set_xticks(range(1,4),VERDICT_ORDER);ax.set_ylabel("MRAD minus flexible one-look")
    panel(ax,"b","Verdict-specific policy effects");finish(ax,"y")
    ax=axs[1,0]
    wide=drift.pivot(index="bank_id",columns="policy",values="rate");dd=wide.MRAD_gated-wide.flexible_one_look
    ax.hist(dd,bins=28,color=TEAL,alpha=0.78,edgecolor="white",lw=0.35);ax.axvline(0,color=INK,lw=0.8);ax.axvline(dd.mean(),color=TEAL,lw=1.2,ls="--")
    ax.set_xlabel("Future-cohort bank difference");ax.set_ylabel("Banks")
    panel(ax,"c","Prospective drift distribution");finish(ax,"y")
    ax=axs[1,1]
    cb = certificate_bank(data)
    cb05 = cb[cb.alpha.eq(0.05)][["bank_id", "I_cert"]]
    gate = data[2].query("cohort == 'confirmatory'")[["bank_id", "final_verdict"]]
    s = gate.merge(data[13]).merge(cb05, on="bank_id")
    for v in VERDICT_ORDER:
        z = s[s.final_verdict.eq(v)]
        ax.scatter(z.debiased_cross_fit_I_rec, z.I_cert, c=VERDICT_COLORS[v], s=24,
                   edgecolor="white", lw=0.35, alpha=0.85, label=v)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel(r"Cross-fit $I_{\mathrm{rec}}$")
    ax.set_ylabel(r"Bank-level $I_{\mathrm{cert}}(0.05)$")
    ax.legend(frameon=False, loc="upper left")
    panel(ax,"d","Certificate versus recoverability");finish(ax,"both")
    save(fig,"si_fig_s6.pdf")


def main() -> None:
    global STAT, FIG, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, default=STAT)
    parser.add_argument("--output", type=Path, default=FIG)
    parser.add_argument("--mirror-output", type=Path, default=None)
    args = parser.parse_args()
    STAT = args.statistics.resolve()
    FIG = args.output.resolve()
    OUT = (args.mirror_output or args.output).resolve()
    if not STAT.is_dir():
        raise FileNotFoundError(f"statistics directory not found: {STAT}")
    set_style()
    data = load()
    builders = [
        figure_1,
        figure_2,
        figure_3,
        figure_4,
        extended_1,
        extended_2,
        extended_3,
        extended_4,
        extended_5,
        supplementary_1,
        supplementary_2,
        supplementary_3,
        supplementary_4,
        supplementary_5,
        supplementary_6,
    ]
    for builder in builders:
        builder(data)
        print(f"generated {builder.__name__}")


if __name__ == "__main__":
    main()
