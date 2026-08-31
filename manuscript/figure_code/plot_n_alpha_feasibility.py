#!/usr/bin/env python3
"""Generate the exact N–alpha finite-campaign certification phase map."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "fig2"
DATA_DIR = ROOT / "figure_source_data"
SPEC = ROOT / "governance" / "N_ALPHA_PHASE_MAP_SPEC_V1.md"
CORRIGENDUM = ROOT / "governance" / "N_ALPHA_PHASE_MAP_CORRIGENDUM_V2.md"

N_VALUES = np.arange(8, 129, dtype=int)
ALPHAS = np.logspace(-4, -1, 181)
REGISTERED_ALPHA = 0.02 / 7
DISPLAY_ROUNDED_ALPHA = 0.003
SELECTED_ALPHAS = (0.001, REGISTERED_ALPHA, 0.01, 0.05)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def all_success_null_probability(n: int, q: int) -> float:
    """Exact p(X=q) at the largest null complement composition."""
    if not (1 <= q < n):
        raise ValueError("Require 1 <= q < N")
    m0 = q + (n - q) // 2
    return math.comb(m0, q) / math.comb(n, q)


def minimum_feasible_q(n: int, alpha: float) -> int | None:
    feasible = [
        q
        for q in range(1, n)
        if all_success_null_probability(n, q) <= alpha
    ]
    return min(feasible) if feasible else None


def validate_registered_slice() -> None:
    expected = {
        2: 0.3000000000000000,
        4: 0.11538461538461539,
        6: 0.057692307692307696,
        8: 0.038461538461538464,
        10: 0.03571428571428571,
        12: 0.05,
        14: 0.125,
    }
    for q, target in expected.items():
        observed = all_success_null_probability(16, q)
        if not math.isclose(observed, target, rel_tol=0.0, abs_tol=1e-15):
            raise AssertionError((q, observed, target))
        if observed <= DISPLAY_ROUNDED_ALPHA:
            raise AssertionError(f"Registered impossibility failed at q={q}")
    if minimum_feasible_q(24, DISPLAY_ROUNDED_ALPHA) != 15:
        raise AssertionError("Rounded-alpha sensitivity must yield N=24, q=15")
    if minimum_feasible_q(24, REGISTERED_ALPHA) is not None:
        raise AssertionError("N=24 must be infeasible at exact alpha=0.02/7")
    if minimum_feasible_q(25, REGISTERED_ALPHA) != 14:
        raise AssertionError("Exact registered allocation must first pass at N=25, q=14")


def build_grid() -> tuple[np.ndarray, np.ndarray]:
    q_min = np.full((len(ALPHAS), len(N_VALUES)), np.nan)
    q_fraction = np.full_like(q_min, np.nan)
    for j, n in enumerate(N_VALUES):
        for i, alpha in enumerate(ALPHAS):
            q = minimum_feasible_q(int(n), float(alpha))
            if q is not None:
                q_min[i, j] = q
                q_fraction[i, j] = q / n
    return q_min, q_fraction


def write_source_data(q_min: np.ndarray, q_fraction: np.ndarray) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / "main_fig4a_n_alpha_phase_map.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "N",
                "alpha",
                "minimum_feasible_q",
                "minimum_feasible_q_fraction",
                "feasible",
            ]
        )
        for i, alpha in enumerate(ALPHAS):
            for j, n in enumerate(N_VALUES):
                feasible = bool(np.isfinite(q_min[i, j]))
                writer.writerow(
                    [
                        int(n),
                        f"{alpha:.12g}",
                        int(q_min[i, j]) if feasible else "",
                        f"{q_fraction[i, j]:.12g}" if feasible else "",
                        str(feasible).lower(),
                    ]
                )

    with (DATA_DIR / "main_fig4b_selected_alpha_boundaries.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["N", "alpha", "minimum_feasible_q", "feasible"])
        for alpha in SELECTED_ALPHAS:
            for n in N_VALUES:
                q = minimum_feasible_q(int(n), alpha)
                writer.writerow(
                    [int(n), alpha, q if q is not None else "", str(q is not None).lower()]
                )

    with (DATA_DIR / "main_fig4c_n16_exact_slice.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "N",
                "q",
                "alpha_registered_exact",
                "alpha_display_rounded",
                "boundary_null_probability",
            ]
        )
        for q in range(1, 16):
            writer.writerow(
                [
                    16,
                    q,
                    f"{REGISTERED_ALPHA:.15g}",
                    DISPLAY_ROUNDED_ALPHA,
                    f"{all_success_null_probability(16, q):.15g}",
                ]
            )


def draw(q_min: np.ndarray, q_fraction: np.ndarray) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.labelsize": 10.2,
            "axes.titlesize": 10.5,
            "legend.fontsize": 8.6,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "axes.linewidth": 0.85,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    colours = ["#DDE5E8", "#8AB8B0", "#2F7C76", "#244F69"]
    cmap = LinearSegmentedColormap.from_list("opal_q", colours)
    cmap.set_bad("#F0ECE5")

    fig, (ax0, ax1) = plt.subplots(
        1,
        2,
        figsize=(7.25, 3.45),
        gridspec_kw={"width_ratios": [1.14, 1]},
    )

    x_edges = np.arange(N_VALUES[0] - 0.5, N_VALUES[-1] + 1.5)
    log_alpha = np.log10(ALPHAS)
    y_edges = np.concatenate(
        [
            [log_alpha[0] - (log_alpha[1] - log_alpha[0]) / 2],
            (log_alpha[:-1] + log_alpha[1:]) / 2,
            [log_alpha[-1] + (log_alpha[-1] - log_alpha[-2]) / 2],
        ]
    )
    mesh = ax0.pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_invalid(q_fraction),
        cmap=cmap,
        vmin=0.05,
        vmax=0.75,
        shading="flat",
        rasterized=False,
    )
    ax0.scatter(
        [16],
        [math.log10(REGISTERED_ALPHA)],
        s=38,
        facecolor="#B48743",
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
    )
    ax0.annotate(
        "registered $N=16$:\ninfeasible",
        xy=(16, math.log10(REGISTERED_ALPHA)),
        xytext=(10.5, math.log10(0.018)),
        arrowprops={"arrowstyle": "->", "color": "#6E767B", "lw": 0.8},
        color="#4C5458",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.90},
    )
    ax0.set_xlabel("Campaign size, $N$")
    ax0.set_ylabel(r"One-sided test size, $\alpha$")
    ax0.set_yticks(np.log10([0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]))
    ax0.set_yticklabels(["0.0001", "0.0003", "0.001", "0.003", "0.01", "0.03", "0.1"])
    ax0.set_xlim(8, 128)
    cbar = fig.colorbar(mesh, ax=ax0, pad=0.020, fraction=0.045)
    cbar.ax.set_title(r"$q^\dagger/N$", fontsize=9, pad=6)
    ax0.text(-0.13, 1.08, "a", transform=ax0.transAxes, fontweight="bold",
             fontsize=14, va="top")

    line_colours = ["#315D82", "#B48743", "#2F7C76", "#7A5978"]
    selected_labels = (
        r"$\alpha=0.001$",
        r"$\alpha=0.02/7$",
        r"$\alpha=0.01$",
        r"$\alpha=0.05$",
    )
    for alpha, label, colour in zip(SELECTED_ALPHAS, selected_labels, line_colours):
        vals = [
            minimum_feasible_q(int(n), alpha)
            if minimum_feasible_q(int(n), alpha) is not None
            else np.nan
            for n in N_VALUES
        ]
        ax1.plot(N_VALUES, vals, lw=1.8, color=colour, label=label)
    ax1.axvline(16, color="#A7ADB0", lw=1, ls="--")
    ax1.set_xlim(8, 128)
    ax1.set_ylim(0, 25)
    ax1.set_xlabel("Campaign size, $N$")
    ax1.set_ylabel("Minimum pilot not excluded, $q^\\dagger$", labelpad=7)
    ax1.grid(axis="y", color="#D8DDDF", lw=0.6)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper right", frameon=False, ncol=1, columnspacing=0.8)
    ax1.text(-0.13, 1.08, "b", transform=ax1.transAxes, fontweight="bold",
             fontsize=14, va="top")

    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.18, top=0.93, wspace=0.42)
    base = FIG_DIR / "main_fig4_certifiability_boundary"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=360, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    validate_registered_slice()
    q_min, q_fraction = build_grid()
    write_source_data(q_min, q_fraction)
    draw(q_min, q_fraction)
    report = {
        "schema": "OPAL_N_ALPHA_PHASE_MAP_VALIDATION_V2",
        "status": "PASS",
        "calculation_role": "ANALYTIC_DESIGN_RESULT",
        "spec_sha256": sha256(SPEC),
        "corrigendum_sha256": sha256(CORRIGENDUM),
        "N_range": [int(N_VALUES[0]), int(N_VALUES[-1])],
        "alpha_range": [float(ALPHAS[0]), float(ALPHAS[-1])],
        "registered_point": {
            "N": 16,
            "alpha": REGISTERED_ALPHA,
            "alpha_expression": "0.02/7",
            "feasible": minimum_feasible_q(16, REGISTERED_ALPHA) is not None,
        },
        "exact_registered_first_feasible": {
            "N": 25,
            "q": 14,
            "boundary_null_probability": all_success_null_probability(25, 14),
        },
        "rounded_display_sensitivity": {
            "alpha": DISPLAY_ROUNDED_ALPHA,
            "first_feasible_N": 24,
            "q": 15,
            "boundary_null_probability": all_success_null_probability(24, 15),
            "evidence_role": "DISPLAY_ROUNDING_SENSITIVITY_NOT_REGISTERED_BOUNDARY",
        },
        "selected_alpha_first_feasible_N": {
            ("0.02/7" if alpha == REGISTERED_ALPHA else str(alpha)): next(
                (
                    int(n)
                    for n in N_VALUES
                    if minimum_feasible_q(int(n), alpha) is not None
                ),
                None,
            )
            for alpha in SELECTED_ALPHAS
        },
    }
    (ROOT / "governance" / "N_ALPHA_PHASE_MAP_VALIDATION_V2.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
