#!/usr/bin/env python3
"""Rebuild Main Fig. 3 and Extended Data Fig. 7 from compact source data.

The script is deliberately source-record-first. It reads only compact CSVs and
the licensed, no-person OSCAR apparatus photograph shipped beside the manuscript. Chemical
structures are rendered from the frozen CTRP SMILES with RDKit; no response
values or structures are fetched at plot time.
"""

from __future__ import annotations

import math
from io import BytesIO
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageEnhance
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
ASSETS = ROOT / "figure_assets" / "licensed_photos"
OUT = ROOT / "figs_v2"
AUX = ROOT / "working" / "auxiliary_figure_formats"

TEAL = "#2F7C76"
NAVY = "#315D82"
GOLD = "#B48743"
VERMILLION = "#A84A44"
PURPLE = "#655A7C"
SKY = "#7EA6BF"
GRAY = "#6E767B"
LIGHT = "#DDE5E8"
DARK = "#292A33"

DRUG_COLORS = {
    "paclitaxel": TEAL,
    "doxorubicin": VERMILLION,
    "bortezomib": NAVY,
    "vorinostat": GOLD,
}
DRUG_MARKERS = {
    "paclitaxel": "o",
    "doxorubicin": "s",
    "bortezomib": "^",
    "vorinostat": "D",
}


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.6,
            "axes.labelsize": 7.8,
            "axes.labelpad": 2.0,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.4,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "savefig.bbox": None,
        }
    )


def panel_label(fig: plt.Figure, ax: plt.Axes, label: str, dx: float = 0.035, dy: float = 0.033) -> None:
    box = ax.get_position()
    fig.text(
        max(0.004, box.x0 - dx),
        min(0.985, box.y1 + dy),
        label,
        fontsize=14.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=DARK,
    )


def panel_label_side(fig: plt.Figure, ax: plt.Axes, label: str, dx: float) -> None:
    """Place a large panel letter beside, rather than above, a dense axis."""
    box = ax.get_position()
    fig.text(
        max(0.004, box.x0 - dx),
        box.y1 - 0.004,
        label,
        fontsize=14.5,
        fontweight="bold",
        ha="left",
        va="top",
        color=DARK,
    )


def export(fig: plt.Figure, stem: str, dpi: int = 450) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    AUX.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{stem}.pdf"
    svg = AUX / f"{stem}.svg"
    png = AUX / f"{stem}.png"
    gray = AUX / f"{stem}_grayscale.png"
    fig.savefig(pdf, dpi=dpi, facecolor="white")
    fig.savefig(svg, dpi=dpi, facecolor="white")
    fig.savefig(png, dpi=dpi, facecolor="white")
    Image.open(png).convert("L").convert("RGB").save(gray)
    plt.close(fig)


def draw_main_fig3() -> None:
    phase = pd.read_csv(SOURCE / "main_fig4a_n_alpha_phase_map.csv")
    boundary = pd.read_csv(SOURCE / "main_fig4b_selected_alpha_boundaries.csv")

    n_values = np.sort(phase["N"].unique())
    alphas = np.sort(phase["alpha"].unique())
    qfrac = (
        phase.pivot(index="alpha", columns="N", values="minimum_feasible_q_fraction")
        .reindex(index=alphas, columns=n_values)
        .to_numpy()
    )

    fig = plt.figure(figsize=(7.2, 3.60))
    gs = fig.add_gridspec(
        1,
        3,
        left=0.035,
        right=0.985,
        bottom=0.17,
        top=0.91,
        width_ratios=[0.82, 1.17, 1.04],
        wspace=0.47,
    )
    axa, axb, axc = [fig.add_subplot(gs[0, i]) for i in range(3)]

    # a | Context only. The photograph does not carry theorem evidence.
    photo = Image.open(ASSETS / "oscar_modular_lab_robot_acs_2026_cc_by_4.jpg").convert("RGB")
    # Fixed crop of Fig. 6 in Pivin et al. (ACS Synthetic Biology, 2026),
    # retaining the UR3 arm, pipetting head, thermocycler and nearby labware.
    photo = photo.crop((170, 0, 480, 374))
    photo = ImageEnhance.Color(photo).enhance(0.92)
    photo = ImageEnhance.Contrast(photo).enhance(1.04)
    axa.imshow(photo, extent=(0, 1, 0.36, 1), aspect="auto")
    axa.add_patch(
        mpl.patches.Rectangle((0, 0), 1, 0.36, facecolor="#F4F6F5", edgecolor="#C7D0D1", lw=0.7)
    )
    axa.text(0.03, 0.965, "Illustrative finite campaign", color="white", fontsize=8.3,
             fontweight="bold", va="top",
             bbox={"boxstyle": "round,pad=0.18", "fc": DARK, "ec": "none", "alpha": 0.82})
    # Schematic split is intentionally generic and visually separate from the photograph.
    axa.text(0.50, 0.33, "finite campaign $N$", ha="center", va="top", fontsize=7.2, color=DARK)
    for index in range(24):
        row, col = divmod(index, 8)
        x = 0.09 + col * 0.118
        y = 0.235 - row * 0.064
        sampled = index in {0, 2, 5, 9, 14, 19, 23}
        axa.add_patch(mpl.patches.Circle((x, y), 0.020,
                      facecolor=TEAL if sampled else LIGHT,
                      edgecolor=TEAL if sampled else NAVY, linewidth=0.55))
    axa.scatter([0.14, 0.64], [0.047, 0.047], s=18, color=[TEAL, LIGHT],
                edgecolor=[TEAL, NAVY], linewidth=0.55, clip_on=False)
    axa.text(0.19, 0.047, "sampled\npilot $q$", ha="left", va="center", fontsize=7.4, color=TEAL, linespacing=0.92)
    axa.text(0.69, 0.047, "specific complement\n$N-q$", ha="left", va="center", fontsize=7.4, color=NAVY, linespacing=0.92)
    axa.set(xlim=(0, 1), ylim=(0, 1))
    axa.axis("off")

    # b | Exact phase map.
    colours = ["#E7EEF3", "#B5D7E8", TEAL, NAVY]
    cmap = LinearSegmentedColormap.from_list("opal_q", colours)
    cmap.set_bad("#F0ECE5")
    log_alpha = np.log10(alphas)
    x_edges = np.arange(n_values[0] - 0.5, n_values[-1] + 1.5)
    y_edges = np.concatenate(
        [[log_alpha[0] - (log_alpha[1] - log_alpha[0]) / 2],
         (log_alpha[:-1] + log_alpha[1:]) / 2,
         [log_alpha[-1] + (log_alpha[-1] - log_alpha[-2]) / 2]]
    )
    mesh = axb.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(qfrac), cmap=cmap,
                          vmin=0.05, vmax=0.75, shading="flat")
    registered_alpha = 0.02 / 7
    axb.scatter([16], [math.log10(registered_alpha)], s=36, facecolor=GOLD,
                edgecolor="white", linewidth=0.8, zorder=5)
    axb.annotate("registered $N=16$:\ninfeasible", xy=(16, math.log10(registered_alpha)),
                 xytext=(21, math.log10(0.014)), fontsize=7.4, color=GRAY,
                 arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.75},
                 bbox={"boxstyle": "round,pad=0.13", "fc": "white", "ec": "none", "alpha": 0.9})
    axb.set_xlabel("Campaign size, $N$")
    axb.set_ylabel(r"One-sided test size, $\alpha$", labelpad=2)
    ticks = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    axb.set_yticks(np.log10(ticks), [r"$10^{-4}$", r"$3\times10^{-4}$", r"$10^{-3}$",
                                       r"$3\times10^{-3}$", r"$10^{-2}$", r"$3\times10^{-2}$", r"$10^{-1}$"])
    axb.set_xlim(8, 128)
    axb.set_title(r"Exact $N$–$\alpha$ feasibility", loc="left", fontweight="bold", pad=5)
    cbar = fig.colorbar(mesh, ax=axb, pad=0.018, fraction=0.045)
    cbar.ax.set_title(r"$q^\dagger/N$", fontsize=7.4, pad=4)
    cbar.ax.tick_params(labelsize=7.4)

    # c | Selected exact boundaries.
    alpha_order = [0.001, registered_alpha, 0.01, 0.05]
    alpha_colors = [NAVY, GOLD, TEAL, PURPLE]
    alpha_labels = [r"$\alpha=0.001$", r"$\alpha=0.02/7$", r"$\alpha=0.01$", r"$\alpha=0.05$"]
    for alpha, color, label in zip(alpha_order, alpha_colors, alpha_labels):
        candidates = boundary["alpha"].unique()
        chosen = candidates[np.argmin(np.abs(candidates - alpha))]
        frame = boundary[np.isclose(boundary["alpha"], chosen)].sort_values("N")
        axc.plot(frame["N"], frame["minimum_feasible_q"], lw=1.55, color=color, label=label)
    axc.axvline(16, color="#A7ADB0", lw=0.9, ls="--")
    axc.scatter([25], [14], s=35, color=GOLD, edgecolor="white", lw=0.7, zorder=4)
    axc.annotate(r"first feasible" + "\n" + r"$N=25, q^\dagger=14$", xy=(25, 14), xytext=(39, 18.4),
                 fontsize=7.4, color=GRAY,
                 arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.75})
    axc.set(xlim=(8, 128), ylim=(0, 25), xlabel="Campaign size, $N$",
            ylabel=r"Minimum qualifying pilot, $q^\dagger$")
    axc.grid(axis="y", color="#D8DDDF", lw=0.55)
    axc.set_title("Exact finite-population boundary", loc="left", fontweight="bold", pad=5)
    axc.legend(frameon=False, loc="upper right", handlelength=1.5, borderaxespad=0.2)

    for ax, label in zip([axa, axb, axc], "abc"):
        panel_label(fig, ax, label, dx=0.030 if label == "a" else 0.045, dy=0.035)
    export(fig, "main_fig4_certifiability_boundary")


def structure_image(smiles: str, size: tuple[int, int] = (780, 420)) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid frozen SMILES: {smiles}")
    Chem.rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(*size)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.setBackgroundColour((1.0, 1.0, 1.0, 1.0))
    opts.bondLineWidth = 2.2
    opts.padding = 0.012
    opts.minFontSize = 18
    opts.maxFontSize = 28
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return np.asarray(Image.open(BytesIO(drawer.GetDrawingText())).convert("RGB"))


def draw_ed7() -> None:
    structures = pd.read_csv(SOURCE / "extended_data_fig7a_frozen_compound_structures.csv")
    matrix = pd.read_csv(SOURCE / "extended_data_fig7a_locked_positive_auc_matrix.csv", dtype={"family_id": str})
    dose = pd.read_csv(SOURCE / "extended_data_fig7b_ncih1563_measured_dose_response.csv")
    selection = pd.read_csv(SOURCE / "extended_data_fig7b_dose_response_exemplar_selection.csv", dtype={"family_id": str})
    tau = pd.read_csv(SOURCE / "extended_data_fig7a_calibration_thresholds.csv")
    merged = pd.read_csv(SOURCE / "extended_data_fig7b_score_headroom.csv", keep_default_na=False)
    values = pd.read_csv(SOURCE / "extended_data_fig7c_measured_value_distributions.csv", keep_default_na=False)
    intervals = pd.read_csv(SOURCE / "extended_data_fig7d_endpoint_intervals.csv")

    selected = selection.loc[selection["selected"].astype(bool)]
    assert len(selected) == 1 and str(selected.iloc[0]["family_id"]) == "155421"
    assert len(matrix) == 28 and len(dose) == 64
    assert np.isclose(matrix["normalized_auc"].min(), 0.47606)
    assert np.isclose(matrix["normalized_auc"].max(), 1.40590)

    fig = plt.figure(figsize=(7.2, 8.20))
    outer = fig.add_gridspec(
        4, 1,
        left=0.105, right=0.985, bottom=0.050, top=0.975,
        height_ratios=[2.00, 1.35, 1.15, 1.15], hspace=0.45,
    )
    middle = outer[2].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.48)
    bottom = outer[3].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.48)

    # a | Structures aligned with the complete measured response matrix.
    agrid = outer[0].subgridspec(3, 1, height_ratios=[1.02, 1.04, 0.14], hspace=0.08)
    struct_grid = agrid[0].subgridspec(1, 4, wspace=0.04)
    struct_axes = [fig.add_subplot(struct_grid[0, i]) for i in range(4)]
    structures = structures.sort_values("display_order")
    for ax, row in zip(struct_axes, structures.itertuples()):
        ax.imshow(structure_image(row.cpd_smiles), interpolation="lanczos")
        ax.set_title(str(row.cpd_name).capitalize(), fontsize=7.6, pad=1.8)
        ax.axis("off")
    ax_heat = fig.add_subplot(agrid[1])
    row_order = matrix.sort_values("row_order")[["ccl_name", "row_order"]].drop_duplicates().sort_values("row_order")["ccl_name"].tolist()
    drug_order = structures["cpd_name"].tolist()
    heat = matrix.pivot(index="ccl_name", columns="cpd_name", values="normalized_auc").reindex(index=row_order, columns=drug_order)
    auc_cmap = LinearSegmentedColormap.from_list("auc", [TEAL, "#E8F0EE", "#F5F2E9", GOLD])
    im = ax_heat.imshow(heat.to_numpy(), aspect="auto", cmap=auc_cmap, vmin=0.47606, vmax=1.40590)
    ax_heat.set_yticks(np.arange(len(row_order)), row_order)
    # Compound names are carried by the aligned structure strip above; omitting
    # redundant heat-map x tick labels protects the colorbar at final height.
    ax_heat.set_xticks([])
    ax_heat.tick_params(length=0, pad=2.0, labelsize=7.5)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = float(heat.iloc[i, j])
            text_color = "white" if val < 0.56 or val > 1.28 else DARK
            ax_heat.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.7,
                         fontweight="medium", color=text_color)
    cax = fig.add_subplot(agrid[2])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("Normalized viability AUC (lower = stronger response)", fontsize=7.4, labelpad=2)
    cbar.ax.tick_params(labelsize=7.4)
    ax_heat.set_title("Complete locked POSITIVE response matrix", loc="left", fontsize=8.5,
                      fontweight="bold", pad=3)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)

    # b | Archive-reported weighted viability points; no fitted curve.
    bgrid = outer[1].subgridspec(1, 2, width_ratios=[4.55, 1.25], wspace=0.08)
    axb = fig.add_subplot(bgrid[0, 0])
    axb_key = fig.add_subplot(bgrid[0, 1])
    for row in structures.itertuples():
        frame = dose[dose["cpd_name"].eq(row.cpd_name)].sort_values("cpd_conc_umol")
        assert len(frame) == 16 and frame["cpd_conc_umol"].nunique() == 16 and frame["qc_type"].eq(0).all()
        axb.plot(frame["cpd_conc_umol"], frame["cpd_avg_pv"],
                 color=DRUG_COLORS[row.cpd_name], marker=DRUG_MARKERS[row.cpd_name],
                 ms=3.2, lw=1.1, markeredgewidth=0,
                 label=f"{row.cpd_name.capitalize()} ({frame['normalized_auc'].iloc[0]:.2f})")
    axb.set_xscale("log")
    axb.axhline(1.0, color="#A7ADB0", lw=0.8, ls="--")
    axb.set(xlabel=r"Concentration ($\mu$M)", ylabel="Weighted viability, cpd_avg_pv")
    axb.set_title(r"NCIH1563 measured response ($n=16$ per drug)", loc="left",
                  fontweight="bold", pad=2)
    handles, labels = axb.get_legend_handles_labels()
    axb_key.axis("off")
    axb_key.legend(handles, labels, title="Corrected AUC", title_fontsize=7.4,
                   frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.50),
                   handlelength=1.5, handletextpad=0.35, borderaxespad=0.0,
                   labelspacing=0.32)

    # c | Calibration risk curve.
    axc = fig.add_subplot(middle[0, 0])
    axc.plot(tau["tau"], tau["false_activation_cp_upper"], color=NAVY, marker="o", lw=1.7, ms=4.0)
    axc.axhline(0.05, color=VERMILLION, ls="--", lw=1.15, label="Risk limit 0.05")
    axc.axvline(0.5, color=TEAL, lw=1.25, label=r"Frozen $\tau=0.5$")
    for row in tau.itertuples():
        if row.tau in {0.0, 0.5}:
            axc.annotate(f"{int(row.false_activations)}/{int(row.n_null_families)}",
                         (row.tau, row.false_activation_cp_upper), xytext=(4, 5),
                         textcoords="offset points", fontsize=7.4)
    axc.set(xlabel=r"Candidate threshold $\tau$", ylabel="99.5% NULL-risk upper bound", ylim=(0, 0.076))
    axc.set_title("Risk-constrained calibration", loc="left", fontweight="bold", pad=2)
    axc.legend(frameon=False, loc="upper right", ncol=2, columnspacing=0.6, handlelength=1.4)

    # d | Frozen score against measured target opportunity.
    axd = fig.add_subplot(middle[0, 1])
    merged["truth_stratum_evaluation_only"] = merged["truth_stratum_evaluation_only"].replace("", "NULL")
    colors = {"NULL": GRAY, "AMBIGUOUS": GOLD, "POSITIVE": TEAL}
    markers = {"NULL": "o", "AMBIGUOUS": "D", "POSITIVE": "^"}
    for group in ["NULL", "AMBIGUOUS", "POSITIVE"]:
        frame = merged[merged["truth_stratum_evaluation_only"].eq(group)]
        axd.scatter(frame["score"], frame["oracle_headroom"],
                    s=15 if group == "NULL" else 33, c=colors[group], marker=markers[group],
                    alpha=0.38 if group == "NULL" else 0.90, linewidth=0, label=f"{group} (n={len(frame)})")
    axd.axvline(0.5, color=VERMILLION, ls="--", lw=1.15)
    axd.set(xlabel="Frozen observable-only score", ylabel="Measured full-state headroom", xlim=(-0.015, 0.53))
    axd.set_title("Source score misses target opportunity", loc="left", fontweight="bold", pad=2)
    axd.legend(frameon=False, loc="upper left", ncol=1, handletextpad=0.3, borderaxespad=0.2)

    # e | Available versus recovered value.
    axe = fig.add_subplot(bottom[0, 0])
    values["truth_stratum_evaluation_only"] = values["truth_stratum_evaluation_only"].replace("", "NULL")
    positions = {"Full-state oracle headroom": 0, "Executed gain vs fixed K2": 1}
    rng = np.random.default_rng(20260727)
    for metric, pos in positions.items():
        frame = values[values["metric"].eq(metric)]
        jitter = rng.normal(0, 0.040, len(frame))
        axe.scatter(frame["value"], np.full(len(frame), pos) + jitter,
                    c=[colors.get(v, GRAY) for v in frame["truth_stratum_evaluation_only"]],
                    s=11, alpha=0.42, linewidth=0)
        axe.boxplot(frame["value"], positions=[pos], widths=0.30, vert=False,
                    showfliers=False, patch_artist=True,
                    boxprops={"facecolor": LIGHT, "edgecolor": NAVY},
                    medianprops={"color": NAVY, "linewidth": 1.35},
                    whiskerprops={"color": NAVY}, capprops={"color": NAVY})
    axe.axvline(0, color=DARK, lw=0.7)
    axe.set_yticks([0, 1], ["Oracle\nheadroom", "Executed gain\nvs $K=2$"])
    axe.set_xscale("symlog", linthresh=0.01, linscale=0.8)
    axe.set_xlim(-0.001, 0.58)
    axe.set_xlabel("Measured value contrast (symlog)")
    axe.set_title("Available opportunity is not recovered", loc="left", fontweight="bold", pad=2)
    axe.text(0.98, 0.94, "mean headroom = 0.0132\nmean executed gain = 0", transform=axe.transAxes,
             ha="right", va="top", fontsize=7.4,
             bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.92})

    # f | Exact locked endpoint summaries.
    axf = fig.add_subplot(bottom[0, 1])
    ypos = np.arange(len(intervals))[::-1]
    for idx, row in enumerate(intervals.itertuples()):
        color = TEAL if bool(row.binding) else NAVY
        axf.errorbar(row.point, ypos[idx], xerr=np.array([[row.point-row.lower], [row.upper-row.point]]),
                     fmt="o", color=color, ecolor=color, elinewidth=1.6, capsize=3, ms=4.5)
        axf.text(0.54, ypos[idx], f"{int(row.events)}/{int(row.n)}; upper {row.upper:.3f}",
                 ha="right", va="center", fontsize=7.4,
                 bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.90})
    axf.axvline(0.05, color=VERMILLION, ls="--", lw=1.1)
    axf.set_yticks(ypos, ["NULL false\nactivation", "All-family\nactivation", "POSITIVE\nsensitivity"])
    axf.set(xlabel="Activation probability", xlim=(-0.01, 0.56), ylim=(-0.60, 2.60))
    axf.set_title("Exact locked endpoint summary", loc="left", fontweight="bold", pad=2)
    axf.text(0.98, 0.68, "paired-gain 97.5% lower bound = 0", transform=axf.transAxes,
             ha="right", va="center", fontsize=7.4,
             bbox={"boxstyle": "round,pad=0.11", "fc": "white", "ec": "none", "alpha": 0.92})

    a_box = struct_axes[0].get_position()
    fig.text(max(0.004, a_box.x0 - 0.040), 0.985, "a", fontsize=14.5,
             fontweight="bold", ha="left", va="top", color=DARK)
    panel_label_side(fig, axb, "b", dx=0.095)
    panel_label_side(fig, axc, "c", dx=0.095)
    panel_label_side(fig, axd, "d", dx=0.075)
    panel_label(fig, axe, "e", dx=0.095, dy=0.008)
    panel_label(fig, axf, "f", dx=0.075, dy=0.008)
    export(fig, "extended_data_fig7_ctrp_diagnostics")


def main() -> None:
    style()
    draw_main_fig3()
    draw_ed7()


if __name__ == "__main__":
    main()
