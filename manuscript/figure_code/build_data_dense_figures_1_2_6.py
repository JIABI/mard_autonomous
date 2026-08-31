#!/usr/bin/env python3
"""Build the data-dense biological main figures (1, 2 and 6).

The redesign is presentation-only.  It reads the same staged publication
tables and traceable image assets as the preceding release, but gives the
measured population, raw microscopy and dose-level observations visual
priority over summary cards.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw

from build_sa_figures_1_2_6 import _load_inputs
from sa_figstyle import (
    AUTHORIZED,
    COMPARATOR,
    CRITERION,
    FALLBACK,
    GRID,
    HEIGHT_IN,
    INK,
    NEGATIVE,
    PANEL,
    POSITIVE,
    PROVENANCE,
    SECONDARY,
    SURFACE,
    TRUTH_NULL,
    TRUTH_AMBIGUOUS,
    WHITE,
    WIDTH_IN,
    WITHHELD,
    apply_style,
    clean_axis,
    export_figure,
    panel_label,
    provenance_tag,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
ASSETS = ROOT / "figure_assets"

CHANNELS = {
    1: ("DNA", np.array([0.22, 0.48, 1.00])),
    2: ("ER", np.array([1.00, 0.72, 0.10])),
    3: ("RNA", np.array([0.95, 0.16, 0.68])),
    4: ("AGP", np.array([0.12, 0.86, 0.42])),
    5: ("Mito", np.array([0.05, 0.80, 0.95])),
}

# Local identity palette for the four compounds in the CTRP dose-response
# grid.  The same colour follows each compound from its structure title through
# all seven measured cell-line curves.
COMPOUND_COLOURS = {
    "paclitaxel": "#2E6DB8",
    "doxorubicin": "#7A5AA6",
    "bortezomib": "#00846B",
    "vorinostat": "#A87508",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _read_cp_population() -> tuple[pd.DataFrame, list[Path]]:
    assignment_path = SOURCE / "cell_painting_final_preoutcome_assignments.csv"
    outcome_path = SOURCE / "cell_painting_final_outcomes.csv"
    assignments = pd.read_csv(assignment_path)
    outcomes = pd.read_csv(outcome_path)
    merged = assignments.merge(
        outcomes,
        on=["unit_id", "partition", "feature_complete"],
        how="inner",
        validate="one_to_one",
    )
    require(len(merged) == 11_265, "Cell Painting join no longer contains 11,265 units")
    measured = merged.loc[merged["outcome_status"].eq("MEASURED")].copy()
    failures = merged.loc[merged["outcome_status"].eq("TECHNICAL_FAILURE")].copy()
    require(len(measured) == 11_002, "Cell Painting measured outcome count changed")
    require(len(failures) == 263, "Cell Painting technical failure count changed")
    require(bool(measured["feature_complete"].all()), "A measured unit lost decision-time features")
    selected_measured = measured.loc[measured["opal_v5_final_test_active"].astype(bool)]
    require(len(selected_measured) == 586, "Measured selected count changed")
    counts = selected_measured["truth"].fillna("NULL").value_counts().to_dict()
    require(counts == {"POSITIVE": 384, "NULL": 197, "AMBIGUOUS": 5}, "Measured selected strata changed")
    require(int(failures["opal_v5_final_test_active"].astype(bool).sum()) == 9, "Selected failure count changed")
    return merged, [assignment_path, outcome_path]


def _contract_axes(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, contract: pd.DataFrame, panel: str) -> None:
    grid = spec.subgridspec(1, 4, wspace=0.55)
    indexed = contract.set_index("metric")
    definitions = [
        ("False activation", "False activation", (0.0, 0.085), [0, 0.04, 0.075], ["0", "4", "7.5"], 100.0),
        ("False discovery", "False discovery", (0.30, 0.40), [0.30, 0.35, 0.40], ["30", "35", "40"], 100.0),
        ("Positive sensitivity", "Sensitivity", (0.045, 0.062), [0.05, 0.055, 0.06], ["5.0", "5.5", "6.0"], 100.0),
        ("Executed value", "Executed value\n($\\times 10^{-3}$)", (0.0, 0.0022), [0, 0.001, 0.002], ["0", "1", "2"], 1000.0),
    ]
    for index, (metric, title, limits, ticks, ticklabels, multiplier) in enumerate(definitions):
        ax = fig.add_subplot(grid[0, index])
        if index == 0:
            panel_label(ax, panel, x=-0.28, y=1.13)
        row = indexed.loc[metric]
        point = float(row["point_estimate"])
        bound = float(row["one_sided_bound"])
        criterion = float(row["criterion"])
        status = str(row["status"])
        ax.hlines(0, limits[0], limits[1], color=GRID, linewidth=1.4)
        ax.plot([point, bound], [0, 0], color=WITHHELD, linewidth=2.2, zorder=2)
        ax.scatter([point], [0], s=42, color=WITHHELD, edgecolor=WHITE, linewidth=0.7, zorder=4)
        ax.scatter([bound], [0], s=45, marker="D", facecolor=WHITE, edgecolor=WITHHELD, linewidth=1.0, zorder=4)
        ax.axvline(criterion, color=CRITERION, linewidth=1.0, linestyle=(0, (3, 2)))
        symbol = "≤" if str(row["direction"]) == "upper" and status == "pass" else ">"
        if metric in {"False activation", "False discovery", "Positive sensitivity"}:
            value_text = f"{bound * multiplier:.2f} {symbol} {criterion * multiplier:g}"
        else:
            value_text = f"{bound * multiplier:.2f} {symbol} {criterion * multiplier:g}"
        ax.set_title(
            f"{title}\n{value_text}",
            loc="center",
            color=WITHHELD if status != "pass" else INK,
            pad=5,
        )
        ax.set_xlim(*limits)
        ax.set_ylim(-0.18, 0.18)
        ax.set_xticks(ticks, ticklabels)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        clean_axis(ax, "x")


def build_fig1(inputs: dict[str, Any]) -> tuple[plt.Figure, list[Path], dict[str, str], dict[str, int | float | str]]:
    population, population_sources = _read_cp_population()
    measured = population.loc[population["outcome_status"].eq("MEASURED")].copy()
    selected = measured.loc[measured["opal_v5_final_test_active"].astype(bool)].copy()
    nonselected = measured.loc[~measured["opal_v5_final_test_active"].astype(bool)].copy()
    selected["display_truth"] = selected["truth"].fillna("NULL")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    outer = fig.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.975,
        bottom=0.085,
        top=0.925,
        height_ratios=[1.62, 1.0],
        width_ratios=[1.17, 0.83],
        hspace=0.39,
        wspace=0.34,
    )

    hero = outer[0, :].subgridspec(2, 2, height_ratios=[0.25, 1.0], width_ratios=[1.0, 0.22], hspace=0.03, wspace=0.04)
    ax_top = fig.add_subplot(hero[0, 0])
    ax_main = fig.add_subplot(hero[1, 0], sharex=ax_top)
    ax_right = fig.add_subplot(hero[1, 1], sharey=ax_main)
    ax_empty = fig.add_subplot(hero[0, 1])
    ax_empty.axis("off")

    panel_label(ax_top, "A", x=-0.08, y=1.10)
    ax_top.set_title(
        "Selected POSITIVE and measured-NULL compounds overlap in decision-time predicted gain",
        loc="left",
        pad=5,
    )
    bins_x = np.linspace(-0.065, 0.112, 55)
    ax_top.hist(nonselected["predicted_gain"], bins=bins_x, color="#BFC7C4", alpha=0.78, linewidth=0)
    truth_styles = [
        ("POSITIVE", POSITIVE, "selected POSITIVE"),
        ("NULL", TRUTH_NULL, "selected measured NULL"),
        ("AMBIGUOUS", TRUTH_AMBIGUOUS, "selected AMBIGUOUS"),
    ]
    for truth, colour, label in truth_styles:
        values = selected.loc[selected["display_truth"].eq(truth), "predicted_gain"]
        ax_top.hist(values, bins=bins_x, histtype="step", linewidth=1.25, color=colour, label=label)
    ax_top.set_yscale("log")
    ax_top.set_ylim(0.8, 1_600)
    ax_top.set_yticks([1, 10, 100, 1_000], ["1", "10", "100", "1,000"])
    ax_top.set_ylabel("Count (log)")
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.spines["bottom"].set_visible(False)
    legend_handles = [
        Patch(facecolor="#BFC7C4", edgecolor="none", label="nonselected measured"),
        Line2D([0], [0], color=POSITIVE, linewidth=1.4, label="selected POSITIVE"),
        Line2D([0], [0], color=TRUTH_NULL, linewidth=1.4, label="selected measured NULL"),
        Line2D([0], [0], color=TRUTH_AMBIGUOUS, linewidth=1.4, label="selected AMBIGUOUS"),
    ]
    ax_top.legend(
        handles=legend_handles,
        loc="lower right",
        ncol=2,
        columnspacing=0.9,
        handletextpad=0.4,
        borderaxespad=0.25,
        frameon=True,
        facecolor=WHITE,
        edgecolor="none",
        framealpha=0.88,
    )
    clean_axis(ax_top)

    hexbin = ax_main.hexbin(
        nonselected["predicted_gain"],
        nonselected["gain"],
        gridsize=(64, 44),
        extent=(-0.065, 0.112, -0.72, 0.68),
        bins="log",
        mincnt=1,
        cmap="Greys",
        linewidths=0,
        alpha=0.88,
        rasterized=True,
        zorder=1,
    )
    groups = [
        ("POSITIVE", POSITIVE, "o", "POSITIVE (n=384)"),
        ("NULL", TRUTH_NULL, "o", "measured NULL (n=197)"),
        ("AMBIGUOUS", TRUTH_AMBIGUOUS, "^", "AMBIGUOUS (n=5)"),
    ]
    for truth, colour, marker, label in groups:
        frame = selected.loc[selected["display_truth"].eq(truth)]
        ax_main.scatter(
            frame["predicted_gain"],
            frame["gain"],
            s=15 if truth != "AMBIGUOUS" else 28,
            marker=marker,
            facecolor=colour if truth != "NULL" else WHITE,
            edgecolor=colour,
            linewidth=0.58,
            alpha=0.76,
            label=label,
            zorder=3,
        )
    exemplars = inputs["exemplars"]
    for _, row in exemplars.iterrows():
        colour = POSITIVE if str(row["display_group"]) == "active POSITIVE" else TRUTH_NULL
        ax_main.scatter([row["predicted_gain"]], [row["gain"]], s=78, marker="o", facecolor="none", edgecolor=colour, linewidth=1.35, zorder=5)
        short = str(row["unit_id"]).split("-")[1]
        positive_exemplar = float(row["gain"]) > 0
        text_position = (-0.052, 0.53 if positive_exemplar else -0.53)
        ax_main.annotate(
            short,
            xy=(row["predicted_gain"], row["gain"]),
            xytext=text_position,
            textcoords="data",
            fontsize=7.0,
            color=colour,
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "-", "lw": 0.55, "color": colour},
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 1.0},
        )
    ax_main.axhline(0, color=INK, linewidth=0.65, linestyle=(0, (3, 2)))
    ax_main.set_xlim(-0.065, 0.112)
    ax_main.set_ylim(-0.72, 0.68)
    ax_main.set_xlabel("Predicted net gain available at decision time")
    ax_main.set_ylabel("Measured realized net gain")
    clean_axis(ax_main)
    cbar = fig.colorbar(hexbin, ax=ax_right, location="right", fraction=0.30, pad=0.08)
    cbar.set_label("Nonselected units per hexagon")
    density_max = float(np.nanmax(hexbin.get_array()))
    density_ticks = [tick for tick in (1, 3, 10, 30, 100, 300) if tick <= density_max]
    cbar.set_ticks(density_ticks)
    cbar.set_ticklabels([f"{tick:g}" for tick in density_ticks])
    cbar.outline.set_linewidth(0.45)
    bins_y = np.linspace(-0.72, 0.68, 46)
    ax_right.hist(nonselected["gain"], bins=bins_y, orientation="horizontal", color="#BFC7C4", alpha=0.78, linewidth=0)
    for truth, colour, _ in truth_styles:
        values = selected.loc[selected["display_truth"].eq(truth), "gain"]
        ax_right.hist(values, bins=bins_y, orientation="horizontal", histtype="step", linewidth=1.25, color=colour)
    ax_right.set_xscale("log")
    ax_right.set_xlim(0.8, 2_000)
    ax_right.set_xticks([1, 100, 1_000], ["1", "100", "1k"])
    ax_right.tick_params(axis="y", labelleft=False)
    ax_right.set_xlabel("Count (log)")
    ax_right.spines["left"].set_visible(False)
    clean_axis(ax_right)
    ax_top.text(
        0.010,
        0.93,
        "11,002 measured outcomes\n586 selected and measured\n9 additional selections had technical failures",
        transform=ax_top.transAxes,
        ha="left",
        va="top",
        color=SECONDARY,
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 2.0},
    )

    ax_b = fig.add_subplot(outer[1, 0])
    panel_label(ax_b, "B", x=-0.11, y=1.04)
    ax_b.set_title("All six frozen rules expose the burden–risk trade-off", loc="left", pad=5)
    comp = inputs["comparators"].copy()
    comp["risk_pct"] = 100 * comp["false_activation_95_ucb"]
    comp["wells"] = comp["additional_wells_authorized"].astype(float)
    ax_b.set_yscale("symlog", linthresh=350, linscale=0.75)
    ax_b.axvline(7.5, color=CRITERION, linewidth=1.0, linestyle=(0, (3, 2)))
    labels = {
        "Always fallback": (3.0, 120.0, "Fixed", "left"),
        "Forced activation": (93.0, 32_000.0, "Forced", "right"),
        "Simple uncertainty": (72.0, 14_000.0, "Uncertainty", "right"),
        "Expected net benefit": (79.0, 25_000.0, "ENB", "right"),
        "Risk-only gate": (48.0, 9_000.0, "Risk-only", "left"),
        "Opal final gate": (12.0, 760.0, "Sparse candidate", "left"),
    }
    for _, row in comp.iterrows():
        is_sparse = str(row["method"]) == "Opal final gate"
        colour = WITHHELD if is_sparse else COMPARATOR
        face = colour if is_sparse else WHITE
        ax_b.scatter([row["risk_pct"]], [row["wells"]], s=55 if is_sparse else 38, facecolor=face, edgecolor=colour, linewidth=1.0, zorder=3)
        tx, ty, label, horizontal = labels[str(row["method"])]
        if str(row["method"]) == "Forced activation":
            ax_b.annotate(label, xy=(row["risk_pct"], row["wells"]), xytext=(104, 8_000), textcoords="data", ha="left", va="center", color=SECONDARY, arrowprops={"arrowstyle": "-", "lw": 0.5, "color": colour})
        elif str(row["method"]) == "Expected net benefit":
            ax_b.annotate(label, xy=(row["risk_pct"], row["wells"]), xytext=(104, 29_000), textcoords="data", ha="left", va="center", color=SECONDARY, arrowprops={"arrowstyle": "-", "lw": 0.5, "color": colour})
        else:
            ax_b.annotate(label, xy=(row["risk_pct"], row["wells"]), xytext=(tx, ty), textcoords="data", ha=horizontal, va="center", color=colour if is_sparse else SECONDARY, arrowprops={"arrowstyle": "-", "lw": 0.5, "color": colour})
    sparse_row = comp.loc[comp["method"].eq("Opal final gate")].iloc[0]
    enb_row = comp.loc[comp["method"].eq("Expected net benefit")].iloc[0]
    ax_b.annotate(
        "",
        xy=(61.5, float(enb_row["wells"])),
        xytext=(61.5, float(sparse_row["wells"])),
        arrowprops={"arrowstyle": "<->", "color": WITHHELD, "lw": 1.05},
    )
    ax_b.text(
        64.0,
        4_850,
        "18.2× burden\n21,630 vs 1,190 wells",
        color=WITHHELD,
        fontweight="bold",
        ha="left",
        va="center",
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.90, "pad": 1.1},
    )
    ax_b.set_xlim(-2, 115)
    ax_b.set_ylim(-120, 36_000)
    ax_b.set_xticks([0, 7.5, 25, 50, 75, 100], ["0", "7.5", "25", "50", "75", "100"])
    ax_b.set_yticks([0, 1_000, 10_000, 30_000], ["0", "1,000", "10,000", "30,000"])
    ax_b.set_xlabel("False-activation 95% upper bound (%)")
    ax_b.set_ylabel("Additional wells")
    clean_axis(ax_b, "y")

    ax_c = fig.add_subplot(outer[1, 1])
    panel_label(ax_c, "C", x=-0.16, y=1.04)
    ax_c.set_title("Archive constraints imply three decisions", loc="left", pad=5)
    final = inputs["lincs"]["final"]
    rows = [
        (2, "Cell Painting", 100 * 595 / 11_265, WITHHELD, "595 / 11,265 · withheld\nFDP UCB 37.97% > 35%"),
        (1, "LINCS–LJP", 100.0, AUTHORIZED, f"{final['selected_primary_episodes']} / 860 · broad\nFDP point 39.92% ≤ 45%"),
        (0, "CTRP", 0.0, FALLBACK, "0 / 254 · fallback\nmax frozen score 0.345 < 0.50"),
    ]
    for y, name, fraction, colour, detail in rows:
        ax_c.hlines(y, 0, 100, color=GRID, linewidth=1.3, zorder=1)
        ax_c.scatter([fraction], [y], s=66, color=colour, edgecolor=WHITE, linewidth=0.7, zorder=3)
        ax_c.text(min(98, max(3, fraction + 3)), y + 0.10, detail, color=colour, fontweight="bold", ha="right" if fraction > 92 else "left", va="bottom", linespacing=1.05)
    ax_c.set_xlim(-3, 103)
    ax_c.set_ylim(-0.55, 2.55)
    ax_c.set_yticks([2, 1, 0], ["Cell Painting", "LINCS–LJP", "CTRP"])
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Selected share of held-out archive (%)")
    clean_axis(ax_c, "x")
    provenance_tag(fig, "MEASURED ARCHIVE", PROVENANCE)

    sources = population_sources + [
        SOURCE / "main_fig2c_d_exemplar_selection.csv",
        SOURCE / "main_fig6d_cpg0012_comparators.csv",
        SOURCE / "lincs_partition_aggregates_publication.json",
        SOURCE / "extended_data_fig7b_score_headroom.csv",
    ]
    notes = {
        "A": "All 11,002 measured outcomes are represented. Hexagons encode 10,416 nonselected units; every selected measured unit is overlaid. The 263 technical failures are not assigned measured gains and are enumerated separately.",
        "B": "All six frozen comparators are shown. The symmetric-log burden axis retains the exact zero-well fallback without inventing a positive value.",
        "C": "Exact finite-frame selection fractions are aligned on one axis; archive-specific inferential criteria remain distinct.",
    }
    counts = {
        "cell_painting_measured": 11_002,
        "cell_painting_selected_measured": 586,
        "cell_painting_selected_total": 595,
        "cell_painting_selected_technical_failures": 9,
        "cell_painting_nonselected_measured": 10_416,
        "comparator_rules": 6,
        "lincs_final_selected": 860,
        "ctrp_selected": 0,
    }
    return fig, sources, notes, counts


def _pooled_channel_limits(manifest: pd.DataFrame) -> dict[int, tuple[float, float]]:
    limits: dict[int, tuple[float, float]] = {}
    for channel in range(1, 6):
        arrays: list[np.ndarray] = []
        for relative in manifest.loc[manifest["channel"].astype(int).eq(channel), "local_path"]:
            path = ROOT / str(relative)
            require(path.is_file(), f"Missing selected raw image: {path}")
            with Image.open(path) as image:
                arrays.append(np.asarray(image, dtype=np.float32).ravel())
        values = np.concatenate(arrays)
        lo, hi = np.percentile(values, [0.20, 99.80])
        require(float(hi) > float(lo), f"Channel W{channel} has degenerate limits")
        limits[channel] = (float(lo), float(hi))
    return limits


def _normalise_channel(array: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    lo, hi = limits
    scaled = np.clip((array.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    return np.power(scaled, 0.82)


def _raw_channel_path(manifest: pd.DataFrame, unit: str, role: str, channel: int) -> Path:
    rows = manifest.loc[
        manifest["unit_id"].eq(unit)
        & manifest["replicate_role"].eq(role)
        & manifest["channel"].astype(int).eq(channel)
        & manifest["site"].astype(int).eq(5)
    ]
    require(len(rows) == 1, f"Raw image binding is not unique: {unit} {role} W{channel}")
    path = ROOT / str(rows.iloc[0]["local_path"])
    require(path.is_file(), f"Missing selected raw file: {path}")
    return path


def _load_tinted_channels(manifest: pd.DataFrame, unit: str, role: str, limits: dict[int, tuple[float, float]]) -> tuple[dict[int, np.ndarray], np.ndarray]:
    tinted: dict[int, np.ndarray] = {}
    layers: list[np.ndarray] = []
    for channel, (_, colour) in CHANNELS.items():
        path = _raw_channel_path(manifest, unit, role, channel)
        with Image.open(path) as image:
            array = np.asarray(image, dtype=np.float32)
        norm = _normalise_channel(array, limits[channel])
        rgb = norm[..., None] * colour[None, None, :]
        tinted[channel] = rgb
        layers.append(rgb)
    composite = np.maximum.reduce(layers)
    return tinted, np.clip(composite, 0, 1)


def _render_structure(smiles: str, size: tuple[int, int] = (1500, 900)) -> np.ndarray:
    molecule = Chem.MolFromSmiles(smiles)
    require(molecule is not None, "Invalid frozen SMILES")
    options = Draw.MolDrawOptions()
    options.bondLineWidth = 2.9
    options.fixedBondLength = 48
    options.padding = 0.025
    image = np.asarray(Draw.MolToImage(molecule, size=size, options=options).convert("RGB"))
    ink_mask = np.any(image < 246, axis=2)
    if np.any(ink_mask):
        ys, xs = np.where(ink_mask)
        pad = 24
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(image.shape[0], int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(image.shape[1], int(xs.max()) + pad + 1)
        image = image[y0:y1, x0:x1]
    return image


def _draw_scale_bar(ax: plt.Axes, image_shape: tuple[int, int], micrometres: float) -> None:
    height, width = image_shape
    pixels = micrometres / 0.656
    x1 = width - 34
    x0 = x1 - pixels
    y = height - 36
    ax.plot([x0, x1], [y, y], color=WHITE, linewidth=2.1, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y - 11, f"{micrometres:g} µm", color=WHITE, ha="center", va="bottom", fontweight="bold")


def _draw_image_band(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    exemplar: pd.Series,
    manifest: pd.DataFrame,
    limits: dict[int, tuple[float, float]],
    panel: str,
) -> list[plt.Axes]:
    # Each exemplar uses a measurement row and a full-width five-channel row.
    # This gives every raw channel about twice the print area of the preceding
    # 2 x 3 thumbnail grid without removing either composite or the structure.
    grid = spec.subgridspec(2, 1, height_ratios=[1.06, 0.78], hspace=0.13)
    top_grid = grid[0, 0].subgridspec(1, 3, width_ratios=[1.78, 1.60, 1.60], wspace=0.055)
    channel_grid = grid[1, 0].subgridspec(1, 5, wspace=0.035)
    ax_structure = fig.add_subplot(top_grid[0, 0])
    ax_base = fig.add_subplot(top_grid[0, 1])
    ax_verifier = fig.add_subplot(top_grid[0, 2])
    channel_axes = [fig.add_subplot(channel_grid[0, col]) for col in range(5)]
    unit = str(exemplar["unit_id"])
    base_channels, base_composite = _load_tinted_channels(manifest, unit, "DECISION_TIME_BASE", limits)
    _, verifier_composite = _load_tinted_channels(manifest, unit, "HELDOUT_VERIFIER", limits)

    bounds = spec.get_position(fig)
    fig.text(bounds.x0 - 0.040, bounds.y1 + 0.030, panel, fontsize=10.2, fontweight="bold", ha="left", va="bottom")
    state = "POSITIVE" if str(exemplar.name) == "active POSITIVE" else "measured NULL"
    colour = POSITIVE if state == "POSITIVE" else TRUTH_NULL
    fig.text(
        bounds.x0,
        bounds.y1 + 0.030,
        f"{unit} · selected {state} · predicted {float(exemplar['predicted_gain']):+.3f} · realized {float(exemplar['gain']):+.3f}",
        fontsize=8.2,
        fontweight="bold",
        color=colour,
        ha="left",
        va="bottom",
    )

    ax_structure.imshow(_render_structure(str(exemplar["smiles"])), interpolation="lanczos")
    ax_structure.axis("off")
    ax_structure.set_title("Frozen structure", pad=3)

    for ax, image, title in [(ax_base, base_composite, "Decision-time base"), (ax_verifier, verifier_composite, "Held-out verifier")]:
        ax.imshow(image, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, pad=3)
        for spine in ax.spines.values():
            spine.set_color(GRID)
            spine.set_linewidth(0.65)
        _draw_scale_bar(ax, image.shape[:2], 50.0)

    height, width = next(iter(base_channels.values())).shape[:2]
    crop_size = min(680, height, width)
    y0 = (height - crop_size) // 2
    x0 = (width - crop_size) // 2
    for index, channel in enumerate(range(1, 6)):
        ax = channel_axes[index]
        crop = base_channels[channel][y0 : y0 + crop_size, x0 : x0 + crop_size]
        ax.imshow(crop, interpolation="lanczos")
        ax.set_title(CHANNELS[channel][0], pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(GRID)
            spine.set_linewidth(0.55)
    return [ax_structure, ax_base, ax_verifier, *channel_axes]


def build_fig2(inputs: dict[str, Any]) -> tuple[plt.Figure, list[Path], dict[str, str], dict[str, int | float | str]]:
    manifest = inputs["selected_manifest"].copy()
    require(set(manifest["site"].astype(int)) == {5}, "Image manifest is not restricted to site 5")
    require(len(manifest) == 40, "Image manifest no longer contains 40 site-5 raw files")
    limits = _pooled_channel_limits(manifest)
    exemplars = inputs["exemplars"].set_index("display_group")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    outer = fig.add_gridspec(
        3,
        1,
        left=0.045,
        right=0.985,
        bottom=0.075,
        top=0.925,
        height_ratios=[1.00, 1.00, 0.52],
        hspace=0.35,
    )
    _draw_image_band(fig, outer[0], exemplars.loc["active POSITIVE"], manifest, limits, "A")
    _draw_image_band(fig, outer[1], exemplars.loc["active measured NULL"], manifest, limits, "B")
    _contract_axes(fig, outer[2], inputs["contract"], "C")
    provenance_tag(fig, "MEASURED ARCHIVE", PROVENANCE)

    transform_path = SOURCE / "main_fig2_data_dense_channel_transform.json"
    transform_path.write_text(
        json.dumps(
            {
                "site": 5,
                "selection": "outcome-blind display QC inherited from the audited release",
                "channel_labels": {f"W{index}": label for index, (label, _) in CHANNELS.items()},
                "pooled_percentiles": [0.20, 99.80],
                "gamma": 0.82,
                "channel_limits": {f"W{index}": [limits[index][0], limits[index][1]] for index in range(1, 6)},
                "crop": "fixed centered 680 x 680 pixels for single-channel detail panels",
                "pixel_size_um": 0.656,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    sources: list[Path] = [
        SOURCE / "main_fig2c_d_exemplar_selection.csv",
        SOURCE / "main_fig2_selected_raw_asset_manifest.csv",
        SOURCE / "main_fig2_site_selection_scores.csv",
        SOURCE / "main_fig6c_cpg0012_final_contract.csv",
        SOURCE / "main_fig1_2_compound_smiles.csv",
        transform_path,
    ]
    sources.extend(ROOT / str(path) for path in manifest["local_path"])
    notes = {
        "A": "The frozen POSITIVE exemplar is shown with a readable chemical structure, site-5 decision-time and verifier composites, and all five decision-time channels. The salient circular object is retained from the archived raw verifier field and is not assigned a biological identity.",
        "B": "The frozen measured-NULL exemplar uses the same site, crop and pooled per-channel transformation. The image plate illustrates traceable measurements rather than population separation.",
        "C": "All four registered criteria remain on native scales; the false-discovery upper bound is the only binding failure.",
        "image_integrity": "All adjustments are global within channel. No local contrast adjustment, object deletion, stitching or outcome-based field selection is used.",
    }
    counts = {
        "displayed_compounds": 2,
        "raw_files_bound": 40,
        "channels_per_base_field": 5,
        "display_site": 5,
        "scale_bar_um": 50,
    }
    return fig, sources, notes, counts


def _repel_positions(values: np.ndarray, low: float, high: float, gap: float) -> np.ndarray:
    order = np.argsort(values)
    placed = values[order].astype(float).copy()
    for index in range(1, len(placed)):
        placed[index] = max(placed[index], placed[index - 1] + gap)
    overflow = placed[-1] - high
    if overflow > 0:
        placed -= overflow
    underflow = low - placed[0]
    if underflow > 0:
        placed += underflow
    result = np.empty_like(placed)
    result[order] = placed
    return result


def _draw_lincs_calibration(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, calibration: pd.DataFrame) -> None:
    grid = spec.subgridspec(3, 1, hspace=0.08)
    axes = [fig.add_subplot(grid[index, 0]) for index in range(3)]
    x = calibration["frozen_threshold_value"].to_numpy(dtype=float)
    selected_tau = -0.06
    series = [
        ("Activation", calibration["component_equal_activation_fraction"].to_numpy(float), (0, 1.04), AUTHORIZED),
        ("FDP point", calibration["fdp_point_estimate"].to_numpy(float), (0.35, 1.03), WITHHELD),
        ("Mean value", calibration["aggregate_value"].to_numpy(float), (-0.002, 0.040), POSITIVE),
    ]
    for index, (label, values, limits, colour) in enumerate(series):
        ax = axes[index]
        if index == 0:
            panel_label(ax, "A", x=-0.075, y=1.13)
            ax.set_title("The calibration path identifies a broad-acquisition candidate", loc="left", pad=5)
        ax.plot(x, values, color=colour, linewidth=1.0, marker="o", markersize=2.5)
        ax.axvline(selected_tau, color=INK, linewidth=0.9, linestyle=(0, (3, 2)))
        if label == "FDP point":
            ax.axhline(0.45, color=CRITERION, linewidth=0.9, linestyle=(0, (3, 2)))
        elif label == "Mean value":
            ax.axhline(0, color=GRID, linewidth=0.8)
        ax.set_ylim(*limits)
        ax.set_ylabel(label, labelpad=2)
        ax.set_xscale("symlog", linthresh=0.20, linscale=1.05, base=10)
        ax.set_xlim(-2.2, 2.2)
        ax.grid(axis="y", color=GRID, linewidth=0.42, alpha=0.8)
        ax.set_axisbelow(True)
        if index < 2:
            ax.tick_params(axis="x", labelbottom=False)
            ax.spines["bottom"].set_visible(False)
        else:
            ticks = [-2.0, -1.0, -0.2, -0.10, -0.06, 0.0, 0.10, 0.20, 1.0, 2.0]
            labels = ["−2", "−1", "−0.2", "−0.10", "−0.06", "0", "0.10", "0.20", "1", "2"]
            ax.set_xticks(ticks, labels)
            ax.set_xlabel("Frozen threshold τ (symlog scale; actual τ values shown)")
        clean_axis(ax)
    axes[0].annotate(
        "selected τ = −0.06",
        xy=(selected_tau, calibration.loc[np.isclose(calibration["frozen_threshold_value"], selected_tau, atol=1e-12, rtol=0), "component_equal_activation_fraction"].iloc[0]),
        xytext=(0.06, 0.76),
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.55},
        ha="left",
        va="center",
    )


def _draw_lincs_estimates(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, lincs: dict[str, Any]) -> None:
    grid = spec.subgridspec(2, 1, hspace=0.42)
    axes = [fig.add_subplot(grid[index, 0]) for index in range(2)]
    records = [lincs["certification"], lincs["final"]]
    labels = ["Certification", "FINAL"]
    y = np.array([1, 0])
    ax = axes[0]
    panel_label(ax, "B", x=-0.26, y=1.18)
    ax.set_title("Point rules pass despite broad intervals", loc="left", pad=5)
    points = np.array([record["fdp_point_estimate"] for record in records])
    upper = np.array([record["fdp_ucb_95_uncertainty_only"] for record in records])
    ax.hlines(y, points, upper, color=WITHHELD, linewidth=2.0)
    ax.scatter(points, y, s=42, color=AUTHORIZED, edgecolor=WHITE, linewidth=0.7, zorder=3)
    ax.scatter(upper, y, s=44, marker="D", facecolor=WHITE, edgecolor=WITHHELD, linewidth=1.0, zorder=3)
    ax.axvline(0.45, color=CRITERION, linewidth=0.9, linestyle=(0, (3, 2)))
    ax.set_xlim(0.30, 0.72)
    ax.set_yticks(y, labels)
    ax.set_xlabel("FDP point → uncertainty-only 95% UCB")
    clean_axis(ax, "x")

    ax = axes[1]
    points = np.array([record["value_mean"] for record in records])
    lower = np.array([record["value_lcb_95_uncertainty_only"] for record in records])
    ax.hlines(y, lower, points, color=WITHHELD, linewidth=2.0)
    ax.scatter(points, y, s=42, color=AUTHORIZED, edgecolor=WHITE, linewidth=0.7, zorder=3)
    ax.scatter(lower, y, s=44, marker="D", facecolor=WHITE, edgecolor=WITHHELD, linewidth=1.0, zorder=3)
    ax.axvline(0, color=CRITERION, linewidth=0.9, linestyle=(0, (3, 2)))
    ax.set_xlim(-1.08, 0.09)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Mean value and uncertainty-only 95% LCB")
    ax.annotate(
        "full-range Hoeffding penalty\nputs the LCB near −1.02",
        xy=(float(lower.mean()), 0.5),
        xytext=(-0.69, 0.50),
        color=SECONDARY,
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "-", "color": SECONDARY, "lw": 0.55},
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.90, "pad": 1.0},
    )
    clean_axis(ax, "x")


def _draw_ctrp_population(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    ctrp: pd.DataFrame,
    dose: pd.DataFrame,
    panel: str = "A",
) -> None:
    frame = ctrp.copy()
    frame["stratum"] = frame["truth_stratum_evaluation_only"].fillna("NULL")
    frame = frame.sort_values(["oracle_headroom", "family_id"], ascending=[False, True]).reset_index(drop=True)
    frame["opportunity_rank"] = np.arange(1, len(frame) + 1)
    grid = spec.subgridspec(2, 1, height_ratios=[1.0, 0.72], hspace=0.10)
    ax_headroom = fig.add_subplot(grid[0, 0])
    ax_score = fig.add_subplot(grid[1, 0], sharex=ax_headroom)
    panel_label(ax_headroom, panel, x=-0.045, y=1.05)
    ax_headroom.set_title("All seven POSITIVE families score zero; every nonzero score is NULL", loc="left", pad=5)
    styles = {
        "NULL": (TRUTH_NULL, "o", 13, WHITE),
        "AMBIGUOUS": (TRUTH_AMBIGUOUS, "^", 23, TRUTH_AMBIGUOUS),
        "POSITIVE": (POSITIVE, "o", 24, POSITIVE),
    }
    for stratum in ["NULL", "AMBIGUOUS", "POSITIVE"]:
        colour, marker, size, face = styles[stratum]
        subset = frame.loc[frame["stratum"].eq(stratum)]
        ax_headroom.scatter(subset["opportunity_rank"], subset["oracle_headroom"], s=size, marker=marker, facecolor=face, edgecolor=colour, linewidth=0.55, alpha=0.78, label=f"{stratum} (n={len(subset)})")
        ax_score.scatter(subset["opportunity_rank"], subset["score"], s=size, marker=marker, facecolor=face, edgecolor=colour, linewidth=0.55, alpha=0.78)
    ax_headroom.set_xlim(0, 255)
    ax_headroom.set_yscale("symlog", linthresh=0.005, linscale=0.85, base=10)
    ax_headroom.set_ylim(-0.001, 0.60)
    ax_headroom.set_yticks([0.00, 0.01, 0.10, 0.50], ["0", "0.01", "0.10", "0.50"])
    ax_headroom.set_ylabel(
        "Measured\nopportunity\n(symlog)",
        rotation=0,
        ha="right",
        va="center",
        labelpad=2,
        linespacing=0.92,
    )
    ax_headroom.yaxis.set_label_coords(-0.058, 0.50)
    ax_headroom.tick_params(axis="x", labelbottom=False)
    ax_headroom.legend(loc="upper right", ncol=3, handletextpad=0.35, columnspacing=0.9, borderaxespad=0.2)
    clean_axis(ax_headroom, "y")

    ax_score.axhline(0.5, color=CRITERION, linewidth=0.9, linestyle=(0, (3, 2)))
    ax_score.set_ylim(-0.025, 0.55)
    ax_score.set_yticks([0.0, 0.25, 0.5])
    ax_score.set_xticks([1, 64, 128, 192, 254])
    ax_score.set_xlabel("Family rank by measured opportunity")
    ax_score.set_ylabel("Frozen\nscore", rotation=0, ha="right", va="center", labelpad=2, linespacing=0.92)
    ax_score.yaxis.set_label_coords(-0.058, 0.48)
    ax_score.text(0.995, 0.12, "245 / 254 scores = 0", transform=ax_score.transAxes, ha="right", va="bottom", color=SECONDARY)
    ax_score.text(0.012, 0.13, "7 / 7 POSITIVE scores = 0", transform=ax_score.transAxes, ha="left", va="bottom", color=POSITIVE, fontweight="bold")
    ax_score.text(0.995, 0.88, "9 nonzero scores · all 9 NULL", transform=ax_score.transAxes, ha="right", va="top", color=TRUTH_NULL, fontweight="bold")
    clean_axis(ax_score, "y")


def _draw_ctrp_structures(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    structures: pd.DataFrame,
    panel: str = "B",
) -> None:
    grid = spec.subgridspec(1, 4, wspace=0.04)
    ordered = structures.sort_values("display_order")
    rendered: list[tuple[pd.Series, np.ndarray]] = []
    for _, row in ordered.iterrows():
        image = _render_structure(str(row["cpd_smiles"]), size=(1500, 760))
        max_width, max_height = 1_600, 700
        scale = min(max_width / image.shape[1], max_height / image.shape[0])
        target = (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale))))
        image = np.asarray(Image.fromarray(image).resize(target, Image.Resampling.LANCZOS))
        canvas = np.full((840, 1800, 3), 255, dtype=np.uint8)
        y_base = 780
        y0 = max(0, y_base - image.shape[0])
        x0 = max(0, (canvas.shape[1] - image.shape[1]) // 2)
        canvas[y0 : y0 + image.shape[0], x0 : x0 + image.shape[1]] = image
        rendered.append((row, canvas))
    for index, (row, image) in enumerate(rendered):
        ax = fig.add_subplot(grid[0, index])
        if index == 0:
            panel_label(ax, panel, x=-0.15, y=1.04)
        ax.imshow(image, interpolation="lanczos")
        ax.axis("off")
        compound = str(row["cpd_name"]).lower()
        ax.set_title(str(row["cpd_name"]).capitalize(), pad=2, color=COMPOUND_COLOURS[compound])


def _draw_ctrp_grid(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    dose: pd.DataFrame,
    panel: str = "C",
) -> None:
    row_order = dose[["row_order", "ccl_name"]].drop_duplicates().sort_values("row_order")
    col_order = dose[["display_order", "cpd_name"]].drop_duplicates().sort_values("display_order")
    grid = spec.subgridspec(7, 4, hspace=0.10, wspace=0.10)
    axes: list[plt.Axes] = []
    for r_index, row in row_order.reset_index(drop=True).iterrows():
        for c_index, col in col_order.reset_index(drop=True).iterrows():
            ax = fig.add_subplot(grid[r_index, c_index])
            axes.append(ax)
            if r_index == 0 and c_index == 0:
                panel_label(ax, panel, x=-0.18, y=1.20)
            frame = dose.loc[dose["ccl_name"].eq(row["ccl_name"]) & dose["cpd_name"].eq(col["cpd_name"])].sort_values("cpd_conc_umol")
            require(len(frame) in {8, 10, 15, 16}, "Unexpected CTRP concentration count")
            compound = str(col["cpd_name"]).lower()
            compound_colour = COMPOUND_COLOURS[compound]
            ax.plot(frame["cpd_conc_umol"], frame["cpd_avg_pv"], color=compound_colour, linewidth=0.75, alpha=0.80)
            ax.scatter(frame["cpd_conc_umol"], frame["cpd_avg_pv"], s=9, facecolor=WHITE, edgecolor=compound_colour, linewidth=0.55, zorder=3)
            ax.set_xscale("log")
            ax.set_xlim(3e-6, 95)
            ax.set_ylim(-0.06, 1.70)
            ax.set_yticks([0.0, 0.5, 1.0, 1.5])
            auc = float(frame["normalized_auc"].iloc[0])
            ax.text(
                0.03,
                0.94,
                f"AUC {auc:.2f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                color=SECONDARY,
                fontsize=7.0,
                bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.82, "pad": 0.7},
            )
            if r_index == 0:
                ax.set_title(str(col["cpd_name"]).capitalize(), pad=2, color=compound_colour)
            if c_index == 0:
                ax.set_yticks([0, 1.0, 1.5], ["0", "1.0", "1.5"])
                ax.text(-0.30, 0.50, str(row["ccl_name"]), transform=ax.transAxes, rotation=0, ha="right", va="center", clip_on=False)
            else:
                ax.tick_params(axis="y", labelleft=False)
            if r_index == 6:
                ax.set_xticks([1e-4, 1e-1, 10], [r"$10^{-4}$", r"$10^{-1}$", "10"])
            else:
                ax.tick_params(axis="x", labelbottom=False)
            ax.grid(axis="y", color=GRID, linewidth=0.32, alpha=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.spines["left"].set_linewidth(0.48)
            ax.spines["bottom"].set_linewidth(0.48)
    bounds = spec.get_position(fig)
    fig.text((bounds.x0 + bounds.x1) / 2, bounds.y0 - 0.035, "Compound concentration (µM, log scale)", ha="center", va="top", fontsize=7.4)


def _draw_lincs_design(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    calibration: pd.DataFrame,
    lincs: dict[str, Any],
) -> None:
    grid = spec.subgridspec(2, 1, height_ratios=[0.74, 1.42], hspace=0.48)
    ax_split = fig.add_subplot(grid[0, 0])
    panel_label(ax_split, "C", x=-0.16, y=1.14)
    ax_split.set_title("Component-disjoint splits reserve FINAL", loc="left", pad=5)
    component_split = lincs["design"]["component_split"]
    episode_split = lincs["design"]["episode_split"]
    roles = ["LEARN", "CALIBRATION", "CERTIFICATION", "FINAL"]
    colours = [COMPARATOR, WITHHELD, FALLBACK, AUTHORIZED]
    starts = np.cumsum([0] + [component_split[role] for role in roles[:-1]])
    abbreviations = {
        "LEARN": "Learn",
        "CALIBRATION": "Calib.",
        "CERTIFICATION": "Cert.",
        "FINAL": "FINAL",
    }
    for start, role, colour in zip(starts, roles, colours):
        width = component_split[role]
        ax_split.barh([0], [width], left=[start], height=0.48, color=colour, edgecolor=WHITE, linewidth=0.7)
        ax_split.text(start + width / 2, 0, f"{abbreviations[role]}\n{width} comp.\n{episode_split[role]:,} ep.", ha="center", va="center", color=WHITE if role != "CALIBRATION" else INK, fontweight="bold")
    ax_split.set_xlim(0, 105)
    ax_split.set_ylim(-0.45, 0.45)
    ax_split.set_xticks([0, 21, 42, 63, 84, 105])
    ax_split.set_xlabel("All 105 components")
    ax_split.set_yticks([])
    clean_axis(ax_split, "x")

    ax_matrix = fig.add_subplot(grid[1, 0])
    flags = [
        ("activated_component_pass", "Activated components"),
        ("activation_fraction_pass", "Activation fraction"),
        ("distribution_pass", "Distribution"),
        ("value_pass", "Mean value"),
        ("fdp_point_pass_le_0_45", "FDP point"),
        ("eligible_under_final_point_rule", "All point rules"),
    ]
    matrix = np.vstack([calibration[column].astype(bool).to_numpy(dtype=int) for column, _ in flags])
    cmap = mpl.colors.ListedColormap(["#E2E7E5", AUTHORIZED])
    ax_matrix.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=1, rasterized=True)
    ax_matrix.axvline(11, color=INK, linewidth=1.0)
    ax_matrix.set_xlim(-0.5, 28.5)
    tick_indices = [0, 4, 8, 11, 14, 20, 24, 28]
    tau_values = calibration.set_index("threshold_index_zero_based")["frozen_threshold_value"]
    tick_labels = [f"{float(tau_values.loc[index]):g}".replace("-", "−") for index in tick_indices]
    ax_matrix.set_xticks(tick_indices, tick_labels)
    ax_matrix.set_xlabel("Frozen threshold τ (columns remain in registered order; selected τ = −0.06)")
    ax_matrix.set_yticks(np.arange(len(flags)), [label for _, label in flags])
    ax_matrix.set_xticks(np.arange(-0.5, 29, 1), minor=True)
    ax_matrix.set_yticks(np.arange(-0.5, len(flags), 1), minor=True)
    ax_matrix.grid(which="minor", color=WHITE, linewidth=0.45)
    ax_matrix.tick_params(which="minor", bottom=False, left=False)
    ax_matrix.legend(
        handles=[
            Patch(facecolor=AUTHORIZED, edgecolor="none", label="pass"),
            Patch(facecolor="#E2E7E5", edgecolor="none", label="fail"),
        ],
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=2,
        handlelength=1.1,
        columnspacing=0.8,
        borderaxespad=0,
    )
    for side in ("top", "right"):
        ax_matrix.spines[side].set_visible(False)


def build_fig5(inputs: dict[str, Any]) -> tuple[plt.Figure, list[Path], dict[str, str], dict[str, int | float | str]]:
    calibration = inputs["calibration"].copy()
    lincs = inputs["lincs"]
    require(len(calibration) == 29, "LINCS candidate count changed")
    require(int(calibration["eligible_under_final_point_rule"].astype(bool).sum()) == 14, "LINCS eligible count changed")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    outer = fig.add_gridspec(
        2,
        1,
        left=0.095,
        right=0.985,
        bottom=0.090,
        top=0.925,
        height_ratios=[1.42, 1.06],
        hspace=0.37,
    )
    _draw_lincs_calibration(fig, outer[0], calibration)
    bottom = outer[1].subgridspec(1, 2, width_ratios=[0.88, 1.32], wspace=0.42)
    _draw_lincs_estimates(fig, bottom[0], lincs)
    _draw_lincs_design(fig, bottom[1], calibration, lincs)
    provenance_tag(fig, "MEASURED ARCHIVE", PROVENANCE)

    sources = [
        SOURCE / "lincs_calibration_candidates_publication.csv",
        SOURCE / "lincs_partition_aggregates_publication.json",
    ]
    notes = {
        "A": "All 29 calibration candidates are plotted against their actual frozen threshold values on an explicitly labelled symmetric-log threshold axis; τ = −0.06 is the selected candidate.",
        "B": "Certification and FINAL point estimates are paired with their reported uncertainty-only one-sided bounds. The complete four-unit registered range across 21 components produces the displayed Hoeffding value LCBs near −1.02; these bounds were not the separately authorized point-rule acceptance criterion.",
        "C": "The complete aggregate design is shown without inventing unavailable component identities. The pass matrix contains all five point-rule predicates and their conjunction for every candidate.",
    }
    counts = {
        "lincs_candidates": 29,
        "eligible_candidates": 14,
        "components": 105,
        "complete_episodes": 4_049,
        "learn_components": 42,
        "calibration_components": 21,
        "certification_components": 21,
        "final_components": 21,
        "final_selected_episodes": 860,
    }
    return fig, sources, notes, counts


def build_fig6(inputs: dict[str, Any]) -> tuple[plt.Figure, list[Path], dict[str, str], dict[str, int | float | str]]:
    ctrp = pd.read_csv(SOURCE / "main_fig6b_score_headroom.csv")
    dose = pd.read_csv(SOURCE / "main_fig6_ctrp_all_positive_dose_response.csv")
    structures = pd.read_csv(SOURCE / "extended_data_fig7a_frozen_compound_structures.csv")
    require(len(ctrp) == 254, "CTRP family count changed")
    require(len(dose) == 433 and dose.groupby(["family_id", "cpd_name"]).ngroups == 28, "CTRP dose grid changed")
    require(math.isclose(float(dose["cpd_avg_pv"].max()), 1.6148, abs_tol=5e-4), "CTRP maximum viability changed")
    require(len(structures) == 4, "CTRP structure panel changed")
    ctrp_strata = ctrp["truth_stratum_evaluation_only"].fillna("NULL")
    require(bool(ctrp.loc[ctrp_strata.eq("POSITIVE"), "score"].eq(0).all()), "A POSITIVE CTRP family acquired a nonzero frozen score")
    require(bool(ctrp_strata.loc[ctrp["score"].ne(0)].eq("NULL").all()), "A nonzero CTRP score no longer belongs exclusively to NULL")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    outer = fig.add_gridspec(
        3,
        1,
        left=0.175,
        right=0.985,
        bottom=0.085,
        top=0.925,
        height_ratios=[1.10, 0.82, 2.35],
        hspace=0.31,
    )
    _draw_ctrp_population(fig, outer[0], ctrp, dose, "A")
    _draw_ctrp_structures(fig, outer[1], structures, "B")
    _draw_ctrp_grid(fig, outer[2], dose, "C")
    provenance_tag(fig, "MEASURED ARCHIVE", PROVENANCE)

    sources = [
        SOURCE / "main_fig6b_score_headroom.csv",
        SOURCE / "main_fig6_ctrp_all_positive_dose_response.csv",
        SOURCE / "extended_data_fig7a_frozen_compound_structures.csv",
    ]
    notes = {
        "A": "All 254 locked CTRP families are shown on an explicitly labelled symmetric-log measured-opportunity scale. All seven POSITIVE families have frozen score zero, and all nine nonzero frozen scores belong to NULL families.",
        "B": "All four frozen structures are redrawn from staged SMILES with consistent RDKit settings, a shared baseline and compound identity colours carried into panel C.",
        "C": "All 433 archive-reported dose-level averages for the seven POSITIVE families and four frozen compounds are shown. Compound colour is consistent across all 28 curves; thin lines are visual guides, not fitted dose-response models.",
    }
    counts = {
        "ctrp_locked_families": 254,
        "ctrp_positive_families": 7,
        "ctrp_compounds": 4,
        "ctrp_curves": 28,
        "ctrp_dose_measurements": 433,
    }
    return fig, sources, notes, counts


def main() -> None:
    apply_style()
    inputs = _load_inputs()
    records: dict[str, Any] = {}
    for stem, builder in [
        ("fig1_archive_decisions", build_fig1),
        ("fig2_cell_painting", build_fig2),
        ("fig5_lincs_ljp", build_fig5),
        ("fig6_ctrp", build_fig6),
    ]:
        fig, sources, notes, counts = builder(inputs)
        records[stem] = export_figure(
            fig,
            root=ROOT,
            stem=stem,
            sources=sources,
            panel_notes=notes,
            data_counts=counts,
        )
    record_path = ROOT / "figures" / "data_dense_figures_1_2_5_6_build_record.json"
    record_path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"code": "DATA_DENSE_FIGURES_1_2_5_6_PASS", "record": str(record_path), "figures": sorted(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
