#!/usr/bin/env python3
"""Build the measured-archive figures in the six-figure SA system.

Figure 1 resolves the three archive decisions and makes the Cell Painting
measurement burden visible.  Figure 2 couples traceable Cell Painting images
to the exact predicted/realized gains and the four registered criteria.
Figure 6 exposes the LINCS--LJP broad-acquisition evidence and CTRP fallback,
ending with an enlarged measured pharmacological response.

All values are read from the release source bundle.  Assertions are part of
the build contract: a changed scientific value must stop the figure build.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image, ImageChops
from rdkit import Chem
from rdkit.Chem import Draw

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
    SECONDARY,
    SURFACE,
    WHITE,
    WIDTH_IN,
    WITHHELD,
    apply_style,
    card_axis,
    clean_axis,
    export_figure,
    panel_label,
    provenance_tag,
    sha256,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
ASSETS = ROOT / "figure_assets"

ROLE_ORDER = [
    "DECISION_TIME_BASE",
    "AUTHORIZED_INCREMENT_1",
    "AUTHORIZED_INCREMENT_2",
    "HELDOUT_VERIFIER",
]
ROLE_LABELS = ["Base X", "Added profile 1", "Added profile 2", "Verifier Y"]


def _assert_close(actual: float, expected: float, label: str, atol: float = 1e-12) -> None:
    if not np.isclose(float(actual), float(expected), rtol=0.0, atol=atol):
        raise ValueError(f"{label} changed: {actual!r} != {expected!r}")


def _crop_white(image: Image.Image, pad: int = 8) -> Image.Image:
    rgb = image.convert("RGB")
    background = Image.new("RGB", rgb.size, "white")
    difference = ImageChops.difference(rgb, background).convert("L")
    bbox = difference.getbbox()
    if bbox is None:
        return rgb
    left, upper, right, lower = bbox
    return rgb.crop(
        (
            max(0, left - pad),
            max(0, upper - pad),
            min(rgb.width, right + pad),
            min(rgb.height, lower + pad),
        )
    )


def _load_inputs() -> dict[str, Any]:
    comparators = pd.read_csv(SOURCE / "main_fig6d_cpg0012_comparators.csv")
    contract = pd.read_csv(SOURCE / "main_fig6c_cpg0012_final_contract.csv")
    exemplars = pd.read_csv(SOURCE / "main_fig2c_d_exemplar_selection.csv")
    roles = pd.read_csv(SOURCE / "main_fig2c_d_role_map.csv")
    selected_manifest = pd.read_csv(SOURCE / "main_fig2_selected_raw_asset_manifest.csv")
    site_scores = pd.read_csv(SOURCE / "main_fig2_site_selection_scores.csv")
    selected_transform = json.loads(
        (SOURCE / "main_fig2_selected_site_transform.json").read_text(encoding="utf-8")
    )
    calibration = pd.read_csv(SOURCE / "lincs_calibration_candidates_publication.csv")
    lincs = json.loads(
        (SOURCE / "lincs_partition_aggregates_publication.json").read_text(encoding="utf-8")
    )
    ctrp = pd.read_csv(SOURCE / "extended_data_fig7b_score_headroom.csv")
    dose_selection = pd.read_csv(
        SOURCE / "extended_data_fig7b_dose_response_exemplar_selection.csv"
    )
    dose = pd.read_csv(SOURCE / "extended_data_fig7b_ncih1563_measured_dose_response.csv")
    structures = pd.read_csv(SOURCE / "extended_data_fig7a_frozen_compound_structures.csv")

    expected_comparators = {
        "Always fallback": (0.000674, 0),
        "Forced activation": (1.0, 22530),
        "Simple uncertainty": (0.837426, 18442),
        "Expected net benefit": (0.971393, 21630),
        "Risk-only gate": (0.379356, 8748),
        "Opal final gate": (0.05177610588584915, 1190),
    }
    if len(comparators) != 6 or set(comparators["method"]) != set(expected_comparators):
        raise ValueError("Cell Painting comparator battery changed")
    comparator_index = comparators.set_index("method")
    for method, (risk, wells) in expected_comparators.items():
        row = comparator_index.loc[method]
        _assert_close(row["false_activation_95_ucb"], risk, f"{method} risk", 5e-7)
        if int(row["additional_wells_authorized"]) != wells:
            raise ValueError(f"{method} well burden changed")
    ratio = float(
        comparator_index.loc["Expected net benefit", "additional_wells_authorized"]
        / comparator_index.loc["Opal final gate", "additional_wells_authorized"]
    )
    _assert_close(ratio, 18.176470588235293, "ENB/Opal burden ratio")

    expected_contract = {
        "False activation": (0.04626094767572423, 0.05177610588584915, 0.075, "upper", "pass"),
        "False discovery": (0.346218487394958, 0.37966015430992994, 0.35, "upper", "not_met"),
        "Positive sensitivity": (0.05876951331496786, 0.05405366134043641, 0.05, "lower", "pass"),
        "Executed value": (0.0019481901985066693, 0.0012286124772420536, 0.0, "lower", "pass"),
    }
    contract_index = contract.set_index("metric")
    if set(contract_index.index) != set(expected_contract):
        raise ValueError("Cell Painting registered contract changed")
    for metric, (point, bound, criterion, direction, status) in expected_contract.items():
        row = contract_index.loc[metric]
        _assert_close(row["point_estimate"], point, f"{metric} point")
        _assert_close(row["one_sided_bound"], bound, f"{metric} bound")
        _assert_close(row["criterion"], criterion, f"{metric} criterion")
        if str(row["direction"]) != direction or str(row["status"]) != status:
            raise ValueError(f"{metric} direction/status changed")
    if int(contract_index.loc["False discovery", "denominator"]) != 595:
        raise ValueError("Cell Painting selected count changed")
    if int(contract_index.loc["False activation", "denominator"]) != 4453:
        raise ValueError("Cell Painting NULL denominator changed")
    if not np.isclose(595 / 11265, 0.0528184642698624):
        raise AssertionError("Cell Painting finite-frame share arithmetic failed")

    if len(exemplars) != 2 or set(exemplars["display_group"]) != {
        "active POSITIVE",
        "active measured NULL",
    }:
        raise ValueError("Cell Painting exemplar selection changed")
    exemplar_index = exemplars.set_index("unit_id")
    expected_exemplars = {
        "BRD-K62307953-001-02-2": (0.0662184501457271, 0.1031579021533471, 384),
        "BRD-K55252655-001-01-2": (0.0586408186863726, -0.0665896221481539, 197),
    }
    for unit, (predicted, realized, group_n) in expected_exemplars.items():
        row = exemplar_index.loc[unit]
        _assert_close(row["predicted_gain"], predicted, f"{unit} predicted gain")
        _assert_close(row["gain"], realized, f"{unit} realized gain")
        if int(row["group_n"]) != group_n:
            raise ValueError(f"{unit} exemplar group size changed")
    if len(roles) != 8 or roles.groupby("unit_id")["replicate_role"].nunique().ne(4).any():
        raise ValueError("Cell Painting role map changed")

    selected_sites = set(selected_manifest["site"].astype(int))
    composite_sites = {int(record["site"]) for record in selected_transform["composites"]}
    if selected_sites != {5} or composite_sites != {5}:
        raise ValueError(
            f"Common-site image contract changed: manifest={selected_sites}, composites={composite_sites}"
        )
    if len(selected_manifest) != 40:
        raise ValueError("Selected raw manifest must contain 8 roles x 5 channels")
    if selected_manifest.groupby(["unit_id", "replicate_role"])["channel"].nunique().ne(5).any():
        raise ValueError("Every selected role must contain W1--W5")
    selected_score_rows = site_scores.loc[site_scores["selected"].astype(bool)]
    if len(selected_score_rows) != 1 or int(selected_score_rows.iloc[0]["site"]) != 5:
        raise ValueError("Outcome-independent site selection no longer chooses site 5")
    if len(selected_transform["composites"]) != 8:
        raise ValueError("Selected composite transform must contain eight images")
    for record in selected_transform["composites"]:
        path = ROOT / str(record["output"])
        if not path.exists() or sha256(path) != str(record["sha256"]):
            raise ValueError(f"Selected composite binding failed: {path.name}")
    if selected_transform["rgb_assignment"] != {
        "R": "W3 RNA",
        "G": "W4 AGP",
        "B": "W1 DNA",
    }:
        raise ValueError("Cell Painting RGB channel mapping changed")
    _assert_close(selected_transform["nominal_pixel_size_um"], 0.656, "pixel size")
    _assert_close(
        selected_transform["nominal_50_um_scale_bar_pixels"],
        76.21951219512195,
        "50 micrometre scale bar",
    )

    design = lincs["design"]
    if design["complete_episodes"] != 4049 or design["components"] != 105:
        raise ValueError("LINCS--LJP design counts changed")
    if design["component_split"] != {
        "LEARN": 42,
        "CALIBRATION": 21,
        "CERTIFICATION": 21,
        "FINAL": 21,
    }:
        raise ValueError("LINCS--LJP component split changed")
    if len(calibration) != 29 or set(calibration["threshold_index_zero_based"]) != set(range(29)):
        raise ValueError("LINCS--LJP calibration candidates changed")
    selected = lincs["calibration_reconstitution"]["selected"]
    if selected["threshold_index_zero_based"] != 11:
        raise ValueError("LINCS--LJP selected threshold index changed")
    _assert_close(selected["threshold"], -0.06, "LINCS selected threshold")
    _assert_close(selected["component_equal_activation_fraction"], 0.9407096171802054, "LINCS calibration activation")
    _assert_close(selected["fdp_point_estimate"], 0.4266581771190066, "LINCS calibration FDP")
    _assert_close(selected["aggregate_value"], 0.037037097215745766, "LINCS calibration value")
    certification = lincs["certification"]
    final = lincs["final"]
    expected_lincs = {
        "certification": (790, 0.3554799697656841, 0.6198820346824694, 0.04358055513178289, -1.0247037433142263),
        "final": (860, 0.3991737098879956, 0.6611058311227886, 0.042949006074458625, -1.0253352923715506),
    }
    for name, record in (("certification", certification), ("final", final)):
        count, fdp, fdp_ucb, value, value_lcb = expected_lincs[name]
        if int(record["selected_primary_episodes"]) != count:
            raise ValueError(f"LINCS {name} selected count changed")
        _assert_close(record["component_equal_activation_fraction"], 1.0, f"LINCS {name} activation")
        _assert_close(record["fdp_point_estimate"], fdp, f"LINCS {name} FDP")
        _assert_close(record["fdp_ucb_95_uncertainty_only"], fdp_ucb, f"LINCS {name} FDP UCB")
        _assert_close(record["value_mean"], value, f"LINCS {name} value")
        _assert_close(record["value_lcb_95_uncertainty_only"], value_lcb, f"LINCS {name} value LCB")
        if not record["fdp_point_pass"] or not record["value_mean_pass"]:
            raise ValueError(f"LINCS {name} point-rule result changed")

    ctrp["stratum"] = ctrp["truth_stratum_evaluation_only"].fillna("NULL")
    if len(ctrp) != 254 or ctrp["active"].astype(bool).any() or not ctrp["fallback"].astype(bool).all():
        raise ValueError("CTRP fallback result changed")
    if ctrp["stratum"].value_counts().to_dict() != {"NULL": 244, "POSITIVE": 7, "AMBIGUOUS": 3}:
        raise ValueError("CTRP evaluation strata changed")
    _assert_close(ctrp["score"].max(), 0.3454241963716524, "CTRP maximum score")
    if int((ctrp["score"] > 0).sum()) != 9:
        raise ValueError("CTRP nonzero score count changed")

    selected_families = dose_selection.loc[dose_selection["selected"].astype(bool)]
    if len(selected_families) != 1 or int(selected_families.iloc[0]["family_id"]) != 155421:
        raise ValueError("CTRP dose-response exemplar changed")
    if len(dose) != 64 or set(dose["cpd_name"]) != {
        "paclitaxel",
        "doxorubicin",
        "bortezomib",
        "vorinostat",
    }:
        raise ValueError("CTRP NCIH1563 dose-response source changed")
    if dose.groupby("cpd_name").size().ne(16).any():
        raise ValueError("Each NCIH1563 compound must contain 16 measured concentrations")
    doxorubicin = dose.loc[dose["cpd_name"].eq("doxorubicin")]
    _assert_close(doxorubicin["normalized_auc"].iloc[0], 0.69323, "Doxorubicin normalized AUC")
    if len(structures) != 4 or "doxorubicin" not in set(structures["cpd_name"]):
        raise ValueError("Frozen CTRP structures changed")

    return {
        "comparators": comparators,
        "contract": contract,
        "exemplars": exemplars,
        "roles": roles,
        "selected_manifest": selected_manifest,
        "site_scores": site_scores,
        "selected_transform": selected_transform,
        "calibration": calibration,
        "lincs": lincs,
        "ctrp": ctrp,
        "dose_selection": dose_selection,
        "dose": dose,
        "structures": structures,
    }


def _draw_fig1_burden(main_ax: plt.Axes, zero_ax: plt.Axes, comparators: pd.DataFrame) -> None:
    panel_label(main_ax, "A", x=-0.075, y=1.03)
    main_ax.set_title(
        "Among rules assigning follow-up wells, only the sparse candidate meets the risk limit",
        loc="left",
        pad=5,
    )
    positive = comparators.loc[comparators["additional_wells_authorized"] > 0].copy()
    positive["risk_pct"] = 100 * positive["false_activation_95_ucb"]
    main_ax.set_yscale("log")
    main_ax.set_xlim(-2.5, 104.0)
    main_ax.set_ylim(850, 36500)
    main_ax.axvline(7.5, color=CRITERION, linewidth=1.15, linestyle=(0, (3, 2)), zorder=1)
    main_ax.text(8.5, 31500, "7.5% registered limit", color=CRITERION, ha="left", va="top")
    main_ax.scatter(
        positive.loc[~positive["method"].eq("Opal final gate"), "risk_pct"],
        positive.loc[~positive["method"].eq("Opal final gate"), "additional_wells_authorized"],
        s=48,
        facecolor=WHITE,
        edgecolor=COMPARATOR,
        linewidth=1.15,
        zorder=3,
    )
    opal = positive.loc[positive["method"].eq("Opal final gate")].iloc[0]
    main_ax.scatter(
        [opal["risk_pct"]],
        [opal["additional_wells_authorized"]],
        s=72,
        color=WITHHELD,
        edgecolor=WHITE,
        linewidth=0.75,
        zorder=5,
    )
    label_specs = {
        "Opal final gate": (7, -4, "OPAL sparse"),
        "Risk-only gate": (5, 3, "Risk-only"),
        "Simple uncertainty": (-8, -11, "Uncertainty"),
        "Expected net benefit": (-12, 10, "ENB"),
        "Forced activation": (-2, 20, "Forced"),
    }
    for _, row in positive.iterrows():
        dx, dy, label = label_specs[str(row["method"])]
        color = WITHHELD if row["method"] == "Opal final gate" else SECONDARY
        main_ax.annotate(
            f"{label}\n{int(row['additional_wells_authorized']):,} wells",
            xy=(row["risk_pct"], row["additional_wells_authorized"]),
            xytext=(dx, dy),
            textcoords="offset points",
            color=color,
            fontweight="bold" if row["method"] == "Opal final gate" else "normal",
            ha="left" if dx >= 0 else "right",
            va="center",
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.55},
        )
    enb = positive.loc[positive["method"].eq("Expected net benefit")].iloc[0]
    y0 = float(opal["additional_wells_authorized"])
    y1 = float(enb["additional_wells_authorized"])
    main_ax.annotate(
        "",
        xy=(21.5, y1),
        xytext=(21.5, y0),
        arrowprops={"arrowstyle": "<->", "color": INK, "linewidth": 0.9},
    )
    main_ax.text(
        23.0,
        math.sqrt(y0 * y1),
        "18.2-fold\nburden difference",
        ha="left",
        va="center",
        fontweight="bold",
    )
    main_ax.set_ylabel("Additional follow-up wells (log scale)")
    main_ax.set_yticks([1000, 3000, 10000, 30000], ["1,000", "3,000", "10,000", "30,000"])
    main_ax.tick_params(axis="x", labelbottom=False, bottom=False)
    main_ax.spines["bottom"].set_visible(False)
    clean_axis(main_ax, "y")

    fallback = comparators.loc[comparators["method"].eq("Always fallback")].iloc[0]
    zero_ax.set_xlim(main_ax.get_xlim())
    zero_ax.set_ylim(0, 1)
    zero_ax.axhspan(0, 1, color=PANEL, zorder=0)
    zero_ax.scatter(
        [100 * fallback["false_activation_95_ucb"]],
        [0.5],
        marker="s",
        s=35,
        facecolor=WHITE,
        edgecolor=COMPARATOR,
        linewidth=1.0,
        zorder=3,
    )
    zero_ax.text(
        2.2,
        0.5,
        "Fixed fallback · 0 additional wells (separate zero-burden lane)",
        ha="left",
        va="center",
        color=SECONDARY,
    )
    zero_ax.set_yticks([])
    zero_ax.set_xticks([0, 25, 50, 75, 100])
    zero_ax.set_xlabel("False-activation 95% upper bound (%)")
    for side in ("left", "right", "top"):
        zero_ax.spines[side].set_visible(False)
    zero_ax.spines["bottom"].set_color(INK)


def _draw_fig1_archive_states(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    lincs: dict[str, Any],
    ctrp: pd.DataFrame,
) -> None:
    grid = spec.subgridspec(1, 2, width_ratios=[1.38, 1.0], wspace=0.10)
    ax = fig.add_subplot(grid[0, 0])
    notes = fig.add_subplot(grid[0, 1], sharey=ax)
    panel_label(ax, "B", x=-0.105, y=1.06)
    ax.set_title("Three measured archives resolve to three operating states", loc="left", pad=5)
    rows = [
        (2, "Cell Painting\n595 / 11,265", 100 * 595 / 11265, WITHHELD),
        (1, "LINCS–LJP\n860 / 860", 100.0, AUTHORIZED),
        (0, "CTRP\n0 / 254", 0.0, FALLBACK),
    ]
    for y, label, percentage, color in rows:
        ax.hlines(y, 0, 100, color=GRID, linewidth=2.0, zorder=1)
        ax.hlines(y, 0, percentage, color=color, linewidth=3.1, zorder=2)
        ax.scatter([percentage], [y], s=72, color=color, edgecolor=WHITE, linewidth=0.8, zorder=4)
        ax.text(
            min(97, percentage + 2.2),
            y + 0.17,
            f"{percentage:.2f}%" if percentage not in {0.0, 100.0} else f"{percentage:.0f}%",
            color=color,
            fontweight="bold",
            ha="right" if percentage == 100 else "left",
            va="bottom",
        )
    ax.set_xlim(-2.5, 103.0)
    ax.set_ylim(-0.55, 2.55)
    ax.set_yticks([2, 1, 0], [row[1] for row in rows])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Selected share of the held-out archive (%)")
    clean_axis(ax, "x")

    final = lincs["final"]
    notes.set_xlim(0, 1)
    notes.set_ylim(ax.get_ylim())
    notes.axis("off")
    evidence = [
        (2, "WITHHELD", "FDP UCB 37.97% > 35%", WITHHELD),
        (
            1,
            "BROAD ACQUISITION",
            f"FDP point {100 * final['fdp_point_estimate']:.2f}% ≤ 45%\nvalue mean {final['value_mean']:.5f} > 0",
            AUTHORIZED,
        ),
        (0, "FALLBACK", f"max frozen score {ctrp['score'].max():.3f} < 0.50", FALLBACK),
    ]
    for y, state, detail, color in evidence:
        notes.text(0.02, y + 0.14, state, color=color, fontweight="bold", ha="left", va="center")
        notes.text(0.02, y - 0.12, detail, color=SECONDARY, ha="left", va="center", linespacing=1.1)


def build_fig1(data: dict[str, Any]) -> tuple[plt.Figure, list[Path], dict[str, str], dict[str, int | float | str]]:
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    outer = fig.add_gridspec(
        2,
        1,
        left=0.105,
        right=0.975,
        bottom=0.090,
        top=0.935,
        height_ratios=[1.38, 0.82],
        hspace=0.44,
    )
    agrid = outer[0].subgridspec(2, 1, height_ratios=[7.8, 1.0], hspace=0.02)
    axa = fig.add_subplot(agrid[0, 0])
    axa0 = fig.add_subplot(agrid[1, 0], sharex=axa)
    _draw_fig1_burden(axa, axa0, data["comparators"])
    _draw_fig1_archive_states(fig, outer[1], data["lincs"], data["ctrp"])
    provenance_tag(fig, "MEASURED ARCHIVES", AUTHORIZED)
    sources = [
        SOURCE / "main_fig6d_cpg0012_comparators.csv",
        SOURCE / "main_fig6c_cpg0012_final_contract.csv",
        SOURCE / "lincs_partition_aggregates_publication.json",
        SOURCE / "extended_data_fig7b_score_headroom.csv",
    ]
    notes = {
        "A": "All six held-out Cell Painting rules are retained. The five positive-burden rules use a log axis; the exact zero-burden fallback occupies a separate lane and is not assigned a pseudo-log position.",
        "B": "Archive shares are exact finite-frame counts without common binomial intervals; archive-specific binding evidence is stated directly.",
    }
    counts = {
        "cell_painting_total": 11265,
        "cell_painting_selected": 595,
        "lincs_final_total": 860,
        "lincs_final_selected": 860,
        "ctrp_total": 254,
        "ctrp_selected": 0,
        "burden_ratio_enb_to_sparse": 18.176470588235293,
    }
    return fig, sources, notes, counts


def _structure_path(unit_id: str) -> Path:
    path = ASSETS / "compound_structures_reference" / f"{unit_id}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _composite_path(unit_id: str, role: str) -> Path:
    path = ASSETS / "cell_painting_selected_reference" / f"{unit_id}__{role}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _draw_scale_bar(ax: plt.Axes, pixels: float) -> None:
    extent = 519.0
    x1 = extent - 18
    x0 = x1 - pixels
    y = extent - 23
    ax.plot([x0, x1], [y, y], color=WHITE, linewidth=2.2, solid_capstyle="butt")
    ax.text(
        (x0 + x1) / 2,
        y - 12,
        "50 µm",
        color=WHITE,
        fontweight="bold",
        ha="center",
        va="bottom",
        path_effects=[path_effects.withStroke(linewidth=1.1, foreground=INK)],
    )


def _draw_exemplar_row(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    row: pd.Series,
    panel: str,
    title: str,
    scale_pixels: float,
) -> list[plt.Axes]:
    grid = spec.subgridspec(
        1,
        6,
        width_ratios=[1.25, 1.0, 1.0, 1.0, 1.0, 1.52],
        wspace=0.055,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(6)]
    structure_ax = axes[0]
    image_axes = axes[1:5]
    gain_ax = axes[5]
    bounds = spec.get_position(fig)
    fig.text(
        max(0.012, bounds.x0 - 0.035),
        bounds.y1 + 0.026,
        panel,
        fontsize=10.2,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    fig.text(
        bounds.x0,
        bounds.y1 + 0.026,
        title,
        fontsize=8.2,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    structure_ax.axis("off")
    unit = str(row["unit_id"])
    with Image.open(_structure_path(unit)) as image:
        structure = _crop_white(image, pad=8)
    structure_ax.imshow(np.asarray(structure), interpolation="lanczos")
    structure_ax.text(
        0.5,
        -0.07,
        unit.replace("-001-", "-001-\n"),
        transform=structure_ax.transAxes,
        ha="center",
        va="top",
        color=SECONDARY,
        linespacing=1.0,
    )

    for index, (ax, role, label) in enumerate(zip(image_axes, ROLE_ORDER, ROLE_LABELS)):
        with Image.open(_composite_path(unit, role)) as image:
            composite = image.convert("RGB")
        ax.imshow(np.asarray(composite), interpolation="lanczos")
        ax.set_title(label, pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(GRID)
            spine.set_linewidth(0.65)
        if index == 0:
            _draw_scale_bar(ax, scale_pixels)

    predicted = float(row["predicted_gain"])
    realized = float(row["gain"])
    realized_color = POSITIVE if realized > 0 else NEGATIVE
    gain_ax.axvline(0, color=GRID, linewidth=1.0, zorder=0)
    gain_ax.plot([predicted, realized], [1, 0], color=COMPARATOR, linewidth=1.1, zorder=1)
    gain_ax.scatter([predicted], [1], marker="x", s=56, color=INK, linewidth=1.25, zorder=3)
    gain_ax.scatter([realized], [0], marker="o", s=58, color=realized_color, edgecolor=WHITE, linewidth=0.7, zorder=3)
    gain_ax.text(predicted, 1.20, f"{predicted:+.3f}", ha="center", va="bottom", color=INK, fontweight="bold")
    gain_ax.text(realized, 0.20, f"{realized:+.3f}", ha="center", va="bottom", color=realized_color, fontweight="bold")
    gain_ax.set_xlim(-0.085, 0.12)
    gain_ax.set_ylim(-0.42, 1.43)
    gain_ax.set_yticks([])
    gain_ax.set_xticks([-0.08, 0, 0.08], ["−0.08", "0", "+0.08"])
    gain_ax.set_xlabel("Net gain (cost = 0.02)")
    gain_ax.set_title("× predicted · ● realized", pad=3)
    clean_axis(gain_ax, "x")
    return axes


def _format_contract_value(metric: str, value: float) -> str:
    if metric == "Executed value":
        return f"{1000 * value:.3f}"
    return f"{100 * value:.2f}%"


def _draw_contract_tracks(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, contract: pd.DataFrame) -> list[plt.Axes]:
    grid = spec.subgridspec(2, 4, height_ratios=[0.78, 1.0], hspace=0.42, wspace=0.58)
    header = fig.add_subplot(grid[0, :])
    header.axis("off")
    panel_label(header, "C", x=-0.075, y=0.82)
    header.text(
        0.0,
        0.82,
        "FDP uncertainty is the only binding criterion",
        fontsize=8.2,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    header.text(
        0.0,
        0.15,
        "filled = point · open diamond = bound · red line = criterion",
        ha="left",
        va="bottom",
        color=SECONDARY,
    )
    axes = [fig.add_subplot(grid[1, index]) for index in range(4)]
    specifications = [
        ("False activation", "False activation", (0.0, 0.085), [0.0, 0.04, 0.075], ["0", "4", "7.5"]),
        ("False discovery", "False discovery", (0.30, 0.40), [0.30, 0.35, 0.40], ["30", "35", "40"]),
        ("Positive sensitivity", "Sensitivity", (0.045, 0.062), [0.05, 0.055, 0.06], ["5.0", "5.5", "6.0"]),
        ("Executed value", "Executed value (×10⁻³)", (0.0, 0.0022), [0.0, 0.001, 0.002], ["0", "1", "2"]),
    ]
    index = contract.set_index("metric")
    for ax, (metric, display_metric, xlim, ticks, ticklabels) in zip(axes, specifications):
        row = index.loc[metric]
        point = float(row["point_estimate"])
        bound = float(row["one_sided_bound"])
        criterion = float(row["criterion"])
        status = str(row["status"])
        ax.hlines(0, xlim[0], xlim[1], color=GRID, linewidth=1.5)
        ax.plot([point, bound], [0, 0], color=WITHHELD, linewidth=2.0, zorder=2)
        ax.scatter([point], [0], s=45, color=WITHHELD, edgecolor=WHITE, linewidth=0.6, zorder=4)
        ax.scatter([bound], [0], s=48, marker="D", facecolor=WHITE, edgecolor=WITHHELD, linewidth=1.1, zorder=4)
        ax.axvline(criterion, color=CRITERION, linewidth=1.05, linestyle=(0, (3, 2)), zorder=1)
        comparison = "≤" if row["direction"] == "upper" else ">"
        relation = comparison if status == "pass" else ">"
        title_color = WITHHELD if status != "pass" else INK
        ax.set_title(
            f"{display_metric}\n{_format_contract_value(metric, bound)} {relation} {_format_contract_value(metric, criterion)}",
            color=title_color,
            fontfamily="DejaVu Sans" if metric == "Executed value" else None,
            loc="right" if metric == "Executed value" else "center",
            pad=7,
        )
        ax.annotate(
            f"point {_format_contract_value(metric, point)}",
            xy=(point, 0),
            xytext=(0, -17),
            textcoords="offset points",
            ha="right" if metric == "Executed value" else "center",
            va="top",
            color=SECONDARY,
        )
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.24, 0.24)
        ax.set_yticks([])
        ax.set_xticks(ticks, ticklabels)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(INK)
        ax.grid(axis="x", color=GRID, linewidth=0.45, alpha=0.7)
        ax.set_axisbelow(True)
    return axes


def build_fig2(data: dict[str, Any]) -> tuple[plt.Figure, list[Path], dict[str, str], dict[str, int | float | str]]:
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    outer = fig.add_gridspec(
        3,
        1,
        left=0.065,
        right=0.985,
        bottom=0.090,
        top=0.900,
        height_ratios=[0.91, 0.91, 1.08],
        hspace=0.48,
    )
    exemplars = data["exemplars"].set_index("display_group")
    scale_pixels = float(data["selected_transform"]["nominal_50_um_scale_bar_pixels"])
    row_a_axes = _draw_exemplar_row(
        fig,
        outer[0],
        exemplars.loc["active POSITIVE"],
        "A",
        "Correct activation: realized gain is positive",
        scale_pixels,
    )
    _draw_exemplar_row(
        fig,
        outer[1],
        exemplars.loc["active measured NULL"],
        "B",
        "False activation: realized gain is negative",
        scale_pixels,
    )
    _draw_contract_tracks(fig, outer[2], data["contract"])
    row_a_axes[1].text(
        0.0,
        -0.13,
        "RGB: RNA / AGP / DNA",
        transform=row_a_axes[1].transAxes,
        ha="left",
        va="top",
        color=SECONDARY,
    )
    provenance_tag(fig, "MEASURED ARCHIVE", AUTHORIZED)

    image_sources = [
        _structure_path(str(unit))
        for unit in data["exemplars"]["unit_id"]
    ] + [
        _composite_path(str(unit), role)
        for unit in data["exemplars"]["unit_id"]
        for role in ROLE_ORDER
    ]
    sources = [
        SOURCE / "main_fig6c_cpg0012_final_contract.csv",
        SOURCE / "main_fig2c_d_exemplar_selection.csv",
        SOURCE / "main_fig2c_d_role_map.csv",
        SOURCE / "main_fig2_selected_raw_asset_manifest.csv",
        SOURCE / "main_fig2_site_selection_scores.csv",
        SOURCE / "main_fig2_selected_site_transform.json",
        *image_sources,
    ]
    notes = {
        "A": "The POSITIVE exemplar is the active unit nearest the exact active-POSITIVE gain median. The signed strip compares the frozen decision-time predicted net gain with the measured realized net gain.",
        "B": "The measured-NULL exemplar is selected by the same median rule. RGB intensity is not used as a quantitative surrogate for the morphology-profile endpoint.",
        "C": "The four registered metrics retain separate native scales. The false-discovery upper bound is the sole criterion that is not met.",
        "image_integrity": "All eight images use common site 5, selected post-lock by an outcome-independent pixel-artifact rule; a fixed centered 520 x 520 crop, one pooled W3/W4/W1 transform, gamma 0.8 and a calibrated 50 micrometre bar are applied globally.",
    }
    counts = {
        "displayed_compounds": 2,
        "displayed_roles_per_compound": 4,
        "selected_site": 5,
        "raw_channels_manifested": 40,
        "positive_group_n": 384,
        "measured_null_group_n": 197,
        "registered_criteria": 4,
        "criteria_met": 3,
    }
    return fig, sources, notes, counts


def _draw_lincs_calibration(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, calibration: pd.DataFrame) -> list[plt.Axes]:
    grid = spec.subgridspec(3, 1, hspace=0.09)
    axes = [fig.add_subplot(grid[index, 0]) for index in range(3)]
    panel_label(axes[0], "A", x=-0.18, y=1.16)
    axes[0].set_title("Calibration spans acquisition regimes", loc="left", pad=5)
    x = calibration["threshold_index_zero_based"].to_numpy(dtype=float)
    selected_index = 11
    definitions = [
        ("component_equal_activation_fraction", "Activation", (0.0, 1.05), [0, 0.5, 1.0]),
        ("fdp_point_estimate", "FDP point", (0.38, 1.04), [0.45, 0.7, 1.0]),
        ("aggregate_value", "Mean value", (-0.002, 0.041), [0, 0.02, 0.04]),
    ]
    for position, (ax, (column, ylabel, ylim, yticks)) in enumerate(zip(axes, definitions)):
        y = calibration[column].to_numpy(dtype=float)
        ax.plot(x, y, color=AUTHORIZED, linewidth=1.15, marker="o", markersize=2.8, zorder=2)
        ax.axvline(selected_index, color=WITHHELD, linewidth=1.0, linestyle=(0, (3, 2)), zorder=1)
        selected_y = float(calibration.loc[calibration["threshold_index_zero_based"].eq(selected_index), column].iloc[0])
        ax.scatter([selected_index], [selected_y], marker="*", s=70, color=WITHHELD, edgecolor=WHITE, linewidth=0.6, zorder=4)
        if column == "fdp_point_estimate":
            ax.axhline(0.45, color=CRITERION, linewidth=0.95, linestyle=(0, (3, 2)))
        if column == "aggregate_value":
            ax.axhline(0, color=GRID, linewidth=0.8)
        ax.set_xlim(-0.5, 28.5)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, labelpad=2)
        ax.grid(axis="y", color=GRID, linewidth=0.42, alpha=0.75)
        ax.set_axisbelow(True)
        if position < 2:
            ax.tick_params(axis="x", labelbottom=False, bottom=False)
            ax.spines["bottom"].set_visible(False)
        else:
            ticks = [0, 11, 17, 28]
            lookup = calibration.set_index("threshold_index_zero_based")["frozen_threshold_value"]
            ax.set_xticks(ticks, [f"{lookup.loc[tick]:g}" for tick in ticks])
            ax.set_xlabel("Calibration threshold τ")
    axes[0].annotate(
        "selected τ = −0.06\n94.1% activation",
        xy=(11, float(calibration.loc[calibration["threshold_index_zero_based"].eq(11), "component_equal_activation_fraction"].iloc[0])),
        xytext=(8, -24),
        textcoords="offset points",
        color=WITHHELD,
        fontweight="bold",
        ha="left",
        va="top",
        arrowprops={"arrowstyle": "-", "color": WITHHELD, "linewidth": 0.55},
    )
    return axes


def _draw_lincs_estimates(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, lincs: dict[str, Any]) -> list[plt.Axes]:
    grid = spec.subgridspec(2, 1, height_ratios=[0.86, 1.14], hspace=0.62)
    fdp_ax = fig.add_subplot(grid[0, 0])
    value_ax = fig.add_subplot(grid[1, 0])
    panel_label(fdp_ax, "B", x=-0.19, y=1.17)
    fdp_ax.set_title("Point rules pass; uncertainty is broad", loc="left", pad=5)
    labels = ["Certification 790/790", "Final 860/860"]
    records = [lincs["certification"], lincs["final"]]
    y = np.array([1, 0])
    points = np.array([record["fdp_point_estimate"] for record in records])
    ucbs = np.array([record["fdp_ucb_95_uncertainty_only"] for record in records])
    for yi, point, ucb in zip(y, points, ucbs):
        fdp_ax.plot([point, ucb], [yi, yi], color=COMPARATOR, linewidth=1.8)
        fdp_ax.scatter([point], [yi], s=48, color=AUTHORIZED, edgecolor=WHITE, linewidth=0.6, zorder=3)
        fdp_ax.scatter([ucb], [yi], s=48, marker="D", facecolor=WHITE, edgecolor=AUTHORIZED, linewidth=1.05, zorder=3)
        fdp_ax.text(point, yi - 0.23, f"{point:.3f}", ha="center", va="top", color=AUTHORIZED, fontweight="bold")
        fdp_ax.text(ucb, yi + 0.20, f"UCB {ucb:.3f}", ha="center", va="bottom", color=SECONDARY)
    fdp_ax.axvline(0.45, color=CRITERION, linewidth=1.0, linestyle=(0, (3, 2)))
    fdp_ax.text(0.455, 1.22, "0.45 point criterion", color=CRITERION, ha="left", va="top")
    fdp_ax.set_xlim(0.30, 0.72)
    fdp_ax.set_ylim(-0.5, 1.5)
    fdp_ax.set_yticks(y, labels)
    clean_axis(fdp_ax, "x")

    means = np.array([record["value_mean"] for record in records])
    lcbs = np.array([record["value_lcb_95_uncertainty_only"] for record in records])
    lows = np.array([record["technical"]["leave_one_group_out_value_min"] for record in records])
    highs = np.array([record["technical"]["leave_one_group_out_value_max"] for record in records])
    for yi, mean, lcb, low, high in zip(y, means, lcbs, lows, highs):
        value_ax.plot([lcb, mean], [yi, yi], color=COMPARATOR, linewidth=0.9, linestyle=(0, (2, 2)), zorder=1)
        value_ax.plot([low, high], [yi, yi], color=AUTHORIZED, linewidth=3.0, zorder=2)
        value_ax.scatter([mean], [yi], s=48, color=AUTHORIZED, edgecolor=WHITE, linewidth=0.6, zorder=4)
        value_ax.scatter([lcb], [yi], s=48, marker="D", facecolor=WHITE, edgecolor=NEGATIVE, linewidth=1.05, zorder=4)
        value_ax.text(lcb, yi + 0.20, f"LCB {lcb:.3f}", ha="center", va="bottom", color=NEGATIVE)
        value_ax.text(mean, yi - 0.23, f"mean {mean:.3f}", ha="center", va="top", color=AUTHORIZED, fontweight="bold")
    value_ax.axvline(0, color=CRITERION, linewidth=1.0, linestyle=(0, (3, 2)))
    value_ax.set_xscale("symlog", linthresh=0.03, linscale=0.85)
    value_ax.set_xlim(-1.25, 0.075)
    value_ax.set_xticks([-1.0, -0.1, 0, 0.04], ["−1.0", "−0.1", "0", "+0.04"])
    value_ax.set_ylim(-0.5, 1.5)
    value_ax.set_yticks(y, labels)
    value_ax.set_xlabel("Component-equal value (signed log scale)")
    value_ax.set_title("Positive means; worst-case LCBs\nreach the utility floor", loc="left", pad=4)
    clean_axis(value_ax, "x")
    return [fdp_ax, value_ax]


def _rank_ctrp(ctrp: pd.DataFrame) -> pd.DataFrame:
    ranked = ctrp.sort_values(["score", "family_id"], ascending=[False, True], kind="mergesort").reset_index(drop=True).copy()
    ranked["display_rank"] = np.arange(1, len(ranked) + 1)
    return ranked


def _draw_ctrp_ranked(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, ctrp: pd.DataFrame) -> list[plt.Axes]:
    ranked = _rank_ctrp(ctrp)
    grid = spec.subgridspec(2, 1, height_ratios=[0.46, 1.0], hspace=0.13)
    score_ax = fig.add_subplot(grid[0, 0])
    opportunity_ax = fig.add_subplot(grid[1, 0], sharex=score_ax)
    panel_label(score_ax, "C", x=-0.19, y=1.18)
    score_ax.set_title("Frozen scores miss\nCTRP opportunity", loc="left", pad=5)
    score_ax.vlines(ranked["display_rank"], 0, ranked["score"], color=FALLBACK, linewidth=0.65, alpha=0.85)
    score_ax.scatter(ranked["display_rank"], ranked["score"], s=9, color=FALLBACK, zorder=3)
    score_ax.axhline(0.5, color=CRITERION, linewidth=1.0, linestyle=(0, (3, 2)))
    score_ax.text(252, 0.485, "τ = 0.5", color=CRITERION, ha="right", va="top")
    score_ax.text(
        0.02,
        0.78,
        "max 0.345 · 0/254 active\n245 scores are exactly zero",
        transform=score_ax.transAxes,
        color=FALLBACK,
        fontweight="bold",
        ha="left",
        va="top",
    )
    score_ax.set_ylim(-0.015, 0.54)
    score_ax.set_ylabel("Score")
    score_ax.tick_params(axis="x", labelbottom=False, bottom=False)
    score_ax.spines["bottom"].set_visible(False)
    clean_axis(score_ax, "y")

    styles = {
        "NULL": (COMPARATOR, "o", 14),
        "AMBIGUOUS": (WITHHELD, "D", 28),
        "POSITIVE": (POSITIVE, "^", 34),
    }
    for stratum in ["NULL", "AMBIGUOUS", "POSITIVE"]:
        subset = ranked.loc[ranked["stratum"].eq(stratum)]
        color, marker, size = styles[stratum]
        opportunity_ax.scatter(
            subset["display_rank"],
            subset["oracle_headroom"],
            s=size,
            marker=marker,
            color=color,
            alpha=0.62 if stratum == "NULL" else 0.95,
            edgecolor=WHITE if stratum != "NULL" else "none",
            linewidth=0.5,
            label=f"{stratum} (n={len(subset)})",
            zorder=3,
        )
    exemplar = ranked.loc[ranked["family_id"].eq(155421)].iloc[0]
    opportunity_ax.scatter(
        [exemplar["display_rank"]],
        [exemplar["oracle_headroom"]],
        s=78,
        facecolor="none",
        edgecolor=NEGATIVE,
        linewidth=1.25,
        zorder=5,
    )
    opportunity_ax.annotate(
        "NCIH1563 → D",
        xy=(exemplar["display_rank"], exemplar["oracle_headroom"]),
        xytext=(-10, 9),
        textcoords="offset points",
        color=NEGATIVE,
        ha="right",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": NEGATIVE, "linewidth": 0.6},
    )
    opportunity_ax.set_xlim(0, 255)
    opportunity_ax.set_ylim(-0.025, 0.52)
    opportunity_ax.set_xticks([1, 64, 128, 192, 254])
    opportunity_ax.set_xlabel("Family rank by frozen score")
    opportunity_ax.set_ylabel("Measured opportunity")
    opportunity_ax.legend(
        loc="upper left",
        ncol=1,
        handletextpad=0.25,
        columnspacing=0.65,
        borderaxespad=0,
    )
    clean_axis(opportunity_ax, "both")
    return [score_ax, opportunity_ax]


def _draw_ctrp_dose(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    dose: pd.DataFrame,
    structures: pd.DataFrame,
) -> list[plt.Axes]:
    grid = spec.subgridspec(2, 2, height_ratios=[0.20, 1.0], width_ratios=[0.29, 1.0], hspace=0.18, wspace=0.14)
    header = fig.add_subplot(grid[0, :])
    header.axis("off")
    panel_label(header, "D", x=-0.06, y=0.02)
    header.text(
        0.0,
        0.02,
        "A directly measured pharmacological opportunity",
        fontsize=8.2,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    structure_ax = fig.add_subplot(grid[1, 0])
    dose_ax = fig.add_subplot(grid[1, 1])
    structure_ax.axis("off")
    structure_ax.set_facecolor(PANEL)
    row = structures.loc[structures["cpd_name"].eq("doxorubicin")].iloc[0]
    molecule = Chem.MolFromSmiles(str(row["cpd_smiles"]))
    if molecule is None:
        raise ValueError("Frozen doxorubicin SMILES could not be rendered")
    image = _crop_white(Draw.MolToImage(molecule, size=(1400, 820), kekulize=True), pad=8)
    molecule_ax = structure_ax.inset_axes([0.06, 0.34, 0.88, 0.61])
    molecule_ax.imshow(np.asarray(image), interpolation="lanczos")
    molecule_ax.axis("off")
    structure_ax.text(0.5, 0.25, "doxorubicin", transform=structure_ax.transAxes, ha="center", va="center", color=NEGATIVE, fontweight="bold")
    structure_ax.text(
        0.5,
        0.045,
        "NCIH1563 · family 155421\nmeasured opportunity 0.190",
        transform=structure_ax.transAxes,
        ha="center",
        va="bottom",
        color=SECONDARY,
        linespacing=1.15,
    )

    curve = dose.loc[dose["cpd_name"].eq("doxorubicin")].sort_values("cpd_conc_umol")
    dose_ax.axhline(1.0, color=GRID, linewidth=0.9, linestyle=(0, (3, 2)))
    dose_ax.plot(
        curve["cpd_conc_umol"],
        curve["cpd_avg_pv"],
        color=NEGATIVE,
        linewidth=1.65,
        marker="o",
        markersize=4.2,
        markeredgecolor=WHITE,
        markeredgewidth=0.55,
        zorder=3,
    )
    dose_ax.set_xscale("log")
    dose_ax.set_xlim(0.0015, 90)
    dose_ax.set_ylim(0, 1.13)
    dose_ax.set_xticks([0.002, 0.01, 0.1, 1, 10, 66], ["0.002", "0.01", "0.1", "1", "10", "66"])
    dose_ax.set_xlabel("Measured concentration (µM)")
    dose_ax.set_ylabel("Archive-reported weighted viability")
    dose_ax.set_title("Dose-dependent response across 16 concentrations", loc="left", pad=4)
    dose_ax.text(
        0.98,
        0.94,
        "normalized AUC 0.693",
        transform=dose_ax.transAxes,
        color=NEGATIVE,
        fontweight="bold",
        ha="right",
        va="top",
    )
    dose_ax.text(
        0.98,
        0.08,
        "points = archive measurements · line guides the eye",
        transform=dose_ax.transAxes,
        color=SECONDARY,
        ha="right",
        va="bottom",
    )
    clean_axis(dose_ax, "both")
    return [structure_ax, dose_ax]


def build_fig6(data: dict[str, Any]) -> tuple[plt.Figure, list[Path], dict[str, str], dict[str, int | float | str]]:
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), facecolor=WHITE)
    outer = fig.add_gridspec(
        2,
        1,
        left=0.075,
        right=0.985,
        bottom=0.080,
        top=0.875,
        height_ratios=[1.02, 0.98],
        hspace=0.39,
    )
    top = outer[0].subgridspec(1, 3, width_ratios=[1.10, 1.10, 1.08], wspace=0.50)
    _draw_lincs_calibration(fig, top[0, 0], data["calibration"])
    _draw_lincs_estimates(fig, top[0, 1], data["lincs"])
    _draw_ctrp_ranked(fig, top[0, 2], data["ctrp"])
    _draw_ctrp_dose(fig, outer[1], data["dose"], data["structures"])
    provenance_tag(fig, "MEASURED ARCHIVES", AUTHORIZED)
    sources = [
        SOURCE / "lincs_calibration_candidates_publication.csv",
        SOURCE / "lincs_partition_aggregates_publication.json",
        SOURCE / "extended_data_fig7b_score_headroom.csv",
        SOURCE / "extended_data_fig7b_dose_response_exemplar_selection.csv",
        SOURCE / "extended_data_fig7b_ncih1563_measured_dose_response.csv",
        SOURCE / "extended_data_fig7a_frozen_compound_structures.csv",
    ]
    notes = {
        "A": "All 29 frozen LINCS--LJP calibration candidates are plotted; the selected candidate is index 11 at threshold -0.06.",
        "B": "FDP points and uncertainty-only upper bounds use their native scale. Value means, leave-one-group-out ranges and uncertainty-only LCBs use a signed-log scale so the -1.025 floor and positive means remain visible.",
        "C": "All 254 CTRP families are retained in a stable descending score rank. Nine scores are positive and 245 are exactly zero; measured opportunity and evaluation-only strata are unchanged.",
        "D": "The displayed family is the deterministic median-POSITIVE exemplar. The main-manuscript doxorubicin trace retains all 16 archive-reported concentration measurements; the other three compounds remain in the source and supplementary panel.",
    }
    counts = {
        "lincs_components": 105,
        "lincs_episodes": 4049,
        "lincs_calibration_candidates": 29,
        "lincs_selected_threshold_index": 11,
        "lincs_final_selected": 860,
        "ctrp_families": 254,
        "ctrp_nonzero_scores": 9,
        "ctrp_exact_zero_scores": 245,
        "ctrp_positive_families": 7,
        "dose_rows_available": 64,
        "dose_rows_displayed": 16,
        "dose_display_filter": "cpd_name == doxorubicin (main-manuscript exemplar)",
    }
    return fig, sources, notes, counts


def main() -> None:
    apply_style()
    data = _load_inputs()
    builds = {
        "fig1_archive_decisions": build_fig1,
        "fig2_cell_painting": build_fig2,
        "fig6_external_regimes": build_fig6,
    }
    summaries: dict[str, Any] = {}
    for stem, builder in builds.items():
        figure, sources, notes, counts = builder(data)
        summaries[stem] = export_figure(
            figure,
            root=ROOT,
            stem=stem,
            sources=sources,
            panel_notes=notes,
            data_counts=counts,
        )
    record = ROOT / "figures" / "sa_figures_1_2_6_build_record.json"
    record.write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"result": "PASS", "figures": list(builds), "record": str(record)}, sort_keys=True))


if __name__ == "__main__":
    main()
