#!/usr/bin/env python3
"""Prepare and seal the outcome-unopened HTE11 GDSC2 external lock.

This program may read GDSC2 model/dataset/compound metadata, but it refuses to
run if either reserved GDSC2 response file is present in the HTE11 workspace.
All GDSC2 actions are written before any response value is downloaded.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import StratifiedKFold

import prepare_hte09_prism_expanded_features as p9
import run_hte09_prism_expanded_primary_development as h9
import run_hte10_prism_cross_conformal_stability as cross
import run_hte10_risk_calibrated_gate_development as h10


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/opal_hte11_gdsc2_external_lock_v1.json"
PROTOCOL = ROOT / "protocol/OPAL_HTE11_GDSC2_EXTERNAL_LOCK_PROTOCOL_V1.md"
REGISTRY = ROOT / "governance/OPAL_HTE11_GDSC2_UNSEEN_MODEL_REGISTRY_V1.csv"
SOURCE = ROOT / "external_data/hte/HTE11_GDSC2_LOCK"
FEATURES = SOURCE / "derived/gdsc2_decision_time_ccle_features_v1.csv"
METADATA_REPORT = SOURCE / "reports/preoutcome_metadata_audit_v1.json"
OUTPUT = ROOT / "outputs/opal_hte11_gdsc2_preoutcome_assignment_v1"
ASSIGNMENTS = OUTPUT / "gdsc2_preoutcome_assignments.csv"
DEVELOPMENT_ROWS = OUTPUT / "prism16_gate_development_rows.csv"
FOLD_LEDGER = OUTPUT / "cross_conformal_fold_ledger.csv"
GATE_BUNDLE = OUTPUT / "hte11_cross_conformal_gate_bundle.joblib"
SEAL = OUTPUT / "assignment_seal.json"


class HTE11Error(RuntimeError):
    """Fail-closed HTE11 preparation error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=h9.h5.json_default)
        + "\n"
    )


def path_from_record(record: dict[str, Any]) -> Path:
    return ROOT / str(record["path"])


def validate_declared_hash(record: dict[str, Any], label: str) -> Path:
    path = path_from_record(record)
    if not path.is_file():
        raise HTE11Error(f"{label}: missing input {path}")
    observed = sha256_file(path)
    if observed != str(record["sha256"]):
        raise HTE11Error(
            f"{label}: sha256 mismatch; expected {record['sha256']}, "
            f"observed {observed}"
        )
    return path


def assert_outcome_absent(cfg: dict[str, Any]) -> None:
    prohibited = set(cfg["sources"]["prohibited_before_seal"])
    present = [
        path
        for path in SOURCE.rglob("*")
        if path.is_file() and path.name in prohibited
    ]
    reserved = path_from_record(cfg["sources"]["reserved_outcome"])
    if present or reserved.exists():
        raise HTE11Error(
            "GDSC2 outcome is present before seal: "
            + ", ".join(str(path) for path in present or [reserved])
        )


def bool_column(frame: pd.DataFrame, column: str) -> pd.Series:
    return (
        frame[column]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def collect_seen_ach(cfg: dict[str, Any]) -> tuple[set[str], dict[str, int]]:
    seen: set[str] = set()
    counts: dict[str, int] = {}
    for index, record in enumerate(cfg["seen_unit_registries"]):
        path = validate_declared_hash(record, f"seen registry {index}")
        frame = pd.read_csv(path, low_memory=False)
        found: set[str] = set()
        for column in frame.columns:
            values = frame[column].dropna().astype(str).str.strip()
            found.update(values[values.str.fullmatch(r"ACH-\d{6}")])
        counts[str(path.relative_to(ROOT))] = len(found)
        seen.update(found)
    return seen, counts


def build_registry(
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    sources = cfg["sources"]
    availability_path = validate_declared_hash(
        sources["model_dataset_availability"], "dataset availability"
    )
    model_path = validate_declared_hash(sources["model_list"], "model list")
    validate_declared_hash(sources["compound_annotation"], "compound annotation")
    availability = pd.read_csv(availability_path, low_memory=False)
    models = pd.read_csv(model_path, low_memory=False)
    if availability["model_id"].astype(str).duplicated().any():
        raise HTE11Error("duplicate model_id in dataset availability")
    if models["model_id"].astype(str).duplicated().any():
        raise HTE11Error("duplicate model_id in model list")

    gdsc2 = bool_column(availability, "GDSC2 Drug Data Sanger")
    expression = bool_column(
        availability, "RNASeq Broad Cell Lines"
    ) | bool_column(availability, "RNASeq Sanger Cell Lines")
    mutation = (
        bool_column(availability, "Mutation Broad Cell Lines (WES)")
        | bool_column(availability, "Mutation Sanger Cell Lines (WES)")
        | bool_column(availability, "Mutation Sanger Cell Lines (WGS)")
    )
    copy_number = (
        bool_column(availability, "CNV Broad Cell Lines (WES)")
        | bool_column(availability, "CNV Sanger Cell Lines (SNP6)")
        | bool_column(availability, "CNV Sanger Cell Lines (WES)")
    )
    availability_subset = availability.loc[
        gdsc2 & expression & mutation & copy_number,
        ["model_id", "model_name"],
    ].copy()
    joined = availability_subset.merge(
        models[
            [
                "model_id",
                "model_name",
                "model_type",
                "BROAD_ID",
                "CCLE_ID",
                "COSMIC_ID",
                "tissue",
                "cancer_type",
            ]
        ],
        on="model_id",
        how="left",
        suffixes=("_availability", ""),
        validate="one_to_one",
    )
    seen, seen_counts = collect_seen_ach(cfg)
    joined["depmap_id"] = joined["BROAD_ID"].fillna("").astype(str).str.strip()
    joined["single_exact_ach"] = joined["depmap_id"].str.fullmatch(
        r"ACH-\d{6}"
    )
    joined["seen_in_ctrp_or_prism"] = joined["depmap_id"].isin(seen)
    joined["cell_line_model"] = joined["model_type"].astype(str).eq("Cell Line")
    registry = joined.loc[
        joined["single_exact_ach"]
        & ~joined["seen_in_ctrp_or_prism"]
        & joined["cell_line_model"]
    ].copy()
    registry = registry.sort_values(
        ["model_id", "depmap_id"], kind="mergesort"
    ).reset_index(drop=True)
    registry.insert(0, "registry_order", np.arange(len(registry), dtype=int))
    registry["current_metadata_expression_available"] = True
    registry["current_metadata_mutation_available"] = True
    registry["current_metadata_copy_number_available"] = True
    registry["outcome_values_used"] = False
    registry["gdsc2_outcome_present_at_registry"] = False
    keep = [
        "registry_order",
        "model_id",
        "depmap_id",
        "model_name",
        "CCLE_ID",
        "COSMIC_ID",
        "tissue",
        "cancer_type",
        "model_type",
        "current_metadata_expression_available",
        "current_metadata_mutation_available",
        "current_metadata_copy_number_available",
        "outcome_values_used",
        "gdsc2_outcome_present_at_registry",
    ]
    registry = registry[keep]
    if len(registry) < 300:
        raise HTE11Error(f"unexpectedly small unseen registry: {len(registry)}")
    if (
        registry["model_id"].duplicated().any()
        or registry["depmap_id"].duplicated().any()
        or registry["depmap_id"].isin(seen).any()
    ):
        raise HTE11Error("unseen registry integrity failure")
    audit = {
        "n_model_availability_rows": len(availability),
        "n_model_list_rows": len(models),
        "n_gdsc2_rows": int(gdsc2.sum()),
        "n_gdsc2_current_expression_mutation_copy_number": int(
            (gdsc2 & expression & mutation & copy_number).sum()
        ),
        "n_seen_ach_union": len(seen),
        "seen_registry_unique_ach_counts": seen_counts,
        "n_excluded_seen": int(
            (
                joined["single_exact_ach"]
                & joined["seen_in_ctrp_or_prism"]
                & joined["cell_line_model"]
            ).sum()
        ),
        "n_excluded_missing_or_multi_ach": int(
            (~joined["single_exact_ach"]).sum()
        ),
        "n_unseen_registered": len(registry),
    }
    return registry, audit


def build_features(
    registry: pd.DataFrame,
    hte09_panel: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    omics = cfg["decision_time_omics"]
    for label in (
        "source_manifest",
        "model",
        "expression",
        "mutation_damaging",
        "mutation_hotspot",
        "copy_number",
    ):
        validate_declared_hash(omics[label], f"omics {label}")
    depmap_ids = pd.Index(registry["depmap_id"].astype(str), name="depmap_id")
    genes = sorted(
        {
            gene
            for compound in hte09_panel["compounds"]
            for gene in compound["direct_target_genes"]
        }
    )
    expression, missing_expression = p9.read_selected(
        path_from_record(omics["expression"]), genes, True
    )
    copy_number, missing_copy = p9.read_selected(
        path_from_record(omics["copy_number"]), genes, True
    )
    damaging, missing_damaging = p9.read_selected(
        path_from_record(omics["mutation_damaging"]), genes, True
    )
    hotspot, missing_hotspot = p9.read_selected(
        path_from_record(omics["mutation_hotspot"]), genes, True
    )
    if missing_expression or missing_copy:
        raise HTE11Error(
            "dense target feature columns missing: "
            f"expression={missing_expression}; copy_number={missing_copy}"
        )
    damaging_profiles = set(damaging.index)
    hotspot_profiles = set(hotspot.index)
    for gene in missing_damaging:
        damaging[gene] = 0.0
    for gene in missing_hotspot:
        hotspot[gene] = 0.0
    damaging = damaging.reindex(columns=genes)
    hotspot = hotspot.reindex(columns=genes)
    matrices = {
        "expression": p9.align(expression, depmap_ids, genes),
        "copy_number": p9.align(copy_number, depmap_ids, genes),
        "damaging": p9.align(damaging, depmap_ids, genes),
        "hotspot": p9.align(hotspot, depmap_ids, genes),
    }
    matrices["damaging"].loc[
        ~depmap_ids.isin(damaging_profiles), :
    ] = np.nan
    matrices["hotspot"].loc[
        ~depmap_ids.isin(hotspot_profiles), :
    ] = np.nan

    model = pd.read_csv(
        path_from_record(omics["model"]), dtype={"ModelID": str}
    )
    model = (
        model.sort_values("ModelID", kind="mergesort")
        .drop_duplicates("ModelID", keep="first")
        .set_index("ModelID")
        .reindex(depmap_ids)
    )
    output = pd.DataFrame(index=depmap_ids)
    categorical_map = {
        "ccle_name": "CCLEName",
        "depmap_model_type": "DepmapModelType",
        "oncotree_primary_disease": "OncotreePrimaryDisease",
        "oncotree_lineage": "OncotreeLineage",
        "oncotree_subtype": "OncotreeSubtype",
        "growth_pattern": "GrowthPattern",
        "primary_or_metastasis": "PrimaryOrMetastasis",
    }
    for destination, source in categorical_map.items():
        output[destination] = model[source].fillna("").astype(str)
    output["expression_profile_available"] = (
        matrices["expression"].notna().any(axis=1).astype(int)
    )
    output["mutation_profile_available"] = (
        matrices["damaging"].notna().any(axis=1).astype(int)
    )
    output["copy_number_profile_available"] = (
        matrices["copy_number"].notna().any(axis=1).astype(int)
    )
    output["in_primary_23q2_registry"] = 0
    output["in_secondary_19q4_registry"] = 0
    pieces: list[pd.DataFrame] = [output]
    for modality, matrix in matrices.items():
        renamed = matrix.copy()
        renamed.columns = [
            f"gene__{modality}__{gene}" for gene in renamed.columns
        ]
        pieces.append(renamed)
    for compound in hte09_panel["compounds"]:
        key = p9.slug(compound["compound_key"])
        target_genes = list(compound["direct_target_genes"])
        part = pd.DataFrame(index=depmap_ids)
        part[f"drug__{key}__target_expression_mean"] = matrices[
            "expression"
        ][target_genes].mean(axis=1, skipna=True)
        part[f"drug__{key}__target_expression_max"] = matrices[
            "expression"
        ][target_genes].max(axis=1, skipna=True)
        part[f"drug__{key}__target_copy_number_mean"] = matrices[
            "copy_number"
        ][target_genes].mean(axis=1, skipna=True)
        part[f"drug__{key}__target_copy_number_max"] = matrices[
            "copy_number"
        ][target_genes].max(axis=1, skipna=True)
        part[f"drug__{key}__target_damaging_any"] = p9.row_any(
            matrices["damaging"][target_genes]
        )
        part[f"drug__{key}__target_hotspot_any"] = p9.row_any(
            matrices["hotspot"][target_genes]
        )
        pieces.append(part)
    result = pd.concat(pieces, axis=1).reset_index()
    if len(result) != len(registry) or result["depmap_id"].duplicated().any():
        raise HTE11Error("invalid GDSC2 decision-time feature table")
    numeric = result.select_dtypes(include=[np.number])
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise HTE11Error("infinite GDSC2 decision-time feature value")
    complete = (
        result["expression_profile_available"].eq(1)
        & result["mutation_profile_available"].eq(1)
        & result["copy_number_profile_available"].eq(1)
    )
    audit = {
        "n_rows": len(result),
        "n_columns": len(result.columns),
        "n_target_genes": len(genes),
        "profile_coverage": {
            "expression": int(result["expression_profile_available"].sum()),
            "mutation": int(result["mutation_profile_available"].sum()),
            "copy_number": int(result["copy_number_profile_available"].sum()),
            "complete_all_three": int(complete.sum()),
        },
        "structurally_absent_mutation_columns_zero_filled_when_profile_present": {
            "damaging": missing_damaging,
            "hotspot": missing_hotspot,
        },
    }
    return result, audit


def restricted_predictions(
    features: pd.DataFrame,
    model_bundle: dict[str, Any],
    compound_keys: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    categorical = list(model_bundle["categorical_features"])
    numeric = list(model_bundle["numeric_features"])
    matrix = np.asarray(
        model_bundle["response_transformer"].transform(
            h9.feature_frame(features, categorical, numeric)
        ),
        dtype=float,
    )
    full = np.asarray(
        model_bundle["response_estimator"].predict(matrix), dtype=float
    )
    compound_order = list(model_bundle["compound_order"])
    selected_indices = [compound_order.index(key) for key in compound_keys]
    selected = full[:, selected_indices]
    order = np.argsort(-selected, axis=1, kind="mergesort")
    rows: list[dict[str, Any]] = []
    for row_index, depmap_id in enumerate(features["depmap_id"].astype(str)):
        row: dict[str, Any] = {"depmap_id": depmap_id}
        for rank in range(4):
            index = int(order[row_index, rank])
            row[f"rank_{rank + 1}_index"] = index
            row[f"rank_{rank + 1}_compound"] = compound_keys[index]
            row[f"rank_{rank + 1}_predicted_efficacy"] = float(
                selected[row_index, index]
            )
        rows.append(row)
    rankings = pd.DataFrame(rows)
    candidates = h9.predict_candidates(
        features,
        model_bundle["authorization"],
        {
            "authorization_model": {
                "maximum_candidate_harm_probability": 1.0
            }
        },
        categorical,
        numeric,
    )
    return rankings, candidates


def panel_values(
    efficacy: np.ndarray, ranking: np.ndarray, valid: np.ndarray, lam: float
) -> np.ndarray:
    values = np.full((len(efficacy), 3), np.nan, dtype=float)
    for column, count in enumerate((1, 2, 4)):
        chosen = np.take_along_axis(
            efficacy[valid], ranking[valid, :count], axis=1
        )
        values[valid, column] = np.nanmax(chosen, axis=1) - lam * (count - 1)
    return values


def prism_development_actual(
    features: pd.DataFrame,
    rankings: pd.DataFrame,
    candidates: pd.DataFrame,
    cfg: dict[str, Any],
    compound_keys: list[str],
) -> pd.DataFrame:
    record = cfg["development_inputs"]["prism_secondary_auc_matrix"]
    path = validate_declared_hash(record, "PRISM secondary AUC matrix")
    outcomes = pd.read_csv(path, index_col=0).reindex(
        index=features["depmap_id"].astype(str), columns=compound_keys
    )
    panel_cfg = cfg["transport_panel"]
    efficacy, valid, finite_count = h9.normalized_efficacy(
        outcomes,
        int(panel_cfg["minimum_finite_outcomes"]),
        float(panel_cfg["within_cell_iqr_floor"]),
    )
    rank_index = (
        rankings.set_index("depmap_id")
        .reindex(features["depmap_id"].astype(str))[
            [f"rank_{rank}_index" for rank in range(1, 5)]
        ]
        .to_numpy(dtype=int)
    )
    top4 = np.take_along_axis(efficacy, rank_index, axis=1)
    valid &= np.isfinite(top4).all(axis=1)
    values = panel_values(
        efficacy,
        rank_index,
        valid,
        float(panel_cfg["lambda_after_scaling"]),
    )
    headroom = np.nanmax(values, axis=1) - values[:, 1]
    truth = np.where(
        headroom <= float(panel_cfg["g0_after_scaling"]) + 1e-12,
        "NULL",
        np.where(
            headroom >= float(panel_cfg["g1_after_scaling"]) - 1e-12,
            "POSITIVE",
            "AMBIGUOUS",
        ),
    )
    base = pd.DataFrame(
        {
            "depmap_id": features["depmap_id"].astype(str),
            "n_finite_panel_outcomes": finite_count,
            "measured_value_K1": values[:, 0],
            "measured_value_K2": values[:, 1],
            "measured_value_K4": values[:, 2],
            "oracle_headroom_evaluation_only": headroom,
            "truth": truth,
            "gain_K4_vs_K2": values[:, 2] - values[:, 1],
            "evaluable": valid,
        }
    )
    actual = (
        base.loc[valid]
        .merge(rankings, on="depmap_id", validate="one_to_one")
        .merge(candidates, on="depmap_id", validate="one_to_one")
    )
    if len(actual) < 400 or actual["truth"].nunique() < 3:
        raise HTE11Error(
            f"insufficient PRISM16 development set: {len(actual)} rows"
        )
    return actual


def rank_biology(
    rankings: pd.DataFrame, features: pd.DataFrame
) -> pd.DataFrame:
    output = rankings[["depmap_id"]].copy()
    metrics = (
        "target_expression_mean",
        "target_expression_max",
        "target_copy_number_mean",
        "target_copy_number_max",
        "target_damaging_any",
        "target_hotspot_any",
    )
    indexed = features.set_index("depmap_id")
    for rank in range(1, 5):
        for metric in metrics:
            values = []
            for depmap_id, compound in zip(
                rankings["depmap_id"].astype(str),
                rankings[f"rank_{rank}_compound"].astype(str),
            ):
                values.append(
                    indexed.at[
                        depmap_id, f"drug__{compound}__{metric}"
                    ]
                )
            output[f"rank{rank}__{metric}"] = pd.to_numeric(
                pd.Series(values), errors="coerce"
            )
    return output


def gate_frame(
    features: pd.DataFrame,
    rankings: pd.DataFrame,
    candidates: pd.DataFrame,
    compound_keys: list[str],
    actual: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    data = (
        features.merge(rankings, on="depmap_id", validate="one_to_one")
        .merge(candidates, on="depmap_id", validate="one_to_one")
        .merge(rank_biology(rankings, features), on="depmap_id", validate="one_to_one")
    )
    if actual is not None:
        actual_columns = [
            "depmap_id",
            "truth",
            "gain_K4_vs_K2",
            "measured_value_K1",
            "measured_value_K2",
            "measured_value_K4",
            "oracle_headroom_evaluation_only",
            "n_finite_panel_outcomes",
        ]
        data = data.merge(
            actual[actual_columns], on="depmap_id", validate="one_to_one"
        )
        data["dataset"] = "PRISM16_DEVELOPMENT"
        data["row_id"] = data["depmap_id"].astype(str)
    else:
        data["dataset"] = "GDSC2_LOCK"
        data["row_id"] = data["depmap_id"].astype(str)
    data["predicted_gain_K4_vs_K2"] = (
        pd.to_numeric(data["rank_4_predicted_efficacy"], errors="coerce")
        - pd.to_numeric(data["rank_2_predicted_efficacy"], errors="coerce")
        - 0.02
    )
    categorical = [
        "depmap_model_type",
        "oncotree_primary_disease",
        "oncotree_lineage",
        "oncotree_subtype",
        "growth_pattern",
        "primary_or_metastasis",
        *[f"rank_{rank}_compound" for rank in range(1, 5)],
    ]
    base_numeric = [
        "raw_predicted_gain_vs_K2",
        "candidate_benefit_probability",
        "candidate_harm_probability",
        "score",
        *[f"rank_{rank}_predicted_efficacy" for rank in range(1, 5)],
        "predicted_gain_K4_vs_K2",
        "expression_profile_available",
        "mutation_profile_available",
        "copy_number_profile_available",
    ]
    gene_numeric = [
        column for column in features.columns if column.startswith("gene__")
    ]
    drug_numeric = [
        column
        for column in features.columns
        if any(
            column.startswith(f"drug__{key}__") for key in compound_keys
        )
    ]
    rank_numeric = [
        column for column in data.columns if re.fullmatch(r"rank[1-4]__.+", column)
    ]
    numeric = list(
        dict.fromkeys([*base_numeric, *gene_numeric, *drug_numeric, *rank_numeric])
    )
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    missing = [
        column for column in [*categorical, *numeric] if column not in data
    ]
    if missing:
        raise HTE11Error(f"gate feature columns missing: {missing}")
    return data, {
        "OMICS_categorical": categorical,
        "OMICS_numeric": numeric,
    }


def deploy_cross_conformal(
    development: pd.DataFrame,
    evaluation: pd.DataFrame,
    columns: dict[str, list[str]],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    gate_cfg = cfg["gate"]
    spec = gate_cfg["model"]
    strata = development["truth"].astype(str).to_numpy()
    splitter = StratifiedKFold(
        n_splits=int(gate_cfg["folds"]),
        shuffle=True,
        random_state=int(cfg["seed"]),
    )
    p_values = []
    qgains = []
    oods = []
    scores = []
    fold_rows = []
    fold_membership = []
    for fold, (train_index, calibration_index) in enumerate(
        splitter.split(development, strata)
    ):
        train = development.iloc[train_index].reset_index(drop=True)
        calibration = development.iloc[calibration_index].reset_index(drop=True)
        combined = pd.concat([calibration, evaluation], ignore_index=True)
        predictions = cross.head_predictions(
            train,
            combined,
            columns,
            spec,
            cfg,
            seed=int(cfg["seed"]) + 1000 * fold,
        )
        calibration_predictions = predictions.iloc[: len(calibration)]
        evaluation_predictions = predictions.iloc[len(calibration) :]
        null_calibration = calibration["truth"].astype(str).eq("NULL").to_numpy()
        p_value = cross.conformal_null_p_values(
            calibration_predictions.loc[
                null_calibration, "authorization_score"
            ].to_numpy(dtype=float),
            evaluation_predictions["authorization_score"].to_numpy(dtype=float),
        )
        p_values.append(p_value)
        qgains.append(
            evaluation_predictions["predicted_gain_q10"].to_numpy(dtype=float)
        )
        oods.append(
            evaluation_predictions["ood_percentile"].to_numpy(dtype=float)
        )
        scores.append(
            evaluation_predictions["authorization_score"].to_numpy(dtype=float)
        )
        fold_rows.append(
            {
                "fold": fold,
                "n_train": len(train),
                "n_calibration": len(calibration),
                "n_calibration_null": int(null_calibration.sum()),
                "n_calibration_positive": int(
                    calibration["truth"].astype(str).eq("POSITIVE").sum()
                ),
                "n_calibration_ambiguous": int(
                    calibration["truth"].astype(str).eq("AMBIGUOUS").sum()
                ),
                "minimum_attainable_conformal_p": float(
                    1.0 / (int(null_calibration.sum()) + 1.0)
                ),
            }
        )
        fold_membership.append(
            {
                "fold": fold,
                "train_row_ids": train["row_id"].astype(str).tolist(),
                "calibration_row_ids": calibration["row_id"].astype(str).tolist(),
            }
        )
    p_matrix = np.column_stack(p_values)
    qgain_matrix = np.column_stack(qgains)
    ood_matrix = np.column_stack(oods)
    score_matrix = np.column_stack(scores)
    result = evaluation[["depmap_id", "row_id"]].copy()
    result["conformal_null_p_max"] = p_matrix.max(axis=1)
    result["conformal_null_p_median"] = np.median(p_matrix, axis=1)
    result["predicted_gain_q10_min"] = qgain_matrix.min(axis=1)
    result["predicted_gain_q10_median"] = np.median(qgain_matrix, axis=1)
    result["ood_percentile_max"] = ood_matrix.max(axis=1)
    result["authorization_score_median"] = np.median(score_matrix, axis=1)
    complete = (
        evaluation["expression_profile_available"].eq(1)
        & evaluation["mutation_profile_available"].eq(1)
        & evaluation["copy_number_profile_available"].eq(1)
    ).to_numpy(dtype=bool)
    result["complete_ccle_omics"] = complete
    result["always_K2_active"] = False
    result["always_K4_active"] = True
    result["simple_uncertainty_gate_active"] = (
        complete
        & result["predicted_gain_q10_min"].ge(
            float(gate_cfg["gain_quantile_minimum"])
        )
        & result["ood_percentile_max"].le(
            float(gate_cfg["ood_percentile_maximum"])
        )
    )
    result["evsi_expected_net_benefit_active"] = (
        complete
        & result["predicted_gain_q10_median"].gt(0.0)
        & result["ood_percentile_max"].le(
            float(gate_cfg["ood_percentile_maximum"])
        )
    )
    result["ltt_crc_risk_gate_active"] = (
        complete
        & result["conformal_null_p_max"].le(
            float(gate_cfg["conformal_null_p_maximum"])
        )
    )
    result["opal_full_pipeline_active"] = (
        result["ltt_crc_risk_gate_active"]
        & result["predicted_gain_q10_min"].ge(
            float(gate_cfg["gain_quantile_minimum"])
        )
        & result["ood_percentile_max"].le(
            float(gate_cfg["ood_percentile_maximum"])
        )
    )
    result["selected_action_opal"] = np.where(
        result["opal_full_pipeline_active"], "K4", "K2"
    )
    result["fallback_opal"] = ~result["opal_full_pipeline_active"]
    result["outcome_values_used"] = False
    bundle = {
        "schema": "OPAL_HTE11_CROSS_CONFORMAL_GATE_BUNDLE_V1",
        "seed": int(cfg["seed"]),
        "model_spec": spec,
        "gate": gate_cfg,
        "feature_columns": columns,
        "fold_membership": fold_membership,
        "evaluation_row_ids": result["row_id"].astype(str).tolist(),
        "fold_prediction_matrices": {
            "conformal_null_p": p_matrix,
            "predicted_gain_q10": qgain_matrix,
            "ood_percentile": ood_matrix,
            "authorization_score": score_matrix,
        },
        "outcome_values_used_for_gdsc2_assignment": False,
    }
    return result, pd.DataFrame(fold_rows), bundle


def main() -> int:
    targets = [
        REGISTRY,
        FEATURES,
        METADATA_REPORT,
        ASSIGNMENTS,
        DEVELOPMENT_ROWS,
        FOLD_LEDGER,
        GATE_BUNDLE,
        SEAL,
    ]
    existing = [path for path in targets if path.exists()]
    if existing:
        print(
            "refusing to overwrite versioned HTE11 artifacts: "
            + ", ".join(str(path) for path in existing),
            file=sys.stderr,
        )
        return 1
    cfg = json.loads(CONFIG.read_text())
    assert_outcome_absent(cfg)
    for record in cfg["development_inputs"].values():
        validate_declared_hash(record, "development input")

    hte09_panel = json.loads(
        path_from_record(cfg["development_inputs"]["hte09_panel"]).read_text()
    )
    compound_keys = [
        str(item["compound_key"])
        for item in cfg["transport_panel"]["compounds"]
    ]
    drug_ids = {
        str(item["compound_key"]): int(item["gdsc_drug_id"])
        for item in cfg["transport_panel"]["compounds"]
    }
    if len(compound_keys) != 16 or len(set(compound_keys)) != 16:
        raise HTE11Error("transport panel must contain 16 unique compounds")
    annotation = pd.read_csv(
        path_from_record(cfg["sources"]["compound_annotation"])
    )
    annotation = annotation.loc[
        annotation["SCREENING_SITE"].astype(str).eq("SANGER")
    ].copy()
    for key, drug_id in drug_ids.items():
        rows = annotation.loc[
            pd.to_numeric(annotation["DRUG_ID"], errors="coerce").eq(drug_id)
        ]
        if rows.empty:
            raise HTE11Error(
                f"frozen drug {key}/{drug_id} absent from compound metadata"
            )

    registry, registry_audit = build_registry(cfg)
    features, feature_audit = build_features(registry, hte09_panel, cfg)
    response_bundle = joblib.load(
        path_from_record(cfg["development_inputs"]["hte09_response_model"])
    )
    gdsc_rankings, gdsc_candidates = restricted_predictions(
        features, response_bundle, compound_keys
    )

    prism_features_path = validate_declared_hash(
        cfg["development_inputs"]["prism_secondary_features"],
        "PRISM secondary features",
    )
    prism_registry = pd.read_csv(
        ROOT / "governance/OPAL_HTE09_PRISM_SECONDARY_CELL_REGISTRY_V1.csv",
        dtype=str,
        keep_default_na=False,
    )
    prism_features = (
        pd.read_csv(prism_features_path, keep_default_na=False)
        .set_index("depmap_id")
        .reindex(prism_registry["depmap_id"].astype(str))
        .reset_index()
    )
    prism_rankings, prism_candidates = restricted_predictions(
        prism_features, response_bundle, compound_keys
    )
    prism_actual = prism_development_actual(
        prism_features,
        prism_rankings,
        prism_candidates,
        cfg,
        compound_keys,
    )
    prism_ids = prism_actual["depmap_id"].astype(str)
    prism_gate, columns = gate_frame(
        prism_features.set_index("depmap_id").reindex(prism_ids).reset_index(),
        prism_rankings.set_index("depmap_id").reindex(prism_ids).reset_index(),
        prism_candidates.set_index("depmap_id").reindex(prism_ids).reset_index(),
        compound_keys,
        prism_actual,
    )
    gdsc_gate, gdsc_columns = gate_frame(
        features,
        gdsc_rankings,
        gdsc_candidates,
        compound_keys,
        None,
    )
    if columns != gdsc_columns:
        raise HTE11Error("PRISM/GDSC gate feature schema mismatch")
    assignments, fold_ledger, gate_bundle = deploy_cross_conformal(
        prism_gate, gdsc_gate, columns, cfg
    )
    assignments = (
        registry[
            [
                "registry_order",
                "model_id",
                "depmap_id",
                "model_name",
                "tissue",
                "cancer_type",
            ]
        ]
        .merge(gdsc_rankings, on="depmap_id", validate="one_to_one")
        .merge(
            assignments.drop(columns=["row_id"]),
            on="depmap_id",
            validate="one_to_one",
        )
    )
    for rank in range(1, 5):
        assignments[f"rank_{rank}_gdsc_drug_id"] = assignments[
            f"rank_{rank}_compound"
        ].map(drug_ids)
    rank_columns = []
    for rank in range(1, 5):
        rank_columns.extend(
            [
                f"rank_{rank}_index",
                f"rank_{rank}_compound",
                f"rank_{rank}_gdsc_drug_id",
                f"rank_{rank}_predicted_efficacy",
            ]
        )
    assignments = assignments[
        [
            "registry_order",
            "model_id",
            "depmap_id",
            "model_name",
            "tissue",
            "cancer_type",
            *rank_columns,
            "complete_ccle_omics",
            "conformal_null_p_max",
            "conformal_null_p_median",
            "predicted_gain_q10_min",
            "predicted_gain_q10_median",
            "ood_percentile_max",
            "authorization_score_median",
            "always_K2_active",
            "always_K4_active",
            "simple_uncertainty_gate_active",
            "evsi_expected_net_benefit_active",
            "ltt_crc_risk_gate_active",
            "opal_full_pipeline_active",
            "selected_action_opal",
            "fallback_opal",
            "outcome_values_used",
        ]
    ]
    if (
        len(assignments) != len(registry)
        or assignments["model_id"].duplicated().any()
        or assignments["depmap_id"].duplicated().any()
        or assignments["outcome_values_used"].astype(bool).any()
    ):
        raise HTE11Error("invalid GDSC2 assignment table")

    assert_outcome_absent(cfg)
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    FEATURES.parent.mkdir(parents=True, exist_ok=True)
    METADATA_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    registry.to_csv(REGISTRY, index=False)
    features.to_csv(FEATURES, index=False)
    prism_gate.to_csv(DEVELOPMENT_ROWS, index=False)
    fold_ledger.to_csv(FOLD_LEDGER, index=False)
    assignments.to_csv(ASSIGNMENTS, index=False)
    joblib.dump(gate_bundle, GATE_BUNDLE)
    metadata_report = {
        "schema": "OPAL_HTE11_GDSC2_PREOUTCOME_METADATA_AUDIT_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "registry": registry_audit,
        "features": feature_audit,
        "transport_panel": [
            {"compound_key": key, "gdsc_drug_id": drug_ids[key]}
            for key in compound_keys
        ],
        "prism16_development_truth_counts": prism_gate["truth"]
        .value_counts()
        .to_dict(),
        "prism16_development_n": len(prism_gate),
        "gdsc2_outcome_file_present": False,
        "gdsc2_outcome_body_rows_read": 0,
        "gdsc2_outcome_values_used": False,
    }
    write_json(METADATA_REPORT, metadata_report)
    assert_outcome_absent(cfg)

    seal = {
        "schema": "OPAL_HTE11_GDSC2_ASSIGNMENT_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_status": (
            "GDSC2_OUTCOME_UNOPENED_INDEPENDENT_UNIT_AND_ASSAY_EXTERNAL_LOCK"
        ),
        "n_registered_assignments": len(assignments),
        "n_complete_ccle_omics": int(assignments["complete_ccle_omics"].sum()),
        "frozen_activation_counts": {
            column.removesuffix("_active"): int(assignments[column].sum())
            for column in [
                "always_K2_active",
                "always_K4_active",
                "simple_uncertainty_gate_active",
                "evsi_expected_net_benefit_active",
                "ltt_crc_risk_gate_active",
                "opal_full_pipeline_active",
            ]
        },
        "prism16_development_truth_counts": prism_gate["truth"]
        .value_counts()
        .to_dict(),
        "gdsc2_outcome_file_present_at_seal": False,
        "gdsc2_outcome_body_rows_read": 0,
        "gdsc2_outcome_values_used_for_any_assignment": False,
        "reserved_outcome_url": cfg["sources"]["reserved_outcome"]["url"],
        "hashes": {
            "config": sha256_file(CONFIG),
            "protocol": sha256_file(PROTOCOL),
            "implementation": sha256_file(Path(__file__).resolve()),
            "registry": sha256_file(REGISTRY),
            "features": sha256_file(FEATURES),
            "metadata_audit": sha256_file(METADATA_REPORT),
            "assignments": sha256_file(ASSIGNMENTS),
            "development_rows": sha256_file(DEVELOPMENT_ROWS),
            "fold_ledger": sha256_file(FOLD_LEDGER),
            "gate_bundle": sha256_file(GATE_BUNDLE),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    write_json(SEAL, seal)
    print(json.dumps(seal, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
