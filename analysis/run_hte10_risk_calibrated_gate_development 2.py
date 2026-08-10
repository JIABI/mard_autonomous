#!/usr/bin/env python3
"""Develop a three-head, risk-calibrated K4 authorization gate.

This script is deliberately labelled post-outcome exploratory development.
Both CTRP and PRISM 19Q4 outcomes have already been inspected, so no result
from this run is an independent-lock or confirmatory result.

The gate has three learned heads:
  1. P(NULL | decision-time observables), a false-activation risk head;
  2. P(POSITIVE | decision-time observables), an opportunity head; and
  3. a lower-tail estimate of V(K4)-V(K2), a value head.

All head predictions used for evaluation are outer-fold out-of-fold
predictions.  CCLE expression, damaging mutation/hotspot, and copy-number
features are included only in the OMICS specifications.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from scipy.stats import beta as beta_distribution
from scipy.stats import t as student_t
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    ROOT / "config/opal_hte10_risk_calibrated_gate_development_v2.json"
)
DEFAULT_OUTPUT = (
    ROOT / "outputs/opal_hte10_risk_calibrated_gate_development_v2"
)
CTRP_PREDICTIONS = (
    ROOT
    / "outputs/opal_hte07_ctrp_action_biology_policy_v4_nested_cv_v2/raw/"
    "full_development_selected_spec_oof_predictions.csv"
)
CTRP_FEATURES = (
    ROOT
    / "external_data/hte/HTE07_ACTION_BIOLOGY/derived/"
    "ctrp_hte07_action_biology_features.csv"
)
CTRP_OBSERVABLES = ROOT / "reports/opal_hte03_ctrp_design_v1/05_family_observables.csv"
PRISM_ASSIGNMENTS = (
    ROOT
    / "outputs/opal_hte09_prism_expanded_secondary_assignment_v1/"
    "secondary_preoutcome_assignments.csv"
)
PRISM_ACTUAL = (
    ROOT
    / "outputs/opal_hte09_prism_expanded_secondary_endpoint_lock_v1/"
    "secondary_actual_values.csv"
)
PRISM_FEATURES = (
    ROOT
    / "external_data/hte/PRISM19Q4_secondary/derived/"
    "prism_hte09_expanded_ccle_features.csv"
)


class HTE10Error(RuntimeError):
    """Fail-closed HTE10 development error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=json_default) + "\n"
    )


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value)!r}")


def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, **kwargs)


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def require_unique(data: pd.DataFrame, key: str, label: str) -> None:
    if data[key].astype(str).duplicated().any():
        raise HTE10Error(f"{label}: duplicate {key}")


def load_ctrp() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    prediction = read_csv(CTRP_PREDICTIONS, dtype={"family_id": str})
    features = read_csv(CTRP_FEATURES, dtype={"family_id": str})
    observables = read_csv(CTRP_OBSERVABLES, dtype={"family_id": str})
    require_unique(prediction, "family_id", "CTRP predictions")
    require_unique(features, "family_id", "CTRP features")
    require_unique(observables, "family_id", "CTRP observables")
    data = prediction.merge(features, on="family_id", how="left", validate="one_to_one")
    data = data.merge(
        observables.drop(columns=["partition"], errors="ignore"),
        on="family_id",
        how="left",
        validate="one_to_one",
    )
    if len(data) != 623:
        raise HTE10Error(f"unexpected CTRP row count: {len(data)}")
    data["row_id"] = data["family_id"].astype(str)
    data["dataset"] = "CTRP"
    data["truth"] = data["truth_stratum_evaluation_only"].astype(str)
    for action in ("K1", "K2", "K4"):
        data[f"measured_value_{action}"] = numeric(data[f"measured_value_{action}"])
        data[f"predicted_value_{action}"] = numeric(data[f"predicted_value_{action}"])
    data["gain_K4_vs_K2"] = (
        data["measured_value_K4"] - data["measured_value_K2"]
    )
    data["predicted_gain_K4_vs_K2"] = (
        data["predicted_value_K4"] - data["predicted_value_K2"]
    )
    data["predicted_gain_K1_vs_K2"] = (
        data["predicted_value_K1"] - data["predicted_value_K2"]
    )
    meta_categorical = [
        "ccle_primary_site",
        "ccle_primary_hist",
        "ccle_hist_subtype_1",
        "growth_mode",
        "culture_media",
        "rank1_compound_id",
        "rank2_compound_id",
        "rank3_compound_id",
        "rank4_compound_id",
    ]
    meta_numeric = [
        "raw_predicted_gain_vs_K2",
        "candidate_benefit_probability",
        "candidate_harm_probability",
        "score",
        "predicted_value_K1",
        "predicted_value_K2",
        "predicted_value_K4",
        "predicted_gain_K1_vs_K2",
        "predicted_gain_K4_vs_K2",
        "log1p_median_cells_per_well",
        "cells_per_well__missing",
        "log1p_median_baseline_signal",
        "baseline_signal__missing",
    ]
    protected = {
        "family_id",
        "DepMap_ID",
        "row_id",
        "dataset",
        "truth",
        "truth_stratum_evaluation_only",
        "oracle_headroom_evaluation_only",
        "candidate_action",
        "harm_screen_pass",
        "original_partition_provenance",
        "rank_indices_K1",
        "rank_indices_K2",
        "rank_indices_K4",
        "crossfit_fold",
        "model_spec_id",
        "measured_value_K1",
        "measured_value_K2",
        "measured_value_K4",
        "gain_K4_vs_K2",
    }
    omics_numeric = []
    for column in features.columns:
        if column in protected or column in meta_categorical:
            continue
        converted = numeric(data[column])
        if converted.notna().any():
            data[column] = converted
            omics_numeric.append(column)
    columns = {
        "META_categorical": meta_categorical,
        "META_numeric": list(dict.fromkeys(meta_numeric)),
        "OMICS_categorical": meta_categorical,
        "OMICS_numeric": list(dict.fromkeys([*meta_numeric, *omics_numeric])),
    }
    return data, columns


def prism_rank_biology(
    assignments: pd.DataFrame, features: pd.DataFrame
) -> pd.DataFrame:
    output = assignments[["depmap_id"]].copy()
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
        compounds = assignments[f"rank_{rank}_compound"].astype(str)
        for metric in metrics:
            values = []
            for depmap_id, compound in zip(assignments["depmap_id"], compounds):
                column = f"drug__{compound}__{metric}"
                if column not in indexed.columns:
                    values.append(np.nan)
                else:
                    values.append(indexed.at[str(depmap_id), column])
            output[f"rank{rank}__{metric}"] = pd.to_numeric(
                pd.Series(values), errors="coerce"
            )
    return output


def load_prism() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    assignments = read_csv(PRISM_ASSIGNMENTS, dtype={"depmap_id": str})
    actual = read_csv(PRISM_ACTUAL, dtype={"depmap_id": str})
    features = read_csv(PRISM_FEATURES, dtype={"depmap_id": str})
    require_unique(assignments, "depmap_id", "PRISM assignments")
    require_unique(actual, "depmap_id", "PRISM actual")
    require_unique(features, "depmap_id", "PRISM features")
    rank_biology = prism_rank_biology(assignments, features)
    assignment_columns = [
        "depmap_id",
        *[
            f"rank_{rank}_{suffix}"
            for rank in range(1, 5)
            for suffix in ("index", "compound", "predicted_efficacy")
        ],
    ]
    data = actual.drop(
        columns=[
            f"rank_{rank}_compound" for rank in range(1, 5)
        ],
        errors="ignore",
    ).merge(
        assignments[assignment_columns],
        on="depmap_id",
        how="left",
        validate="one_to_one",
    )
    data = data.merge(features, on="depmap_id", how="left", validate="one_to_one")
    data = data.merge(
        rank_biology, on="depmap_id", how="left", validate="one_to_one"
    )
    if len(data) != 446:
        raise HTE10Error(f"unexpected PRISM evaluable row count: {len(data)}")
    data["row_id"] = data["depmap_id"].astype(str)
    data["dataset"] = "PRISM"
    data["truth"] = data["truth_stratum_evaluation_only"].astype(str)
    for action in ("K1", "K2", "K4"):
        data[f"measured_value_{action}"] = numeric(data[f"measured_value_{action}"])
    data["gain_K4_vs_K2"] = (
        data["measured_value_K4"] - data["measured_value_K2"]
    )
    for rank in range(1, 5):
        data[f"rank_{rank}_predicted_efficacy"] = numeric(
            data[f"rank_{rank}_predicted_efficacy"]
        )
    data["predicted_gain_K4_vs_K2"] = (
        data["rank_4_predicted_efficacy"]
        - data["rank_2_predicted_efficacy"]
        - 0.02
    )
    data["predicted_gain_K1_vs_K2"] = (
        data["rank_1_predicted_efficacy"]
        - data["rank_2_predicted_efficacy"]
        + 0.01
    )
    meta_categorical = [
        "depmap_model_type",
        "oncotree_primary_disease",
        "oncotree_lineage",
        "oncotree_subtype",
        "growth_pattern",
        "primary_or_metastasis",
        *[f"rank_{rank}_compound" for rank in range(1, 5)],
    ]
    meta_numeric = [
        "raw_predicted_gain_vs_K2",
        "candidate_benefit_probability",
        "candidate_harm_probability",
        "score",
        *[f"rank_{rank}_predicted_efficacy" for rank in range(1, 5)],
        "predicted_gain_K1_vs_K2",
        "predicted_gain_K4_vs_K2",
        "n_finite_panel_outcomes",
    ]
    omics_numeric = [
        column
        for column in features.columns
        if column.startswith("gene__")
        or column.startswith("drug__")
        or column.endswith("_profile_available")
    ]
    rank_numeric = [
        column for column in rank_biology.columns if column != "depmap_id"
    ]
    for column in [*meta_numeric, *omics_numeric, *rank_numeric]:
        data[column] = numeric(data[column])
    columns = {
        "META_categorical": meta_categorical,
        "META_numeric": list(dict.fromkeys(meta_numeric)),
        "OMICS_categorical": meta_categorical,
        "OMICS_numeric": list(
            dict.fromkeys([*meta_numeric, *omics_numeric, *rank_numeric])
        ),
    }
    return data, columns


def feature_frame(
    data: pd.DataFrame, categorical: list[str], numeric_columns: list[str]
) -> pd.DataFrame:
    frame = data[[*categorical, *numeric_columns]].copy()
    for column in categorical:
        frame[column] = frame[column].astype(str).replace("", "<MISSING>")
    for column in numeric_columns:
        frame[column] = numeric(frame[column])
    return frame


def make_transformer(
    categorical: list[str], numeric_columns: list[str]
) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=3,
                    sparse_output=False,
                ),
                categorical,
            ),
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="median", keep_empty_features=True
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def positive_probability(
    estimator: ExtraTreesClassifier, matrix: np.ndarray
) -> np.ndarray:
    classes = estimator.classes_.astype(int).tolist()
    probabilities = estimator.predict_proba(matrix)
    if 1 not in classes:
        return np.zeros(len(matrix), dtype=float)
    return np.asarray(probabilities[:, classes.index(1)], dtype=float)


def ood_percentiles(
    train_matrix: np.ndarray,
    test_matrix: np.ndarray,
    neighbours: int,
    components: int,
    seed: int,
) -> np.ndarray:
    dimension = min(components, train_matrix.shape[0] - 1, train_matrix.shape[1])
    if dimension < 1:
        return np.zeros(len(test_matrix), dtype=float)
    pca = PCA(n_components=dimension, random_state=seed)
    train_projected = pca.fit_transform(train_matrix)
    test_projected = pca.transform(test_matrix)
    k = min(neighbours + 1, len(train_projected))
    model = NearestNeighbors(n_neighbors=k)
    model.fit(train_projected)
    train_distances = model.kneighbors(train_projected, return_distance=True)[0]
    train_distance = train_distances[:, 1:].mean(axis=1)
    test_k = min(neighbours, len(train_projected))
    test_distance = model.kneighbors(
        test_projected, n_neighbors=test_k, return_distance=True
    )[0].mean(axis=1)
    sorted_train = np.sort(train_distance)
    return np.searchsorted(
        sorted_train, test_distance, side="right"
    ).astype(float) / len(sorted_train)


def crossfit_model(
    data: pd.DataFrame,
    columns: dict[str, list[str]],
    spec: dict[str, Any],
    cfg: dict[str, Any],
    *,
    folds: int | None = None,
    seed_offset: int = 0,
    n_estimators_override: int | None = None,
) -> pd.DataFrame:
    data = data.reset_index(drop=True).copy()
    feature_set = str(spec["feature_set"])
    categorical = columns[f"{feature_set}_categorical"]
    numeric_columns = columns[f"{feature_set}_numeric"]
    frame = feature_frame(data, categorical, numeric_columns)
    labels_null = (data["truth"].to_numpy() == "NULL").astype(int)
    labels_positive = (data["truth"].to_numpy() == "POSITIVE").astype(int)
    gains = data["gain_K4_vs_K2"].to_numpy(dtype=float)
    strata = data["truth"].astype(str).to_numpy()
    folds = (
        int(cfg["cross_fitting"]["outer_folds"])
        if folds is None
        else int(folds)
    )
    seed = int(cfg["seed"]) + int(seed_offset)
    splitter = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=seed,
    )
    output = pd.DataFrame(
        {
            "dataset": data["dataset"].astype(str),
            "row_id": data["row_id"].astype(str),
            "truth": data["truth"].astype(str),
            "gain_K4_vs_K2": gains,
            "model_id": str(spec["model_id"]),
        }
    )
    for column in (
        "predicted_null_probability",
        "predicted_positive_probability",
        "predicted_gain_mean",
        "predicted_gain_q10",
        "ood_percentile",
        "outer_fold",
    ):
        output[column] = np.nan
    for fold, (train, test) in enumerate(splitter.split(frame, strata)):
        transformer = make_transformer(categorical, numeric_columns)
        train_matrix = np.asarray(transformer.fit_transform(frame.iloc[train]))
        test_matrix = np.asarray(transformer.transform(frame.iloc[test]))
        common = {
            "n_estimators": (
                int(spec["n_estimators"])
                if n_estimators_override is None
                else int(n_estimators_override)
            ),
            "min_samples_leaf": int(spec["min_samples_leaf"]),
            "max_features": spec["max_features"],
            "n_jobs": -1,
            "random_state": seed + fold,
        }
        null_model = ExtraTreesClassifier(
            **common, class_weight="balanced", criterion="entropy"
        )
        positive_model = ExtraTreesClassifier(
            **common, class_weight="balanced", criterion="entropy"
        )
        gain_model = ExtraTreesRegressor(
            **common, criterion="squared_error"
        )
        null_model.fit(train_matrix, labels_null[train])
        positive_model.fit(train_matrix, labels_positive[train])
        gain_model.fit(train_matrix, gains[train])
        null_probability = positive_probability(null_model, test_matrix)
        positive_probability_values = positive_probability(
            positive_model, test_matrix
        )
        tree_predictions = np.column_stack(
            [tree.predict(test_matrix) for tree in gain_model.estimators_]
        )
        gain_mean = tree_predictions.mean(axis=1)
        gain_q10 = np.quantile(
            tree_predictions,
            float(cfg["gate"]["gain_lower_quantile"]),
            axis=1,
        )
        ood = ood_percentiles(
            train_matrix,
            test_matrix,
            int(cfg["gate"]["ood_neighbours"]),
            int(cfg["gate"]["ood_pca_components"]),
            seed + 100 + fold,
        )
        output.loc[test, "predicted_null_probability"] = null_probability
        output.loc[test, "predicted_positive_probability"] = (
            positive_probability_values
        )
        output.loc[test, "predicted_gain_mean"] = gain_mean
        output.loc[test, "predicted_gain_q10"] = gain_q10
        output.loc[test, "ood_percentile"] = ood
        output.loc[test, "outer_fold"] = fold
    if output.isna().any().any():
        missing = output.columns[output.isna().any()].tolist()
        raise HTE10Error(f"cross-fit predictions contain missing values: {missing}")
    gain_scale = max(
        float(cfg["gate"]["gain_scale_floor"]),
        float(cfg["gate"]["gain_score_scale"]),
    )
    safety = np.clip(
        1.0 - output["predicted_null_probability"].to_numpy(dtype=float),
        1e-6,
        1.0,
    )
    opportunity = np.clip(
        output["predicted_positive_probability"].to_numpy(dtype=float),
        1e-6,
        1.0,
    )
    value = np.clip(
        expit(output["predicted_gain_q10"].to_numpy(dtype=float) / gain_scale),
        1e-6,
        1.0,
    )
    trust = np.clip(
        1.0 - 0.5 * output["ood_percentile"].to_numpy(dtype=float),
        1e-6,
        1.0,
    )
    output["authorization_score"] = np.exp(
        (np.log(safety) + np.log(opportunity) + np.log(value) + np.log(trust))
        / 4.0
    )
    return output


def maximum_allowed_false_activations(
    n_null: int, cfg: dict[str, Any]
) -> int:
    target = float(cfg["risk_contract"]["false_activation_target"])
    confidence = float(
        cfg["risk_contract"]["false_activation_confidence"]
    )
    allowed = -1
    for false_activations in range(n_null + 1):
        if cp_upper(false_activations, n_null, confidence) <= target:
            allowed = false_activations
        else:
            break
    return allowed


def calibrated_score_threshold(
    predictions: pd.DataFrame, cfg: dict[str, Any]
) -> dict[str, Any]:
    qgain_minimum = float(cfg["gate"]["nested_qgain_minimum"])
    ood_maximum = float(cfg["gate"]["nested_ood_percentile_maximum"])
    eligible = (
        predictions["predicted_gain_q10"].to_numpy(dtype=float)
        >= qgain_minimum
    ) & (
        predictions["ood_percentile"].to_numpy(dtype=float) <= ood_maximum
    )
    null = predictions["truth"].astype(str).to_numpy() == "NULL"
    n_null = int(null.sum())
    allowed = maximum_allowed_false_activations(n_null, cfg)
    null_scores = np.sort(
        predictions.loc[eligible & null, "authorization_score"].to_numpy(
            dtype=float
        )
    )[::-1]
    if allowed < 0:
        threshold = math.inf
    elif len(null_scores) <= allowed:
        threshold = 0.0
    elif allowed == 0:
        threshold = float(np.nextafter(null_scores[0], math.inf))
    else:
        threshold = float(np.nextafter(null_scores[allowed - 1], math.inf))
    active = eligible & (
        predictions["authorization_score"].to_numpy(dtype=float) >= threshold
    )
    metrics = gate_metrics(predictions, active, cfg)
    return {
        "qgain_minimum": qgain_minimum,
        "ood_maximum": ood_maximum,
        "authorization_score_threshold": threshold,
        "calibration_n_null": n_null,
        "calibration_maximum_allowed_false_activations": allowed,
        **{f"calibration_{key}": value for key, value in metrics.items()},
    }


def nested_risk_calibrated_policy(
    data: pd.DataFrame,
    columns: dict[str, list[str]],
    spec: dict[str, Any],
    outer_predictions: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    data = data.reset_index(drop=True).copy()
    predictions = outer_predictions.reset_index(drop=True).copy()
    predictions["nested_active"] = False
    calibration_rows = []
    for outer_fold in sorted(
        predictions["outer_fold"].astype(int).unique().tolist()
    ):
        test = (
            predictions["outer_fold"].astype(int).to_numpy() == outer_fold
        )
        train_data = data.loc[~test].reset_index(drop=True)
        inner_predictions = crossfit_model(
            train_data,
            columns,
            spec,
            cfg,
            folds=int(cfg["cross_fitting"]["inner_folds"]),
            seed_offset=1000 + 100 * outer_fold,
            n_estimators_override=int(
                cfg["cross_fitting"]["inner_n_estimators"]
            ),
        )
        calibration = calibrated_score_threshold(inner_predictions, cfg)
        eligible_test = (
            predictions.loc[test, "predicted_gain_q10"].to_numpy(dtype=float)
            >= float(calibration["qgain_minimum"])
        ) & (
            predictions.loc[test, "ood_percentile"].to_numpy(dtype=float)
            <= float(calibration["ood_maximum"])
        )
        active_test = eligible_test & (
            predictions.loc[test, "authorization_score"].to_numpy(dtype=float)
            >= float(calibration["authorization_score_threshold"])
        )
        predictions.loc[test, "nested_active"] = active_test
        calibration_rows.append(
            {
                "dataset": predictions["dataset"].iloc[0],
                "model_id": predictions["model_id"].iloc[0],
                "outer_fold": int(outer_fold),
                "outer_test_n": int(test.sum()),
                "outer_test_activations": int(active_test.sum()),
                **calibration,
            }
        )
    metrics = gate_metrics(
        predictions, predictions["nested_active"].to_numpy(dtype=bool), cfg
    )
    return predictions, pd.DataFrame(calibration_rows), metrics


def cp_upper(x: int, n: int, confidence: float) -> float:
    if n <= 0 or x >= n:
        return 1.0
    alpha = 1.0 - confidence
    return float(beta_distribution.ppf(1.0 - alpha, x + 1, n - x))


def cp_lower(x: int, n: int, confidence: float) -> float:
    if n <= 0 or x <= 0:
        return 0.0
    alpha = 1.0 - confidence
    return float(beta_distribution.ppf(alpha, x, n - x + 1))


def mean_lcb(values: np.ndarray, confidence: float) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("-inf")
    standard_deviation = float(values.std(ddof=1))
    if standard_deviation == 0.0:
        return float(values.mean())
    critical = float(student_t.ppf(confidence, len(values) - 1))
    return float(values.mean() - critical * standard_deviation / math.sqrt(len(values)))


def gate_metrics(
    predictions: pd.DataFrame,
    active: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    active = np.asarray(active, dtype=bool)
    truth = predictions["truth"].astype(str).to_numpy()
    gains = predictions["gain_K4_vs_K2"].to_numpy(dtype=float)
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    ambiguous = truth == "AMBIGUOUS"
    false_activations = int(np.sum(active & null))
    positive_activations = int(np.sum(active & positive))
    ambiguous_activations = int(np.sum(active & ambiguous))
    executed_gain = np.where(active, gains, 0.0)
    active_gain = gains[active]
    risk_confidence = float(
        cfg["risk_contract"]["false_activation_confidence"]
    )
    value_confidence = float(
        cfg["risk_contract"]["executed_value_confidence"]
    )
    risk_target = float(cfg["risk_contract"]["false_activation_target"])
    sensitivity_target = float(
        cfg["risk_contract"]["minimum_positive_sensitivity"]
    )
    coverage_target = float(
        cfg["risk_contract"]["minimum_activation_coverage"]
    )
    risk_ucb = cp_upper(false_activations, int(null.sum()), risk_confidence)
    value_lower = mean_lcb(executed_gain, value_confidence)
    sensitivity = (
        positive_activations / int(positive.sum()) if positive.sum() else 0.0
    )
    coverage = float(active.mean())
    result = {
        "n_total": int(len(predictions)),
        "n_active": int(active.sum()),
        "activation_coverage": coverage,
        "n_null": int(null.sum()),
        "false_activations": false_activations,
        "false_activation_rate": (
            false_activations / int(null.sum()) if null.sum() else math.nan
        ),
        "false_activation_ucb": risk_ucb,
        "n_positive": int(positive.sum()),
        "positive_activations": positive_activations,
        "positive_sensitivity": sensitivity,
        "positive_sensitivity_lcb": cp_lower(
            positive_activations, int(positive.sum()), 0.95
        ),
        "n_ambiguous": int(ambiguous.sum()),
        "ambiguous_activations": ambiguous_activations,
        "mean_executed_gain": float(executed_gain.mean()),
        "executed_gain_lcb": value_lower,
        "mean_gain_among_activated": (
            float(active_gain.mean()) if len(active_gain) else math.nan
        ),
        "harmful_activations": int(np.sum(active_gain < 0.0)),
        "risk_contract_met": bool(risk_ucb <= risk_target),
        "positive_value_met": bool(value_lower > 0.0),
    }
    result["minimal_nontriviality_met"] = bool(
        result["n_active"] > 0
        and positive_activations > 0
        and value_lower > 0.0
    )
    result["strict_nontriviality_met"] = bool(
        coverage >= coverage_target
        and sensitivity >= sensitivity_target
        and value_lower > 0.0
    )
    result["joint_minimal_contract_met"] = bool(
        result["risk_contract_met"] and result["minimal_nontriviality_met"]
    )
    result["joint_strict_contract_met"] = bool(
        result["risk_contract_met"] and result["strict_nontriviality_met"]
    )
    return result


def discrimination_metrics(predictions: pd.DataFrame) -> dict[str, float]:
    truth = predictions["truth"].astype(str)
    null_label = (truth == "NULL").astype(int)
    positive_label = (truth == "POSITIVE").astype(int)
    return {
        "null_roc_auc": float(
            roc_auc_score(
                null_label, predictions["predicted_null_probability"]
            )
        ),
        "null_average_precision": float(
            average_precision_score(
                null_label, predictions["predicted_null_probability"]
            )
        ),
        "positive_roc_auc": float(
            roc_auc_score(
                positive_label,
                predictions["predicted_positive_probability"],
            )
        ),
        "positive_average_precision": float(
            average_precision_score(
                positive_label,
                predictions["predicted_positive_probability"],
            )
        ),
    }


def build_frontier(
    predictions: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    ledgers = []
    score = predictions["authorization_score"].to_numpy(dtype=float)
    qgain = predictions["predicted_gain_q10"].to_numpy(dtype=float)
    ood = predictions["ood_percentile"].to_numpy(dtype=float)
    for qgain_minimum in cfg["gate"]["qgain_minima"]:
        for ood_maximum in cfg["gate"]["ood_percentile_maxima"]:
            eligible = (qgain >= float(qgain_minimum)) & (
                ood <= float(ood_maximum)
            )
            order = np.flatnonzero(eligible)
            order = order[np.argsort(-score[order], kind="mergesort")]
            for k in range(len(order) + 1):
                active = np.zeros(len(predictions), dtype=bool)
                if k:
                    active[order[:k]] = True
                metrics = gate_metrics(predictions, active, cfg)
                threshold = (
                    math.inf
                    if k == 0
                    else float(score[order[k - 1]])
                )
                ledgers.append(
                    {
                        "dataset": predictions["dataset"].iloc[0],
                        "model_id": predictions["model_id"].iloc[0],
                        "qgain_minimum": float(qgain_minimum),
                        "ood_maximum": float(ood_maximum),
                        "top_k": int(k),
                        "authorization_score_threshold": threshold,
                        **metrics,
                    }
                )
    return pd.DataFrame(ledgers)


def select_exploratory(frontier: pd.DataFrame) -> dict[str, Any] | None:
    strict = frontier.loc[frontier["joint_strict_contract_met"]].copy()
    minimal = frontier.loc[frontier["joint_minimal_contract_met"]].copy()
    candidates = strict if len(strict) else minimal
    if not len(candidates):
        return None
    candidates = candidates.sort_values(
        [
            "positive_sensitivity",
            "executed_gain_lcb",
            "activation_coverage",
            "qgain_minimum",
            "ood_maximum",
        ],
        ascending=[False, False, False, False, True],
        kind="mergesort",
    )
    return candidates.iloc[0].to_dict()


def baseline_rows(data: pd.DataFrame, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    active_none = np.zeros(len(data), dtype=bool)
    active_all = np.ones(len(data), dtype=bool)
    for name, active in (("always_K2", active_none), ("always_K4", active_all)):
        frame = pd.DataFrame(
            {
                "truth": data["truth"],
                "gain_K4_vs_K2": data["gain_K4_vs_K2"],
            }
        )
        rows.append(
            {
                "dataset": data["dataset"].iloc[0],
                "baseline": name,
                **gate_metrics(frame, active, cfg),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    cfg = json.loads(arguments.config.read_text())
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "raw"
    reports = output / "reports"
    raw.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)

    datasets = {
        "CTRP": load_ctrp(),
        "PRISM": load_prism(),
    }
    all_predictions = []
    all_nested_predictions = []
    all_nested_calibrations = []
    all_frontiers = []
    all_baselines = []
    summaries: dict[str, Any] = {}
    for dataset_name, (data, columns) in datasets.items():
        all_baselines.extend(baseline_rows(data, cfg))
        summaries[dataset_name] = {
            "n": len(data),
            "truth_counts": data["truth"].value_counts().to_dict(),
            "models": {},
        }
        for spec in cfg["models"]:
            predictions = crossfit_model(data, columns, spec, cfg)
            frontier = build_frontier(predictions, cfg)
            selection = select_exploratory(frontier)
            discrimination = discrimination_metrics(predictions)
            (
                nested_predictions,
                nested_calibration,
                nested_metrics,
            ) = nested_risk_calibrated_policy(
                data, columns, spec, predictions, cfg
            )
            predictions["exploratory_selected"] = False
            if selection is not None:
                active = (
                    (predictions["predicted_gain_q10"] >= selection["qgain_minimum"])
                    & (predictions["ood_percentile"] <= selection["ood_maximum"])
                    & (
                        predictions["authorization_score"]
                        >= selection["authorization_score_threshold"]
                    )
                )
                predictions["exploratory_selected"] = active
            summaries[dataset_name]["models"][str(spec["model_id"])] = {
                "feature_set": str(spec["feature_set"]),
                "n_categorical_features": len(
                    columns[f"{spec['feature_set']}_categorical"]
                ),
                "n_numeric_features": len(
                    columns[f"{spec['feature_set']}_numeric"]
                ),
                "discrimination": discrimination,
                "exploratory_selection": selection,
                "nested_risk_calibrated_policy": nested_metrics,
                "selection_warning": (
                    "selected on the same post-outcome OOF frontier; "
                    "development-only and not a valid external certificate"
                ),
            }
            all_predictions.append(predictions)
            all_nested_predictions.append(nested_predictions)
            all_nested_calibrations.append(nested_calibration)
            all_frontiers.append(frontier)

    predictions_frame = pd.concat(all_predictions, ignore_index=True)
    nested_predictions_frame = pd.concat(
        all_nested_predictions, ignore_index=True
    )
    nested_calibration_frame = pd.concat(
        all_nested_calibrations, ignore_index=True
    )
    frontier_frame = pd.concat(all_frontiers, ignore_index=True)
    baseline_frame = pd.DataFrame(all_baselines)
    predictions_frame.to_csv(raw / "crossfit_head_predictions.csv", index=False)
    nested_predictions_frame.to_csv(
        raw / "nested_policy_predictions.csv", index=False
    )
    nested_calibration_frame.to_csv(
        raw / "nested_fold_calibration.csv", index=False
    )
    frontier_frame.to_csv(raw / "risk_sensitivity_frontier.csv", index=False)
    baseline_frame.to_csv(reports / "baseline_metrics.csv", index=False)
    write_json(reports / "results_summary.json", summaries)
    manifest = {
        "experiment_id": cfg["experiment_id"],
        "status": cfg["status"],
        "config": str(arguments.config.resolve()),
        "config_sha256": sha256_file(arguments.config),
        "inputs": {
            str(path.resolve()): sha256_file(path)
            for path in (
                CTRP_PREDICTIONS,
                CTRP_FEATURES,
                CTRP_OBSERVABLES,
                PRISM_ASSIGNMENTS,
                PRISM_ACTUAL,
                PRISM_FEATURES,
            )
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
        "outputs": {
            "crossfit_head_predictions_sha256": sha256_file(
                raw / "crossfit_head_predictions.csv"
            ),
            "nested_policy_predictions_sha256": sha256_file(
                raw / "nested_policy_predictions.csv"
            ),
            "nested_fold_calibration_sha256": sha256_file(
                raw / "nested_fold_calibration.csv"
            ),
            "risk_sensitivity_frontier_sha256": sha256_file(
                raw / "risk_sensitivity_frontier.csv"
            ),
            "baseline_metrics_sha256": sha256_file(
                reports / "baseline_metrics.csv"
            ),
            "results_summary_sha256": sha256_file(
                reports / "results_summary.json"
            ),
        },
        "governance_warning": (
            "CTRP and PRISM outcomes were available before this experiment. "
            "No threshold or model selected here may be called locked, "
            "independent, prospective, or confirmatory."
        ),
    }
    write_json(reports / "manifest.json", manifest)
    print(json.dumps(summaries, indent=2, default=json_default))


if __name__ == "__main__":
    main()
