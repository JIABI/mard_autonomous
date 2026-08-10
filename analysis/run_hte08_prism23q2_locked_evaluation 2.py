#!/usr/bin/env python3
"""Run the sealed development/calibration/locked PRISM HTE08 chain."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import beta as beta_distribution
from scipy.stats import t as student_t
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import run_hte05_ctrp_v2_retrospective as h5


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/opal_hte08_prism23q2_panel_v1.json"
PROTOCOL = (
    ROOT / "protocol/OPAL_HTE08_PRISM23Q2_LOCKED_EVALUATION_PROTOCOL_V1.md"
)
FEATURES = (
    ROOT
    / "external_data/hte/PRISM23Q2/derived/"
    "prism23q2_hte08_action_biology_features.csv"
)
FEATURE_MANIFEST = (
    ROOT
    / "external_data/hte/PRISM23Q2/reports/"
    "hte08_action_biology_feature_manifest.json"
)
MATRIX = (
    ROOT
    / "external_data/hte/PRISM23Q2/raw/"
    "Repurposing_Public_23Q2_Extended_Primary_Data_Matrix.csv"
)
PARTITION = ROOT / "governance/OPAL_HTE08_PRISM23Q2_PARTITION_V1.csv"
PARTITION_SEAL = (
    ROOT / "governance/OPAL_HTE08_PRISM23Q2_PARTITION_SEAL_V1.json"
)
OUTPUT = ROOT / "outputs/opal_hte08_prism23q2_locked_evaluation_v1"
SEED = 2026072908
ACTION_ORDER = ["K1", "K2", "K4"]
ACTION_INDEX = {action: index for index, action in enumerate(ACTION_ORDER)}

CTRP_PROTECTED = [
    ROOT / "outputs/opal_hte04_ctrp_assignment_v1",
    ROOT / "outputs/opal_hte04_ctrp_independent_evaluation_v1",
    ROOT / "outputs/opal_hte05_ctrp_v2_retrospective_nested_cv_v1",
    ROOT / "outputs/opal_hte06_ctrp_molecular_policy_v3_nested_cv_v1",
    ROOT / "outputs/opal_hte07_ctrp_action_biology_policy_v4_nested_cv_v2",
    ROOT / "config/opal_hte05_ctrp_retrospective_policy_v2.json",
    ROOT / "config/opal_hte06_ctrp_molecular_policy_v3.json",
    ROOT / "config/opal_hte07_ctrp_action_biology_policy_v4.json",
]


class HTE08Error(RuntimeError):
    """Fail-closed PRISM HTE08 error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=h5.json_default)
        + "\n"
    )


def stable_seed(*parts: Any) -> int:
    return h5.deterministic_seed(SEED, *parts)


def load_inputs() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    cfg = json.loads(CONFIG.read_text())
    seal = json.loads(PARTITION_SEAL.read_text())
    if seal["matrix_body_rows_read_by_partition_program"] != 0:
        raise HTE08Error("partition was not outcome blind")
    if seal["partition_sha256"] != sha256_file(PARTITION):
        raise HTE08Error("partition seal mismatch")
    if seal["matrix_sha256"] != sha256_file(MATRIX):
        raise HTE08Error("PRISM matrix hash mismatch")
    feature_manifest = json.loads(FEATURE_MANIFEST.read_text())
    if feature_manifest["outcome_values_used"]:
        raise HTE08Error("feature construction used PRISM outcomes")
    if feature_manifest["output_sha256"] != sha256_file(FEATURES):
        raise HTE08Error("feature manifest mismatch")
    partition = pd.read_csv(PARTITION, dtype=str, keep_default_na=False)
    features = pd.read_csv(
        FEATURES, dtype={"depmap_id": str}, keep_default_na=False
    )
    if (
        len(partition) != 919
        or len(features) != 919
        or partition["depmap_id"].duplicated().any()
        or features["depmap_id"].duplicated().any()
        or set(partition["depmap_id"]) != set(features["depmap_id"])
    ):
        raise HTE08Error("partition/feature registry mismatch")
    return cfg, partition, features


def read_partition_outcomes(
    partition: pd.DataFrame,
    cfg: dict[str, Any],
    partition_name: str,
) -> pd.DataFrame:
    """Read only columns assigned to one partition from the source matrix."""
    ids = partition.loc[
        partition["partition"].eq(partition_name), "depmap_id"
    ].astype(str).tolist()
    header = pd.read_csv(MATRIX, nrows=0).columns.astype(str).tolist()
    if not set(ids).issubset(header):
        raise HTE08Error(f"{partition_name} IDs missing from matrix")
    identifier = header[0]
    frame = pd.read_csv(MATRIX, usecols=[identifier, *ids])
    frame[identifier] = frame[identifier].astype(str)
    profiles = [item["matrix_profile_id"] for item in cfg["compounds"]]
    panel = frame.loc[frame[identifier].isin(profiles)].copy()
    if (
        len(panel) != 4
        or panel[identifier].duplicated().any()
        or set(panel[identifier]) != set(profiles)
    ):
        raise HTE08Error("four-drug PRISM outcome panel is incomplete")
    panel = panel.set_index(identifier).reindex(profiles)
    result = panel.T.apply(pd.to_numeric, errors="coerce")
    result.index = result.index.astype(str)
    result.index.name = "depmap_id"
    result.columns = [item["compound_key"] for item in cfg["compounds"]]
    return result


def feature_columns(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical_candidates = [
        "prism_cultures",
        "oncotree_primary_disease",
        "oncotree_lineage",
        "oncotree_subtype",
        "growth_pattern",
    ]
    categorical = [
        column for column in categorical_candidates if column in features.columns
    ]
    numeric = [
        column
        for column in features.columns
        if column.startswith("drug_")
        or column.endswith("_profile_available")
    ]
    if not categorical or len(numeric) < 80:
        raise HTE08Error(
            f"unexpected feature set: {len(categorical)} categorical, "
            f"{len(numeric)} numeric"
        )
    return categorical, numeric


def feature_frame(
    data: pd.DataFrame,
    categorical: list[str],
    numeric: list[str],
) -> pd.DataFrame:
    frame = data[[*categorical, *numeric]].copy()
    for column in categorical:
        frame[column] = (
            frame[column].astype(str).replace("", "<MISSING>")
        )
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def make_transformer(
    categorical: list[str], numeric: list[str]
) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=2,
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
                numeric,
            ),
        ],
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def make_tree(cfg: dict[str, Any], role: str, seed: int) -> ExtraTreesRegressor:
    model_cfg = cfg["policy_transfer"][role]
    return ExtraTreesRegressor(
        n_estimators=int(model_cfg["n_estimators"]),
        min_samples_leaf=int(model_cfg["min_samples_leaf"]),
        max_features=float(model_cfg["max_features"]),
        random_state=int(seed),
        n_jobs=1,
    )


def capacity_values(
    efficacy: np.ndarray, ranking: np.ndarray, cfg: dict[str, Any]
) -> np.ndarray:
    result = np.empty((len(efficacy), 3), dtype=float)
    slots = cfg["actions"]["slots"]
    lam = float(cfg["outcome_contract"]["lambda_after_scaling"])
    for action_index, action in enumerate(ACTION_ORDER):
        count = int(slots[action])
        chosen = np.take_along_axis(
            efficacy, ranking[:, :count], axis=1
        )
        result[:, action_index] = (
            np.max(chosen, axis=1) - lam * (count - 1)
        )
    return result


def fit_response_ranker(
    development_features: pd.DataFrame,
    efficacy: np.ndarray,
    cfg: dict[str, Any],
    categorical: list[str],
    numeric: list[str],
) -> tuple[np.ndarray, ColumnTransformer, ExtraTreesRegressor]:
    families = development_features["depmap_id"].astype(str).tolist()
    strata = development_features["oncotree_lineage"].astype(str).tolist()
    folds = h5.stable_folds(
        families, strata, 5, "OPAL_HTE08_PRISM_RESPONSE_OOF_V1"
    )
    oof = np.full_like(efficacy, np.nan, dtype=float)
    for fold in range(5):
        train = folds != fold
        test = folds == fold
        transformer = make_transformer(categorical, numeric)
        x_train = np.asarray(
            transformer.fit_transform(
                feature_frame(
                    development_features.loc[train], categorical, numeric
                )
            ),
            dtype=float,
        )
        x_test = np.asarray(
            transformer.transform(
                feature_frame(
                    development_features.loc[test], categorical, numeric
                )
            ),
            dtype=float,
        )
        model = make_tree(
            cfg, "response_ranker", stable_seed("response", fold)
        )
        model.fit(x_train, efficacy[train])
        oof[test] = model.predict(x_test)
    if not np.isfinite(oof).all():
        raise HTE08Error("incomplete development OOF response predictions")
    transformer = make_transformer(categorical, numeric)
    x_all = np.asarray(
        transformer.fit_transform(
            feature_frame(development_features, categorical, numeric)
        ),
        dtype=float,
    )
    model = make_tree(cfg, "response_ranker", stable_seed("response", "full"))
    model.fit(x_all, efficacy)
    return oof, transformer, model


def fit_benefit_model(
    x: np.ndarray,
    labels: np.ndarray,
    cfg: dict[str, Any],
    action: str,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=int)
    unique = np.unique(labels)
    if len(unique) == 1:
        return {
            "estimator": None,
            "constant_probability": float(unique[0]),
        }
    model_cfg = cfg["policy_transfer"]["harm_classifier"]
    estimator = LogisticRegression(
        C=float(model_cfg["C"]),
        class_weight=str(model_cfg["class_weight"]),
        max_iter=2000,
        random_state=stable_seed("benefit", action),
        solver="lbfgs",
    )
    estimator.fit(x, labels)
    return {"estimator": estimator, "constant_probability": None}


def benefit_probability(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    if model["estimator"] is None:
        return np.full(
            len(x), float(model["constant_probability"]), dtype=float
        )
    estimator = model["estimator"]
    classes = estimator.classes_.astype(int).tolist()
    return estimator.predict_proba(x)[:, classes.index(1)]


def predict_rankings(
    data: pd.DataFrame,
    transformer: ColumnTransformer,
    model: ExtraTreesRegressor,
    categorical: list[str],
    numeric: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(
        transformer.transform(feature_frame(data, categorical, numeric)),
        dtype=float,
    )
    predictions = np.asarray(model.predict(x), dtype=float)
    ranking = np.argsort(-predictions, axis=1, kind="mergesort")
    return predictions, ranking


def fit_action_policy(
    development_features: pd.DataFrame,
    action_values: np.ndarray,
    cfg: dict[str, Any],
    categorical: list[str],
    numeric: list[str],
) -> dict[str, Any]:
    transformer = make_transformer(categorical, numeric)
    x = np.asarray(
        transformer.fit_transform(
            feature_frame(development_features, categorical, numeric)
        ),
        dtype=float,
    )
    value_model = make_tree(
        cfg, "action_value_model", stable_seed("action_value")
    )
    value_model.fit(x, action_values)
    fixed_index = ACTION_INDEX["K2"]
    benefit_models = {}
    for action in ("K1", "K4"):
        index = ACTION_INDEX[action]
        labels = (action_values[:, index] - action_values[:, fixed_index] > 0)
        benefit_models[action] = fit_benefit_model(
            x, labels.astype(int), cfg, action
        )
    return {
        "transformer": transformer,
        "value_model": value_model,
        "benefit_models": benefit_models,
        "feature_names": transformer.get_feature_names_out()
        .astype(str)
        .tolist(),
    }


def predict_candidates(
    data: pd.DataFrame,
    policy: dict[str, Any],
    cfg: dict[str, Any],
    categorical: list[str],
    numeric: list[str],
) -> pd.DataFrame:
    x = np.asarray(
        policy["transformer"].transform(
            feature_frame(data, categorical, numeric)
        ),
        dtype=float,
    )
    predicted_values = np.asarray(
        policy["value_model"].predict(x), dtype=float
    )
    p_benefit = {
        action: benefit_probability(policy["benefit_models"][action], x)
        for action in ("K1", "K4")
    }
    fixed_index = ACTION_INDEX["K2"]
    cap = float(
        cfg["policy_transfer"]["harm_classifier"][
            "maximum_candidate_harm_probability"
        ]
    )
    rows = []
    for i, depmap_id in enumerate(data["depmap_id"].astype(str)):
        candidate_index = int(np.argmax(predicted_values[i]))
        candidate = ACTION_ORDER[candidate_index]
        raw_score = float(
            predicted_values[i, candidate_index]
            - predicted_values[i, fixed_index]
        )
        if candidate == "K2":
            raw_score = 0.0
            benefit = 1.0
            harm = 0.0
            passes = False
        else:
            benefit = float(p_benefit[candidate][i])
            harm = 1.0 - benefit
            passes = harm <= cap
        rows.append(
            {
                "depmap_id": depmap_id,
                "candidate_action": candidate,
                "raw_predicted_gain_vs_K2": raw_score,
                "candidate_benefit_probability": benefit,
                "candidate_harm_probability": harm,
                "harm_screen_pass": passes,
                "score": raw_score if passes else 0.0,
                "predicted_value_K1": float(predicted_values[i, 0]),
                "predicted_value_K2": float(predicted_values[i, 1]),
                "predicted_value_K4": float(predicted_values[i, 2]),
            }
        )
    return pd.DataFrame(rows)


def actual_frame(
    raw_outcomes: pd.DataFrame,
    scale: float,
    rankings: pd.DataFrame,
    candidate_scores: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    complete = raw_outcomes.dropna(axis=0, how="any").copy()
    efficacy = -complete.to_numpy(dtype=float) / scale
    rank_columns = [f"rank_{i}_index" for i in range(1, 5)]
    ranking_frame = rankings.set_index("depmap_id").reindex(complete.index)
    ranking = ranking_frame[rank_columns].to_numpy(dtype=int)
    values = capacity_values(efficacy, ranking, cfg)
    scores = candidate_scores.set_index("depmap_id").reindex(complete.index)
    if scores.isna().any().any() or ranking_frame.isna().any().any():
        raise HTE08Error("pre-outcome prediction alignment failed")
    output = scores.reset_index()
    output["measured_value_K1"] = values[:, 0]
    output["measured_value_K2"] = values[:, 1]
    output["measured_value_K4"] = values[:, 2]
    headroom = values.max(axis=1) - values[:, ACTION_INDEX["K2"]]
    g0 = float(cfg["outcome_contract"]["g0_after_scaling"])
    g1 = float(cfg["outcome_contract"]["g1_after_scaling"])
    output["oracle_headroom_evaluation_only"] = headroom
    output["truth_stratum_evaluation_only"] = np.where(
        headroom <= g0 + 1e-12,
        "NULL",
        np.where(headroom >= g1 - 1e-12, "POSITIVE", "AMBIGUOUS"),
    )
    for i in range(1, 5):
        output[f"rank_{i}_compound"] = ranking_frame[
            f"rank_{i}_compound"
        ].to_numpy()
    return output


def policy_rows(
    actual: pd.DataFrame,
    policy_name: str,
    threshold: float | None,
    cfg: dict[str, Any],
    force_fallback: bool = False,
) -> pd.DataFrame:
    rows = []
    slots = cfg["actions"]["slots"]
    lam = float(cfg["outcome_contract"]["lambda_after_scaling"])
    for record in actual.to_dict("records"):
        if policy_name == "always-K2" or force_fallback:
            selected = "K2"
        elif policy_name == "always-K4":
            selected = "K4"
        else:
            if threshold is None:
                raise HTE08Error(f"threshold missing for {policy_name}")
            active = (
                record["candidate_action"] != "K2"
                and bool(record["harm_screen_pass"])
                and float(record["score"]) > float(threshold)
            )
            selected = record["candidate_action"] if active else "K2"
        active = selected != "K2"
        gain = float(record[f"measured_value_{selected}"]) - float(
            record["measured_value_K2"]
        )
        rows.append(
            {
                **record,
                "policy": policy_name,
                "threshold": "" if threshold is None else threshold,
                "selected_action": selected,
                "active": active,
                "fallback": not active,
                "paired_gain_vs_K2": gain,
                "beneficial_activation": bool(active and gain > 0),
                "harmful_activation": bool(active and gain < 0),
                "selected_slots": int(slots[selected]),
                "incremental_action_cost_vs_K2": lam
                * (int(slots[selected]) - int(slots["K2"])),
            }
        )
    return pd.DataFrame(rows)


def cp_upper(x: int, n: int, alpha: float) -> float:
    if n <= 0:
        return float("nan")
    if x >= n:
        return 1.0
    return float(beta_distribution.ppf(1 - alpha, x + 1, n - x))


def paired_lcb(values: np.ndarray, alpha: float) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, float("nan"), float("nan")
    sd = float(values.std(ddof=1))
    if sd == 0:
        return mean, sd, mean
    se = sd / math.sqrt(len(values))
    lcb = mean - float(student_t.ppf(1 - alpha, len(values) - 1)) * se
    return mean, sd, float(lcb)


def summarize(rows: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    null = rows["truth_stratum_evaluation_only"].eq("NULL")
    ambiguous = rows["truth_stratum_evaluation_only"].eq("AMBIGUOUS")
    positive = rows["truth_stratum_evaluation_only"].eq("POSITIVE")
    active = rows["active"].astype(bool)
    beneficial = rows["beneficial_activation"].astype(bool)
    harmful = rows["harmful_activation"].astype(bool)
    false = int((null & active).sum())
    n_null = int(null.sum())
    n_positive = int(positive.sum())
    positive_active = int((positive & active).sum())
    positive_beneficial = int((positive & beneficial).sum())
    gains = rows["paired_gain_vs_K2"].to_numpy(dtype=float)
    mean, sd, lcb = paired_lcb(gains, 0.025)
    active_count = int(active.sum())
    return {
        "policy": str(rows.iloc[0]["policy"]),
        "threshold": rows.iloc[0]["threshold"],
        "n_families": len(rows),
        "truth_counts": {
            "NULL": n_null,
            "AMBIGUOUS": int(ambiguous.sum()),
            "POSITIVE": n_positive,
        },
        "false_activation": f"{false}/{n_null}",
        "false_activation_count": false,
        "false_activation_rate": false / n_null if n_null else float("nan"),
        "false_activation_cp_upper_99_5": cp_upper(false, n_null, 0.005),
        "activation": f"{active_count}/{len(rows)}",
        "activation_count": active_count,
        "activation_coverage": active_count / len(rows),
        "fallback_frequency": 1 - active_count / len(rows),
        "positive_sensitivity": f"{positive_active}/{n_positive}",
        "positive_sensitivity_point": (
            positive_active / n_positive if n_positive else float("nan")
        ),
        "positive_beneficial_action": (
            f"{positive_beneficial}/{n_positive}"
        ),
        "positive_beneficial_action_sensitivity_point": (
            positive_beneficial / n_positive
            if n_positive
            else float("nan")
        ),
        "ambiguous_activation": (
            f"{int((ambiguous & active).sum())}/{int(ambiguous.sum())}"
        ),
        "mean_executed_gain": mean,
        "sd_executed_gain": sd,
        "paired_t_lcb_97_5": lcb,
        "total_executed_gain": float(gains.sum()),
        "activated_mean_gain": (
            float(rows.loc[active, "paired_gain_vs_K2"].mean())
            if active_count
            else float("nan")
        ),
        "harmful_activation": (
            f"{int(harmful.sum())}/{active_count}"
        ),
        "harmful_activation_fraction": (
            int(harmful.sum()) / active_count
            if active_count
            else float("nan")
        ),
        "mean_selected_slots": float(rows["selected_slots"].mean()),
        "mean_incremental_action_cost_vs_K2": float(
            rows["incremental_action_cost_vs_K2"].mean()
        ),
        "gain_standard_error": (
            sd / math.sqrt(len(rows)) if math.isfinite(sd) else float("nan")
        ),
        "selected_action_counts": rows["selected_action"]
        .value_counts()
        .to_dict(),
    }


def calibration_ledger(
    actual: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any] | None, float | None]:
    selection = cfg["policy_transfer"]["selection"]
    ledger = []
    for threshold in cfg["policy_transfer"]["threshold_grid"]:
        rows = policy_rows(
            actual, "candidate-threshold", float(threshold), cfg
        )
        summary = summarize(rows, cfg)
        risk = (
            summary["truth_counts"]["NULL"]
            >= int(selection["minimum_null_families"])
            and summary["false_activation_cp_upper_99_5"]
            <= float(selection["risk_target"])
        )
        joint = (
            risk
            and summary["activation_coverage"]
            >= float(selection["minimum_activation_coverage"])
            and summary["positive_sensitivity_point"]
            >= float(selection["minimum_positive_sensitivity"])
            and summary[
                "positive_beneficial_action_sensitivity_point"
            ]
            >= float(
                selection[
                    "minimum_positive_beneficial_action_sensitivity"
                ]
            )
            and summary["mean_executed_gain"] > 0
            and summary["paired_t_lcb_97_5"] > 0
        )
        ledger.append(
            {
                "threshold": float(threshold),
                **{
                    key: summary[key]
                    for key in [
                        "n_families",
                        "false_activation_count",
                        "false_activation_cp_upper_99_5",
                        "activation_count",
                        "activation_coverage",
                        "positive_sensitivity_point",
                        "positive_beneficial_action_sensitivity_point",
                        "mean_executed_gain",
                        "paired_t_lcb_97_5",
                        "gain_standard_error",
                    ]
                },
                "n_null": summary["truth_counts"]["NULL"],
                "n_positive": summary["truth_counts"]["POSITIVE"],
                "selection_score_mean_minus_se": (
                    summary["mean_executed_gain"]
                    - summary["gain_standard_error"]
                ),
                "risk_eligible": risk,
                "joint_eligible": joint,
            }
        )
    frame = pd.DataFrame(ledger)
    joint_rows = frame.loc[frame["joint_eligible"]].to_dict("records")
    joint = (
        max(
            joint_rows,
            key=lambda row: (
                row["paired_t_lcb_97_5"],
                row["selection_score_mean_minus_se"],
                row["positive_beneficial_action_sensitivity_point"],
                row["positive_sensitivity_point"],
                row["activation_coverage"],
                -row["threshold"],
            ),
        )
        if joint_rows
        else None
    )
    risk_rows = frame.loc[frame["risk_eligible"]]
    risk_threshold = (
        float(risk_rows["threshold"].min()) if len(risk_rows) else None
    )
    return frame, joint, risk_threshold


def ranking_frame(
    ids: list[str], ranking: np.ndarray, compound_keys: list[str]
) -> pd.DataFrame:
    rows = []
    for depmap_id, order in zip(ids, ranking, strict=True):
        row: dict[str, Any] = {"depmap_id": depmap_id}
        for rank, index in enumerate(order, start=1):
            row[f"rank_{rank}_index"] = int(index)
            row[f"rank_{rank}_compound"] = compound_keys[int(index)]
        rows.append(row)
    return pd.DataFrame(rows)


def flatten_summary(summary: dict[str, Any]) -> dict[str, Any]:
    result = {
        key: value
        for key, value in summary.items()
        if not isinstance(value, dict)
    }
    for key, value in summary["truth_counts"].items():
        result[f"n_{key.lower()}"] = value
    return result


def run() -> dict[str, Any]:
    if OUTPUT.exists():
        raise HTE08Error(f"refusing to overwrite versioned output: {OUTPUT}")
    cfg, partition, features = load_inputs()
    ctrp_before = h5.tree_hash(CTRP_PROTECTED)
    categorical, numeric = feature_columns(features)
    features = features.sort_values("depmap_id", kind="mergesort").reset_index(
        drop=True
    )
    compound_keys = [item["compound_key"] for item in cfg["compounds"]]

    # Phase 1: only development outcome columns are opened.
    raw_dev = read_partition_outcomes(
        partition, cfg, "DEVELOPMENT"
    )
    complete_dev = raw_dev.dropna(axis=0, how="any")
    q25, q75 = np.quantile(
        complete_dev.to_numpy(dtype=float).ravel(), [0.25, 0.75]
    )
    scale = float(q75 - q25)
    if not math.isfinite(scale) or scale <= 0:
        raise HTE08Error(f"invalid development robust scale: {scale}")
    efficacy_dev = -complete_dev.to_numpy(dtype=float) / scale
    dev_features = (
        features.set_index("depmap_id")
        .reindex(complete_dev.index)
        .reset_index()
    )
    oof_response, response_transformer, response_model = (
        fit_response_ranker(
            dev_features, efficacy_dev, cfg, categorical, numeric
        )
    )
    dev_ranking = np.argsort(-oof_response, axis=1, kind="mergesort")
    values_dev = capacity_values(efficacy_dev, dev_ranking, cfg)
    action_policy = fit_action_policy(
        dev_features, values_dev, cfg, categorical, numeric
    )

    all_response_predictions, all_ranking = predict_rankings(
        features,
        response_transformer,
        response_model,
        categorical,
        numeric,
    )
    ranks = ranking_frame(
        features["depmap_id"].astype(str).tolist(),
        all_ranking,
        compound_keys,
    )
    all_scores = predict_candidates(
        features, action_policy, cfg, categorical, numeric
    )

    development_dir = OUTPUT / "development"
    development_dir.mkdir(parents=True, exist_ok=False)
    dev_oof = ranking_frame(
        dev_features["depmap_id"].astype(str).tolist(),
        dev_ranking,
        compound_keys,
    )
    for index, key in enumerate(compound_keys):
        dev_oof[f"measured_efficacy_{key}"] = efficacy_dev[:, index]
        dev_oof[f"oof_predicted_efficacy_{key}"] = oof_response[:, index]
    dev_oof.to_csv(
        development_dir / "development_oof_response_predictions.csv",
        index=False,
    )
    artifact_path = development_dir / "development_policy_artifact.joblib"
    joblib.dump(
        {
            "evidence_status": cfg["evidence_status"],
            "robust_scale_iqr": scale,
            "categorical_columns": categorical,
            "numeric_columns": numeric,
            "response_transformer": response_transformer,
            "response_model": response_model,
            "action_transformer": action_policy["transformer"],
            "action_value_model": action_policy["value_model"],
            "benefit_models": action_policy["benefit_models"],
            "feature_names": action_policy["feature_names"],
            "compound_keys": compound_keys,
            "config_sha256": sha256_file(CONFIG),
            "protocol_sha256": sha256_file(PROTOCOL),
        },
        artifact_path,
    )
    development_seal = {
        "schema": "OPAL_HTE08_PRISM23Q2_DEVELOPMENT_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_preassigned_development": int(
            partition["partition"].eq("DEVELOPMENT").sum()
        ),
        "n_complete_development": len(complete_dev),
        "robust_scale_iqr": scale,
        "development_columns_opened": sorted(complete_dev.index.tolist()),
        "calibration_columns_opened": 0,
        "locked_columns_opened": 0,
        "artifact_sha256": sha256_file(artifact_path),
        "development_oof_sha256": sha256_file(
            development_dir / "development_oof_response_predictions.csv"
        ),
        "config_sha256": sha256_file(CONFIG),
        "protocol_sha256": sha256_file(PROTOCOL),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }
    write_json(
        development_dir / "development_seal.json", development_seal
    )

    # Phase 2: development is sealed; calibration columns may now be opened.
    raw_calibration = read_partition_outcomes(
        partition, cfg, "CALIBRATION"
    )
    calibration_ids = raw_calibration.dropna(axis=0, how="any").index.tolist()
    calibration_rank = ranks.loc[
        ranks["depmap_id"].isin(calibration_ids)
    ].copy()
    calibration_scores = all_scores.loc[
        all_scores["depmap_id"].isin(calibration_ids)
    ].copy()
    calibration_actual = actual_frame(
        raw_calibration,
        scale,
        calibration_rank,
        calibration_scores,
        cfg,
    )
    ledger, joint, risk_threshold = calibration_ledger(
        calibration_actual, cfg
    )
    calibration_dir = OUTPUT / "calibration"
    calibration_dir.mkdir(parents=True, exist_ok=False)
    ledger.to_csv(
        calibration_dir / "calibration_threshold_ledger.csv", index=False
    )
    calibration_actual.to_csv(
        calibration_dir / "calibration_candidate_predictions.csv",
        index=False,
    )
    calibration_summary = {
        "schema": "OPAL_HTE08_PRISM23Q2_CALIBRATION_SUMMARY_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_preassigned_calibration": int(
            partition["partition"].eq("CALIBRATION").sum()
        ),
        "n_complete_calibration": len(calibration_actual),
        "truth_counts": calibration_actual[
            "truth_stratum_evaluation_only"
        ].value_counts().to_dict(),
        "joint_candidate_found": joint is not None,
        "selected_joint_row": joint,
        "selected_threshold": None if joint is None else joint["threshold"],
        "risk_only_threshold": risk_threshold,
        "locked_columns_opened": 0,
    }
    write_json(
        calibration_dir / "calibration_summary.json",
        calibration_summary,
    )

    # Phase 3: freeze every locked assignment before opening locked outcomes.
    locked_ids = partition.loc[
        partition["partition"].eq("LOCKED_EVALUATION"), "depmap_id"
    ].astype(str)
    locked_assignment = (
        all_scores.loc[all_scores["depmap_id"].isin(locked_ids)]
        .merge(ranks, on="depmap_id", how="left", validate="one_to_one")
        .sort_values("depmap_id", kind="mergesort")
        .reset_index(drop=True)
    )
    selected_threshold = None if joint is None else float(joint["threshold"])
    if selected_threshold is None:
        locked_assignment["active"] = False
        locked_assignment["selected_action"] = "K2"
        locked_assignment["fallback"] = True
    else:
        locked_assignment["active"] = (
            locked_assignment["candidate_action"].ne("K2")
            & locked_assignment["harm_screen_pass"].astype(bool)
            & locked_assignment["score"].gt(selected_threshold)
        )
        locked_assignment["selected_action"] = np.where(
            locked_assignment["active"],
            locked_assignment["candidate_action"],
            "K2",
        )
        locked_assignment["fallback"] = ~locked_assignment["active"]
    locked_assignment["selected_threshold"] = (
        "" if selected_threshold is None else selected_threshold
    )
    locked_assignment["produced_before_locked_outcome_opening"] = True
    assignment_dir = OUTPUT / "assignment"
    assignment_dir.mkdir(parents=True, exist_ok=False)
    assignment_path = (
        assignment_dir / "locked_policy_assignment_preoutcome.csv"
    )
    locked_assignment.to_csv(assignment_path, index=False)
    assignment_seal = {
        "schema": "OPAL_HTE08_PRISM23Q2_LOCKED_ASSIGNMENT_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_locked_assignments": len(locked_assignment),
        "selected_threshold": selected_threshold,
        "joint_candidate_found": joint is not None,
        "fallback_if_no_joint": "ALWAYS_K2",
        "locked_outcome_columns_opened_before_assignment": 0,
        "assignment_sha256": sha256_file(assignment_path),
        "development_artifact_sha256": sha256_file(artifact_path),
        "calibration_ledger_sha256": sha256_file(
            calibration_dir / "calibration_threshold_ledger.csv"
        ),
        "config_sha256": sha256_file(CONFIG),
        "protocol_sha256": sha256_file(PROTOCOL),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }
    write_json(
        assignment_dir / "locked_assignment_seal.json",
        assignment_seal,
    )

    # Phase 4: assignment is sealed; locked outcome columns may now be opened.
    raw_locked = read_partition_outcomes(
        partition, cfg, "LOCKED_EVALUATION"
    )
    complete_locked_ids = raw_locked.dropna(axis=0, how="any").index.tolist()
    locked_rank = ranks.loc[
        ranks["depmap_id"].isin(complete_locked_ids)
    ].copy()
    locked_scores = all_scores.loc[
        all_scores["depmap_id"].isin(complete_locked_ids)
    ].copy()
    locked_actual = actual_frame(
        raw_locked, scale, locked_rank, locked_scores, cfg
    )
    policy_specs = [
        ("always-K2", None, False),
        ("always-K4", None, False),
        ("harm-screened ENB tau=0", 0.0, False),
        ("harm-screened simple margin tau=0.01", 0.01, False),
        (
            "calibration risk-only gate",
            risk_threshold,
            risk_threshold is None,
        ),
        (
            "OPAL PRISM joint gate",
            selected_threshold,
            selected_threshold is None,
        ),
    ]
    family_results = []
    summaries = []
    for name, threshold, force_fallback in policy_specs:
        rows = policy_rows(
            locked_actual,
            name,
            threshold,
            cfg,
            force_fallback=force_fallback,
        )
        family_results.append(rows)
        summaries.append(summarize(rows, cfg))
    family_frame = pd.concat(family_results, ignore_index=True)
    evaluation_dir = OUTPUT / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=False)
    family_frame.to_csv(
        evaluation_dir / "locked_policy_family_results.csv", index=False
    )
    write_json(
        evaluation_dir / "locked_policy_metrics.json", summaries
    )
    pd.DataFrame([flatten_summary(item) for item in summaries]).to_csv(
        evaluation_dir / "locked_policy_metrics.csv", index=False
    )
    ctrp_after = h5.tree_hash(CTRP_PROTECTED)
    if ctrp_after != ctrp_before:
        raise HTE08Error("protected CTRP history changed during PRISM HTE08")
    run_summary = {
        "schema": "OPAL_HTE08_PRISM23Q2_LOCKED_EVALUATION_SUMMARY_V1",
        "status": (
            "LOCKED_JOINT_POLICY_EVALUATED"
            if joint is not None
            else "NO_CALIBRATION_JOINT_CANDIDATE_LOCKED_ALWAYS_K2"
        ),
        "evidence_status": cfg["evidence_status"],
        "public_archive_limitation": (
            "Analyst-side chronological lock of a public archive; not newly "
            "generated external data."
        ),
        "partition_counts": partition["partition"].value_counts().to_dict(),
        "complete_case_counts": {
            "DEVELOPMENT": len(complete_dev),
            "CALIBRATION": len(calibration_actual),
            "LOCKED_EVALUATION": len(locked_actual),
        },
        "robust_scale_iqr": scale,
        "calibration_truth_counts": calibration_summary["truth_counts"],
        "calibration_joint_candidate_found": joint is not None,
        "selected_threshold": selected_threshold,
        "risk_only_threshold": risk_threshold,
        "locked_truth_counts": locked_actual[
            "truth_stratum_evaluation_only"
        ].value_counts().to_dict(),
        "locked_policy_metrics": summaries,
        "assignment_was_frozen_before_locked_outcome_opening": True,
        "ctrp_conclusion_modified": False,
        "protected_ctrp_tree_sha256_before": ctrp_before,
        "protected_ctrp_tree_sha256_after": ctrp_after,
    }
    write_json(evaluation_dir / "run_summary.json", run_summary)
    manifest = {
        "schema": "OPAL_HTE08_PRISM23Q2_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": run_summary["status"],
        "config_sha256": sha256_file(CONFIG),
        "protocol_sha256": sha256_file(PROTOCOL),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
        "source_hashes": {
            "matrix": sha256_file(MATRIX),
            "partition": sha256_file(PARTITION),
            "partition_seal": sha256_file(PARTITION_SEAL),
            "features": sha256_file(FEATURES),
            "feature_manifest": sha256_file(FEATURE_MANIFEST),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "output_hashes": {
            str(path.relative_to(OUTPUT)): sha256_file(path)
            for path in sorted(
                item for item in OUTPUT.rglob("*") if item.is_file()
            )
            if path.name != "manifest.json"
        },
    }
    write_json(evaluation_dir / "manifest.json", manifest)
    return run_summary


def main() -> int:
    try:
        summary = run()
    except Exception as exc:
        print(
            f"HTE08 PRISM failure: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(summary, indent=2, default=h5.json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
