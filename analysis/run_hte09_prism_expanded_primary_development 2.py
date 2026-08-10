#!/usr/bin/env python3
"""Develop HTE09 on PRISM 23Q2 and seal 19Q4 pre-outcome assignments."""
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
PANEL = ROOT / "config/opal_hte09_prism_expanded_panel_v1.json"
POLICY = ROOT / "config/opal_hte09_prism_expanded_policy_v1.json"
PROTOCOL = (
    ROOT / "protocol/OPAL_HTE09_PRISM_EXPANDED_ENDPOINT_LOCK_PROTOCOL_V1.md"
)
PANEL_SEAL = ROOT / "governance/OPAL_HTE09_PRISM_EXPANDED_PANEL_SEAL_V1.json"
FEATURES = (
    ROOT
    / "external_data/hte/PRISM19Q4_secondary/derived/"
    "prism_hte09_expanded_ccle_features.csv"
)
FEATURE_MANIFEST = (
    ROOT
    / "external_data/hte/PRISM19Q4_secondary/reports/"
    "hte09_expanded_feature_manifest.json"
)
PRIMARY_MATRIX = (
    ROOT
    / "external_data/hte/PRISM23Q2/raw/"
    "Repurposing_Public_23Q2_Extended_Primary_Data_Matrix.csv"
)
PRIMARY_PARTITION = ROOT / "governance/OPAL_HTE08_PRISM23Q2_PARTITION_V1.csv"
SECONDARY_REGISTRY = (
    ROOT / "governance/OPAL_HTE09_PRISM_SECONDARY_CELL_REGISTRY_V1.csv"
)
SECONDARY_OUTCOME = (
    ROOT
    / "external_data/hte/PRISM19Q4_secondary/raw/"
    "secondary-screen-dose-response-curve-parameters.csv"
)
OUTPUT = ROOT / "outputs/opal_hte09_prism_expanded_primary_development_v1"
ASSIGNMENT = ROOT / "outputs/opal_hte09_prism_expanded_secondary_assignment_v1"
SEED = 2026072909
ACTION_ORDER = ("K1", "K2", "K4")
ACTION_INDEX = {action: index for index, action in enumerate(ACTION_ORDER)}


class HTE09Error(RuntimeError):
    """Fail-closed HTE09 development error."""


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


def load_inputs() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame]:
    if SECONDARY_OUTCOME.exists():
        raise HTE09Error(
            "secondary outcome already present; refusing pre-outcome development"
        )
    panel = json.loads(PANEL.read_text())
    policy = json.loads(POLICY.read_text())
    seal = json.loads(PANEL_SEAL.read_text())
    manifest = json.loads(FEATURE_MANIFEST.read_text())
    if (
        seal["panel_sha256"] != sha256_file(PANEL)
        or seal["secondary_outcome_body_rows_read"] != 0
        or manifest["outcome_values_used"]
        or manifest["output_sha256"] != sha256_file(FEATURES)
        or manifest["panel_sha256"] != sha256_file(PANEL)
    ):
        raise HTE09Error("pre-outcome governance chain is invalid")
    partition = pd.read_csv(
        PRIMARY_PARTITION, dtype=str, keep_default_na=False
    )
    features = pd.read_csv(
        FEATURES, dtype={"depmap_id": str}, keep_default_na=False
    )
    secondary = pd.read_csv(
        SECONDARY_REGISTRY, dtype=str, keep_default_na=False
    )
    if (
        len(panel["compounds"]) != 48
        or len(partition) != 919
        or len(secondary) != 568
        or features["depmap_id"].duplicated().any()
        or not set(partition["depmap_id"]).issubset(set(features["depmap_id"]))
        or not set(secondary["depmap_id"]).issubset(set(features["depmap_id"]))
    ):
        raise HTE09Error("input registry mismatch")
    return panel, policy, partition, features


def read_primary_outcomes(
    panel: dict[str, Any], partition: pd.DataFrame
) -> pd.DataFrame:
    ids = partition["depmap_id"].astype(str).tolist()
    header = pd.read_csv(PRIMARY_MATRIX, nrows=0).columns.astype(str).tolist()
    if not set(ids).issubset(header):
        raise HTE09Error("primary IDs missing from matrix")
    identifier = header[0]
    frame = pd.read_csv(PRIMARY_MATRIX, usecols=[identifier, *ids])
    profiles = [
        str(item["primary_matrix_profile_id"]) for item in panel["compounds"]
    ]
    frame[identifier] = frame[identifier].astype(str)
    selected = frame.loc[frame[identifier].isin(profiles)].copy()
    if (
        len(selected) != 48
        or selected[identifier].duplicated().any()
        or set(selected[identifier]) != set(profiles)
    ):
        raise HTE09Error("expanded primary panel is incomplete")
    selected = selected.set_index(identifier).reindex(profiles)
    outcomes = selected.T.apply(pd.to_numeric, errors="coerce")
    outcomes.index = outcomes.index.astype(str)
    outcomes.index.name = "depmap_id"
    outcomes.columns = [
        str(item["compound_key"]) for item in panel["compounds"]
    ]
    return outcomes


def feature_columns(
    features: pd.DataFrame, policy: dict[str, Any]
) -> tuple[list[str], list[str]]:
    categorical = [
        item
        for item in policy["feature_set"]["categorical"]
        if item in features.columns
    ]
    numeric = [
        column
        for column in features.columns
        if column.startswith("drug__")
        or column.endswith("_profile_available")
    ]
    if len(categorical) != len(policy["feature_set"]["categorical"]) or len(
        numeric
    ) < 290:
        raise HTE09Error(
            f"unexpected features: {len(categorical)} categorical, "
            f"{len(numeric)} numeric"
        )
    return categorical, numeric


def feature_frame(
    data: pd.DataFrame, categorical: list[str], numeric: list[str]
) -> pd.DataFrame:
    frame = data[[*categorical, *numeric]].copy()
    for column in categorical:
        frame[column] = frame[column].astype(str).replace("", "<MISSING>")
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


def response_model(policy: dict[str, Any], seed: int) -> ExtraTreesRegressor:
    cfg = policy["response_ranker"]
    return ExtraTreesRegressor(
        n_estimators=int(cfg["n_estimators"]),
        min_samples_leaf=int(cfg["min_samples_leaf"]),
        max_features=float(cfg["max_features"]),
        random_state=int(seed),
        n_jobs=1,
    )


def gain_model(policy: dict[str, Any], seed: int) -> ExtraTreesRegressor:
    cfg = policy["authorization_model"]
    return ExtraTreesRegressor(
        n_estimators=int(cfg["gain_model_n_estimators"]),
        min_samples_leaf=int(cfg["gain_model_min_samples_leaf"]),
        max_features=float(cfg["gain_model_max_features"]),
        random_state=int(seed),
        n_jobs=1,
    )


def normalized_efficacy(
    outcomes: pd.DataFrame, minimum_finite: int, iqr_floor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = outcomes.to_numpy(dtype=float)
    finite_count = np.isfinite(values).sum(axis=1)
    medians = np.nanmedian(values, axis=1)
    q75 = np.nanpercentile(values, 75, axis=1)
    q25 = np.nanpercentile(values, 25, axis=1)
    iqr = q75 - q25
    valid = (
        (finite_count >= int(minimum_finite))
        & np.isfinite(medians)
        & np.isfinite(iqr)
        & (iqr > float(iqr_floor))
    )
    efficacy = (medians[:, None] - values) / iqr[:, None]
    efficacy[~valid, :] = np.nan
    return efficacy, valid, finite_count


def fit_response_ranker(
    development: pd.DataFrame,
    efficacy: np.ndarray,
    policy: dict[str, Any],
    categorical: list[str],
    numeric: list[str],
) -> tuple[np.ndarray, ColumnTransformer, ExtraTreesRegressor, np.ndarray]:
    complete = np.isfinite(efficacy).all(axis=1)
    data = development.loc[complete].reset_index(drop=True)
    targets = efficacy[complete]
    if len(data) < 180:
        raise HTE09Error(f"only {len(data)} complete development families")
    families = data["depmap_id"].astype(str).tolist()
    strata = data["oncotree_lineage"].astype(str).tolist()
    folds = h5.stable_folds(
        families, strata, 5, "OPAL_HTE09_PRISM_RESPONSE_OOF_V1"
    )
    oof = np.full_like(targets, np.nan, dtype=float)
    for fold in range(5):
        train = folds != fold
        test = folds == fold
        transformer = make_transformer(categorical, numeric)
        x_train = np.asarray(
            transformer.fit_transform(
                feature_frame(data.loc[train], categorical, numeric)
            ),
            dtype=float,
        )
        x_test = np.asarray(
            transformer.transform(
                feature_frame(data.loc[test], categorical, numeric)
            ),
            dtype=float,
        )
        model = response_model(policy, stable_seed("response", fold))
        model.fit(x_train, targets[train])
        oof[test] = model.predict(x_test)
    if not np.isfinite(oof).all():
        raise HTE09Error("incomplete OOF response predictions")
    transformer = make_transformer(categorical, numeric)
    x_all = np.asarray(
        transformer.fit_transform(
            feature_frame(data, categorical, numeric)
        ),
        dtype=float,
    )
    model = response_model(policy, stable_seed("response", "full"))
    model.fit(x_all, targets)
    return oof, transformer, model, complete


def predict_rankings(
    data: pd.DataFrame,
    transformer: ColumnTransformer,
    model: ExtraTreesRegressor,
    categorical: list[str],
    numeric: list[str],
    compounds: list[str],
) -> tuple[np.ndarray, pd.DataFrame]:
    x = np.asarray(
        transformer.transform(feature_frame(data, categorical, numeric)),
        dtype=float,
    )
    predictions = np.asarray(model.predict(x), dtype=float)
    ranking = np.argsort(-predictions, axis=1, kind="mergesort")
    rows: list[dict[str, Any]] = []
    for i, depmap_id in enumerate(data["depmap_id"].astype(str)):
        row: dict[str, Any] = {"depmap_id": depmap_id}
        for rank in range(4):
            index = int(ranking[i, rank])
            row[f"rank_{rank + 1}_index"] = index
            row[f"rank_{rank + 1}_compound"] = compounds[index]
            row[f"rank_{rank + 1}_predicted_efficacy"] = float(
                predictions[i, index]
            )
        rows.append(row)
    return predictions, pd.DataFrame(rows)


def capacity_values(
    efficacy: np.ndarray, ranking: np.ndarray, panel: dict[str, Any]
) -> np.ndarray:
    result = np.empty((len(efficacy), 3), dtype=float)
    slots = panel["actions"]["slots"]
    lam = float(panel["outcome_contract"]["lambda_after_scaling"])
    for action_index, action in enumerate(ACTION_ORDER):
        count = int(slots[action])
        chosen = np.take_along_axis(efficacy, ranking[:, :count], axis=1)
        result[:, action_index] = (
            np.nanmax(chosen, axis=1) - lam * (count - 1)
        )
    return result


def fit_authorization(
    development: pd.DataFrame,
    gain: np.ndarray,
    policy: dict[str, Any],
    categorical: list[str],
    numeric: list[str],
    g0: float,
) -> dict[str, Any]:
    transformer = make_transformer(categorical, numeric)
    x = np.asarray(
        transformer.fit_transform(
            feature_frame(development, categorical, numeric)
        ),
        dtype=float,
    )
    regressor = gain_model(policy, stable_seed("authorization_gain"))
    regressor.fit(x, gain)
    labels = (gain > g0 + 1e-12).astype(int)
    unique = np.unique(labels)
    classifier = None
    constant = None
    if len(unique) == 1:
        constant = float(unique[0])
    else:
        cfg = policy["authorization_model"]
        classifier = LogisticRegression(
            C=float(cfg["benefit_classifier_C"]),
            class_weight=str(cfg["benefit_classifier_class_weight"]),
            max_iter=3000,
            random_state=stable_seed("authorization_benefit"),
            solver="lbfgs",
        )
        classifier.fit(x, labels)
    return {
        "transformer": transformer,
        "gain_model": regressor,
        "benefit_classifier": classifier,
        "constant_benefit_probability": constant,
        "training_label_counts": {
            str(item): int((labels == item).sum()) for item in unique
        },
        "feature_names": transformer.get_feature_names_out()
        .astype(str)
        .tolist(),
    }


def predict_candidates(
    data: pd.DataFrame,
    authorization: dict[str, Any],
    policy: dict[str, Any],
    categorical: list[str],
    numeric: list[str],
) -> pd.DataFrame:
    x = np.asarray(
        authorization["transformer"].transform(
            feature_frame(data, categorical, numeric)
        ),
        dtype=float,
    )
    predicted_gain = np.asarray(
        authorization["gain_model"].predict(x), dtype=float
    )
    classifier = authorization["benefit_classifier"]
    if classifier is None:
        probability = np.full(
            len(data),
            float(authorization["constant_benefit_probability"]),
            dtype=float,
        )
    else:
        classes = classifier.classes_.astype(int).tolist()
        probability = classifier.predict_proba(x)[:, classes.index(1)]
    harm = 1.0 - probability
    cap = float(
        policy["authorization_model"]["maximum_candidate_harm_probability"]
    )
    pass_screen = (predicted_gain > 0) & (harm <= cap)
    return pd.DataFrame(
        {
            "depmap_id": data["depmap_id"].astype(str).to_numpy(),
            "candidate_action": np.where(pass_screen, "K4", "K2"),
            "raw_predicted_gain_vs_K2": predicted_gain,
            "candidate_benefit_probability": probability,
            "candidate_harm_probability": harm,
            "harm_screen_pass": pass_screen,
            "score": np.where(pass_screen, predicted_gain, 0.0),
        }
    )


def actual_frame(
    outcomes: pd.DataFrame,
    rankings: pd.DataFrame,
    candidates: pd.DataFrame,
    panel: dict[str, Any],
    minimum_finite: int,
) -> pd.DataFrame:
    ordered_ids = outcomes.index.astype(str)
    rank_frame = rankings.set_index("depmap_id").reindex(ordered_ids)
    candidate_frame = candidates.set_index("depmap_id").reindex(ordered_ids)
    if rank_frame.isna().any().any() or candidate_frame.isna().any().any():
        raise HTE09Error("prediction/outcome alignment failed")
    efficacy, valid, finite_count = normalized_efficacy(
        outcomes,
        minimum_finite,
        float(panel["outcome_contract"]["within_cell_iqr_floor"]),
    )
    ranking = rank_frame[
        [f"rank_{index}_index" for index in range(1, 5)]
    ].to_numpy(dtype=int)
    top4 = np.take_along_axis(efficacy, ranking, axis=1)
    valid &= np.isfinite(top4).all(axis=1)
    if not valid.any():
        raise HTE09Error("no evaluable primary families")
    values = capacity_values(efficacy[valid], ranking[valid], panel)
    kept_ids = ordered_ids[valid]
    output = candidate_frame.reindex(kept_ids).reset_index()
    output["n_finite_panel_outcomes"] = finite_count[valid]
    output["measured_value_K1"] = values[:, 0]
    output["measured_value_K2"] = values[:, 1]
    output["measured_value_K4"] = values[:, 2]
    headroom = values.max(axis=1) - values[:, ACTION_INDEX["K2"]]
    g0 = float(panel["outcome_contract"]["g0_after_scaling"])
    g1 = float(panel["outcome_contract"]["g1_after_scaling"])
    output["oracle_headroom_evaluation_only"] = headroom
    output["truth_stratum_evaluation_only"] = np.where(
        headroom <= g0 + 1e-12,
        "NULL",
        np.where(headroom >= g1 - 1e-12, "POSITIVE", "AMBIGUOUS"),
    )
    for rank in range(1, 5):
        output[f"rank_{rank}_compound"] = rank_frame.reindex(kept_ids)[
            f"rank_{rank}_compound"
        ].to_numpy()
    return output


def policy_rows(
    actual: pd.DataFrame,
    policy_name: str,
    threshold: float | None,
    panel: dict[str, Any],
    force_fallback: bool = False,
) -> pd.DataFrame:
    rows = []
    slots = panel["actions"]["slots"]
    lam = float(panel["outcome_contract"]["lambda_after_scaling"])
    for record in actual.to_dict("records"):
        if policy_name == "always-K2" or force_fallback:
            selected = "K2"
        elif policy_name == "always-K4":
            selected = "K4"
        elif policy_name == "always-K1":
            selected = "K1"
        else:
            if threshold is None:
                raise HTE09Error("candidate threshold is missing")
            active = (
                record["candidate_action"] == "K4"
                and bool(record["harm_screen_pass"])
                and float(record["score"]) > float(threshold)
            )
            selected = "K4" if active else "K2"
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
    lcb = mean - float(student_t.ppf(1 - alpha, len(values) - 1)) * (
        sd / math.sqrt(len(values))
    )
    return mean, sd, float(lcb)


def summarize(rows: pd.DataFrame, policy: dict[str, Any]) -> dict[str, Any]:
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
    alpha = float(policy["selection"]["risk_alpha"])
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
        "false_activation_cp_upper_99_5": cp_upper(false, n_null, alpha),
        "activation": f"{active_count}/{len(rows)}",
        "activation_count": active_count,
        "activation_coverage": active_count / len(rows),
        "fallback_frequency": 1 - active_count / len(rows),
        "positive_sensitivity": f"{positive_active}/{n_positive}",
        "positive_sensitivity_point": (
            positive_active / n_positive if n_positive else float("nan")
        ),
        "positive_beneficial_action": f"{positive_beneficial}/{n_positive}",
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
        "harmful_activation": f"{int(harmful.sum())}/{active_count}",
        "harmful_activation_fraction": (
            int(harmful.sum()) / active_count
            if active_count
            else float("nan")
        ),
        "selected_action_counts": rows["selected_action"]
        .value_counts()
        .to_dict(),
    }


def calibration_ledger(
    actual: pd.DataFrame,
    panel: dict[str, Any],
    policy: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any] | None, float | None]:
    selection = policy["selection"]
    ledger = []
    for threshold in policy["threshold_grid"]:
        rows = policy_rows(
            actual, "candidate-threshold", float(threshold), panel
        )
        summary = summarize(rows, policy)
        risk = (
            summary["truth_counts"]["NULL"]
            >= int(selection["minimum_null_families"])
            and summary["false_activation_cp_upper_99_5"]
            <= float(selection["risk_target"])
        )
        sensitivity = summary["positive_sensitivity_point"]
        beneficial_sensitivity = summary[
            "positive_beneficial_action_sensitivity_point"
        ]
        joint = (
            risk
            and summary["activation_coverage"]
            >= float(selection["minimum_activation_coverage"])
            and math.isfinite(sensitivity)
            and sensitivity >= float(selection["minimum_positive_sensitivity"])
            and math.isfinite(beneficial_sensitivity)
            and beneficial_sensitivity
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
                "risk_eligible": risk,
                "joint_eligible": joint,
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
                    ]
                },
            }
        )
    frame = pd.DataFrame(ledger)
    eligible = frame.loc[frame["joint_eligible"]].copy()
    if eligible.empty:
        return frame, None, None
    eligible = eligible.sort_values(
        [
            "paired_t_lcb_97_5",
            "positive_beneficial_action_sensitivity_point",
            "false_activation_cp_upper_99_5",
            "threshold",
        ],
        ascending=[False, False, True, False],
        kind="mergesort",
    )
    chosen = eligible.iloc[0].to_dict()
    return frame, chosen, float(chosen["threshold"])


def main() -> int:
    if OUTPUT.exists() or ASSIGNMENT.exists():
        print("refusing to overwrite versioned HTE09 outputs", file=sys.stderr)
        return 1
    panel, policy, partition, features = load_inputs()
    OUTPUT.mkdir(parents=True)
    ASSIGNMENT.mkdir(parents=True)

    outcomes = read_primary_outcomes(panel, partition)
    feature_index = features.set_index("depmap_id")
    categorical, numeric = feature_columns(features, policy)
    compounds = [str(item["compound_key"]) for item in panel["compounds"]]
    iqr_floor = float(panel["outcome_contract"]["within_cell_iqr_floor"])

    dev_ids = partition.loc[
        partition["partition"].eq("DEVELOPMENT"), "depmap_id"
    ].astype(str)
    cal_ids = partition.loc[
        partition["partition"].eq("CALIBRATION"), "depmap_id"
    ].astype(str)
    diagnostic_ids = partition.loc[
        partition["partition"].eq("LOCKED_EVALUATION"), "depmap_id"
    ].astype(str)
    dev_features = feature_index.reindex(dev_ids).reset_index()
    cal_features = feature_index.reindex(cal_ids).reset_index()
    diagnostic_features = feature_index.reindex(diagnostic_ids).reset_index()

    dev_outcomes = outcomes.reindex(dev_ids)
    dev_efficacy, _, _ = normalized_efficacy(
        dev_outcomes, 48, iqr_floor
    )
    oof_predictions, response_transformer, response_estimator, complete = (
        fit_response_ranker(
            dev_features,
            dev_efficacy,
            policy,
            categorical,
            numeric,
        )
    )
    complete_dev = dev_features.loc[complete].reset_index(drop=True)
    complete_efficacy = dev_efficacy[complete]
    oof_ranking = np.argsort(-oof_predictions, axis=1, kind="mergesort")
    dev_values = capacity_values(complete_efficacy, oof_ranking, panel)
    dev_gain = (
        dev_values[:, ACTION_INDEX["K4"]]
        - dev_values[:, ACTION_INDEX["K2"]]
    )
    authorization = fit_authorization(
        complete_dev,
        dev_gain,
        policy,
        categorical,
        numeric,
        float(panel["outcome_contract"]["g0_after_scaling"]),
    )

    _, cal_rankings = predict_rankings(
        cal_features,
        response_transformer,
        response_estimator,
        categorical,
        numeric,
        compounds,
    )
    cal_candidates = predict_candidates(
        cal_features, authorization, policy, categorical, numeric
    )
    cal_actual = actual_frame(
        outcomes.reindex(cal_ids),
        cal_rankings,
        cal_candidates,
        panel,
        int(policy["primary_development"]["evaluation_requires_at_least_40_of_48_outcomes"])
        * 40,
    )
    ledger, chosen, threshold = calibration_ledger(
        cal_actual, panel, policy
    )
    fallback = chosen is None
    calibrated_rows = policy_rows(
        cal_actual,
        "opal-hte09",
        threshold,
        panel,
        force_fallback=fallback,
    )
    calibration_summary = summarize(calibrated_rows, policy)
    calibration_summary["fallback_due_to_no_joint_candidate"] = fallback
    calibration_summary["chosen_threshold"] = threshold

    _, diagnostic_rankings = predict_rankings(
        diagnostic_features,
        response_transformer,
        response_estimator,
        categorical,
        numeric,
        compounds,
    )
    diagnostic_candidates = predict_candidates(
        diagnostic_features, authorization, policy, categorical, numeric
    )
    diagnostic_actual = actual_frame(
        outcomes.reindex(diagnostic_ids),
        diagnostic_rankings,
        diagnostic_candidates,
        panel,
        40,
    )
    diagnostic_rows = policy_rows(
        diagnostic_actual,
        "opal-hte09",
        threshold,
        panel,
        force_fallback=fallback,
    )
    diagnostic_summaries = {
        "opal_hte09": summarize(diagnostic_rows, policy),
        "always_K2": summarize(
            policy_rows(diagnostic_actual, "always-K2", None, panel), policy
        ),
        "always_K4": summarize(
            policy_rows(diagnostic_actual, "always-K4", None, panel), policy
        ),
        "always_K1": summarize(
            policy_rows(diagnostic_actual, "always-K1", None, panel), policy
        ),
        "evidence_status": (
            "ADAPTIVE_PRIMARY_DIAGNOSTIC_NOT_AN_INDEPENDENT_LOCK"
        ),
    }

    secondary = pd.read_csv(
        SECONDARY_REGISTRY, dtype=str, keep_default_na=False
    )
    secondary_features = feature_index.reindex(
        secondary["depmap_id"].astype(str)
    ).reset_index()
    _, secondary_rankings = predict_rankings(
        secondary_features,
        response_transformer,
        response_estimator,
        categorical,
        numeric,
        compounds,
    )
    secondary_candidates = predict_candidates(
        secondary_features, authorization, policy, categorical, numeric
    )
    assignments = secondary_rankings.merge(
        secondary_candidates, on="depmap_id", validate="1:1"
    )
    if fallback:
        assignments["selected_action"] = "K2"
        assignments["active"] = False
        assignments["fallback"] = True
    else:
        active = (
            assignments["candidate_action"].eq("K4")
            & assignments["harm_screen_pass"].astype(bool)
            & assignments["score"].gt(float(threshold))
        )
        assignments["selected_action"] = np.where(active, "K4", "K2")
        assignments["active"] = active
        assignments["fallback"] = ~active
    assignments["frozen_threshold"] = (
        "" if threshold is None else float(threshold)
    )
    assignments["policy_fallback_due_to_no_joint_candidate"] = fallback
    assignments["outcome_values_used"] = False
    assignments["secondary_outcome_file_present_at_assignment"] = False
    assignments["assignment_order"] = range(len(assignments))
    if (
        len(assignments) != 568
        or assignments["depmap_id"].duplicated().any()
        or assignments[
            [f"rank_{index}_compound" for index in range(1, 5)]
        ]
        .isna()
        .any()
        .any()
    ):
        raise HTE09Error("invalid secondary assignments")

    ledger.to_csv(OUTPUT / "calibration_threshold_ledger.csv", index=False)
    calibrated_rows.to_csv(OUTPUT / "calibration_policy_rows.csv", index=False)
    diagnostic_rows.to_csv(
        OUTPUT / "primary_adaptive_diagnostic_policy_rows.csv", index=False
    )
    cal_rankings.to_csv(OUTPUT / "calibration_rankings.csv", index=False)
    diagnostic_rankings.to_csv(
        OUTPUT / "primary_adaptive_diagnostic_rankings.csv", index=False
    )
    assignments.to_csv(
        ASSIGNMENT / "secondary_preoutcome_assignments.csv", index=False
    )
    write_json(OUTPUT / "calibration_summary.json", calibration_summary)
    write_json(
        OUTPUT / "primary_adaptive_diagnostic_summaries.json",
        diagnostic_summaries,
    )
    model_bundle = {
        "response_transformer": response_transformer,
        "response_estimator": response_estimator,
        "authorization": authorization,
        "categorical_features": categorical,
        "numeric_features": numeric,
        "compound_order": compounds,
        "threshold": threshold,
        "fallback": fallback,
    }
    joblib.dump(model_bundle, OUTPUT / "hte09_frozen_model.joblib")

    development_manifest = {
        "schema": "OPAL_HTE09_PRISM_PRIMARY_DEVELOPMENT_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_status": (
            "ADAPTIVE_23Q2_PRIMARY_DEVELOPMENT_NO_SECONDARY_OUTCOMES_USED"
        ),
        "n_development_registry": len(dev_ids),
        "n_development_complete_48": int(complete.sum()),
        "n_calibration_evaluable": len(cal_actual),
        "n_primary_diagnostic_evaluable": len(diagnostic_actual),
        "development_gain_truth_counts": {
            "K4_gain_gt_g0": int(
                (
                    dev_gain
                    > float(panel["outcome_contract"]["g0_after_scaling"])
                ).sum()
            ),
            "K4_gain_nonpositive": int((dev_gain <= 0).sum()),
        },
        "authorization_training_label_counts": authorization[
            "training_label_counts"
        ],
        "calibration_joint_candidate_found": not fallback,
        "chosen_threshold": threshold,
        "calibration_summary": calibration_summary,
        "primary_adaptive_diagnostic_summaries": diagnostic_summaries,
        "secondary_outcome_file_present": False,
        "secondary_outcome_body_rows_read": 0,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "input_hashes": {
            "panel": sha256_file(PANEL),
            "policy": sha256_file(POLICY),
            "protocol": sha256_file(PROTOCOL),
            "panel_seal": sha256_file(PANEL_SEAL),
            "features": sha256_file(FEATURES),
            "feature_manifest": sha256_file(FEATURE_MANIFEST),
            "primary_matrix": sha256_file(PRIMARY_MATRIX),
            "primary_partition": sha256_file(PRIMARY_PARTITION),
            "secondary_registry": sha256_file(SECONDARY_REGISTRY),
        },
        "output_hashes": {
            path.name: sha256_file(path)
            for path in sorted(OUTPUT.iterdir())
            if path.is_file()
        },
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }
    write_json(OUTPUT / "development_manifest.json", development_manifest)

    assignment_seal = {
        "schema": "OPAL_HTE09_PRISM_SECONDARY_ASSIGNMENT_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_assignments": len(assignments),
        "selected_action_counts": assignments["selected_action"]
        .value_counts()
        .to_dict(),
        "candidate_action_counts": assignments["candidate_action"]
        .value_counts()
        .to_dict(),
        "chosen_threshold": threshold,
        "fallback_due_to_no_joint_candidate": fallback,
        "secondary_outcome_file_present_at_seal": False,
        "secondary_outcome_body_rows_read": 0,
        "reserved_secondary_file_id": 20237739,
        "reserved_secondary_official_md5": (
            "e629b9d505ad3d6bf65fde96f1c54bee"
        ),
        "assignments_sha256": sha256_file(
            ASSIGNMENT / "secondary_preoutcome_assignments.csv"
        ),
        "model_sha256": sha256_file(OUTPUT / "hte09_frozen_model.joblib"),
        "development_manifest_sha256": sha256_file(
            OUTPUT / "development_manifest.json"
        ),
        "panel_sha256": sha256_file(PANEL),
        "policy_sha256": sha256_file(POLICY),
        "protocol_sha256": sha256_file(PROTOCOL),
        "feature_manifest_sha256": sha256_file(FEATURE_MANIFEST),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }
    write_json(ASSIGNMENT / "assignment_seal.json", assignment_seal)
    print(json.dumps(assignment_seal, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
