#!/usr/bin/env python3
"""Adaptive retrospective nested evaluation of CTRP policy v4.

HTE07 adds outcome-independent action-specific target/pathway biology and a
fold-fitted harmful-action screen.  It was designed after inspecting HTE06 and
therefore cannot support an independent-lock or confirmatory claim.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import run_hte05_ctrp_v2_retrospective as h5


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    ROOT / "config" / "opal_hte07_ctrp_action_biology_policy_v4.json"
)
PROTOCOL = (
    ROOT
    / "protocol"
    / "OPAL_HTE07_CTRP_ACTION_BIOLOGY_POLICY_V4_PROTOCOL_V1.md"
)
DEFAULT_OUTPUT = (
    ROOT / "outputs" / "opal_hte07_ctrp_action_biology_policy_v4_nested_cv_v2"
)
HTE05_PROTECTED = [
    ROOT / "analysis" / "run_hte05_ctrp_v2_retrospective.py",
    ROOT / "config" / "opal_hte05_ctrp_retrospective_policy_v2.json",
    ROOT
    / "protocol"
    / "OPAL_HTE05_CTRP_RETROSPECTIVE_POLICY_V2_PROTOCOL_V1.md",
    ROOT / "outputs" / "opal_hte05_ctrp_v2_retrospective_nested_cv_v1",
]
HTE06_PROTECTED = [
    ROOT / "analysis" / "run_hte06_ctrp_molecular_policy_v3.py",
    ROOT / "analysis" / "prepare_hte06_depmap24q4_features.py",
    ROOT / "config" / "opal_hte06_ctrp_molecular_policy_v3.json",
    ROOT
    / "protocol"
    / "OPAL_HTE06_CTRP_MOLECULAR_POLICY_V3_PROTOCOL_V1.md",
    ROOT / "run_opal_hte06_ctrp_molecular_policy_v3.sh",
    ROOT / "outputs" / "opal_hte06_ctrp_molecular_policy_v3_nested_cv_v1",
]

ACTION_ORDER = h5.ACTION_ORDER
ACTION_INDEX = h5.ACTION_INDEX
ORIGINAL_POLICY_FAMILY_ROWS = h5.policy_family_rows
ORIGINAL_SUMMARIZE_POLICY_ROWS = h5.summarize_policy_rows


class HTE07Error(RuntimeError):
    """Fail-closed HTE07 action-biology error."""


@dataclass
class BenefitProbabilityModel:
    estimator: Any | None
    constant_probability: float | None

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            if self.constant_probability is None:
                raise HTE07Error("invalid constant benefit model")
            return np.full(len(matrix), self.constant_probability, dtype=float)
        classes = self.estimator.classes_.astype(int).tolist()
        probabilities = np.asarray(
            self.estimator.predict_proba(matrix), dtype=float
        )
        return probabilities[:, classes.index(1)]


@dataclass
class HTE07FittedPolicy:
    spec: h5.ModelSpec
    transformer: ColumnTransformer
    value_model: Any
    benefit_models: dict[str, BenefitProbabilityModel]
    categorical_columns: list[str]
    numeric_columns: list[str]
    feature_names: list[str]
    lambda_value: float


def resolve_feature_columns(
    data: pd.DataFrame, cfg: dict[str, Any], feature_set: str
) -> tuple[list[str], list[str]]:
    base = cfg["metadata_template"]
    categorical = list(base["categorical"])
    numeric = list(base["numeric"])
    feature_cfg = cfg["feature_sets"][feature_set]
    columns = data.columns.astype(str).tolist()

    target_gene = [
        column
        for column in columns
        if column.startswith("cpd_")
        and any(
            marker in column
            for marker in (
                "__expression__",
                "__copy_number__",
                "__damaging__",
                "__hotspot__",
            )
        )
    ]
    target_aggregate = [
        column
        for column in columns
        if column.startswith("cpd_") and "__target_" in column
    ]
    pathway = [
        column
        for column in columns
        if column.startswith("cpd_")
        and (
            "__pathway__" in column
            or column.endswith("__pathway_mean")
            or column.endswith("__pathway_max")
        )
    ]
    rank_target = [
        column
        for column in columns
        if column.startswith("rank") and "__target_" in column
    ]
    rank_pathway = [
        column
        for column in columns
        if column.startswith("rank") and "__pathway_" in column
    ]
    if feature_cfg["include_target_gene_features"]:
        numeric.extend(target_gene)
    if feature_cfg["include_target_aggregate_features"]:
        numeric.extend(target_aggregate)
    if feature_cfg["include_pathway_features"]:
        numeric.extend(pathway)
    if feature_cfg["include_rank_aligned_target_features"]:
        numeric.extend(rank_target)
    if feature_cfg["include_rank_aligned_pathway_features"]:
        numeric.extend(rank_pathway)
    numeric = list(dict.fromkeys(numeric))
    missing = [
        column
        for column in [*categorical, *numeric]
        if column not in data.columns
    ]
    if missing:
        raise HTE07Error(f"missing configured action-biology features: {missing}")
    if feature_set != "RANK_METADATA_CONTROL" and not target_gene:
        raise HTE07Error("target feature discovery returned no columns")
    if feature_set == "RANK_TARGET_PATHWAY" and not pathway:
        raise HTE07Error("pathway feature discovery returned no columns")
    return categorical, numeric


def feature_frame(
    data: pd.DataFrame,
    categorical: list[str],
    numeric: list[str],
) -> pd.DataFrame:
    frame = data[[*categorical, *numeric]].copy()
    for column in categorical:
        frame[column] = frame[column].astype(str)
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def make_transformer(
    categorical: list[str], numeric: list[str]
) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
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
                    steps=[
                        (
                            "impute",
                            SimpleImputer(
                                strategy="median",
                                keep_empty_features=True,
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def fit_benefit_model(
    matrix: np.ndarray,
    labels: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> BenefitProbabilityModel:
    labels = np.asarray(labels, dtype=int)
    unique = np.unique(labels)
    if len(unique) == 1:
        return BenefitProbabilityModel(
            estimator=None,
            constant_probability=float(unique[0]),
        )
    model_cfg = cfg["model_grid"]["harm_classifier"]
    estimator = LogisticRegression(
        C=float(model_cfg["C"]),
        class_weight=str(model_cfg["class_weight"]),
        max_iter=int(model_cfg["max_iter"]),
        random_state=int(seed),
        solver="lbfgs",
    )
    estimator.fit(matrix, labels)
    return BenefitProbabilityModel(
        estimator=estimator,
        constant_probability=None,
    )


def fit_policy(
    train_data: pd.DataFrame,
    train_efficacy: np.ndarray,
    train_ranking: np.ndarray,
    spec: h5.ModelSpec,
    cfg: dict[str, Any],
    seed: int,
    quick: bool,
) -> HTE07FittedPolicy:
    categorical, numeric = resolve_feature_columns(
        train_data, cfg, spec.feature_set
    )
    transformer = make_transformer(categorical, numeric)
    matrix = np.asarray(
        transformer.fit_transform(
            feature_frame(train_data, categorical, numeric)
        ),
        dtype=float,
    )
    if not np.isfinite(matrix).all():
        raise HTE07Error("non-finite training action-biology matrix")
    train_values = h5.capacity_values(train_efficacy, train_ranking, cfg)
    value_model = h5.make_model(
        spec,
        cfg,
        h5.deterministic_seed(seed, spec.spec_id, "value"),
        quick,
    )
    value_model.fit(matrix, train_values)
    fixed_index = ACTION_INDEX[cfg["actions"]["fixed_comparator"]]
    benefit_models: dict[str, BenefitProbabilityModel] = {}
    for action in ("K1", "K4"):
        action_index = ACTION_INDEX[action]
        labels = (
            train_values[:, action_index] - train_values[:, fixed_index] > 0.0
        ).astype(int)
        benefit_models[action] = fit_benefit_model(
            matrix,
            labels,
            cfg,
            h5.deterministic_seed(seed, spec.spec_id, "benefit", action),
        )
    return HTE07FittedPolicy(
        spec=spec,
        transformer=transformer,
        value_model=value_model,
        benefit_models=benefit_models,
        categorical_columns=categorical,
        numeric_columns=numeric,
        feature_names=transformer.get_feature_names_out().astype(str).tolist(),
        lambda_value=float(cfg["actions"]["lambda"]),
    )


def predict_policy(
    fitted: HTE07FittedPolicy,
    test_data: pd.DataFrame,
    test_efficacy: np.ndarray,
    test_ranking: np.ndarray,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    matrix = np.asarray(
        fitted.transformer.transform(
            feature_frame(
                test_data,
                fitted.categorical_columns,
                fitted.numeric_columns,
            )
        ),
        dtype=float,
    )
    if not np.isfinite(matrix).all():
        raise HTE07Error("non-finite test action-biology matrix")
    actual_values = h5.capacity_values(test_efficacy, test_ranking, cfg)
    predicted_values = np.asarray(
        fitted.value_model.predict(matrix), dtype=float
    )
    if (
        predicted_values.shape != actual_values.shape
        or not np.isfinite(predicted_values).all()
    ):
        raise HTE07Error("invalid HTE07 action-value predictions")
    benefit_probabilities = {
        action: fitted.benefit_models[action].predict(matrix)
        for action in ("K1", "K4")
    }
    fixed = cfg["actions"]["fixed_comparator"]
    fixed_index = ACTION_INDEX[fixed]
    harm_cap = float(cfg["harm_screen"]["maximum_candidate_harm_probability"])
    g0 = float(cfg["truth_strata"]["g0"])
    g1 = float(cfg["truth_strata"]["g1"])
    tolerance = float(cfg["truth_strata"]["floating_tolerance"])
    rows: list[dict[str, Any]] = []
    for index, family in enumerate(test_data["family_id"].astype(str)):
        candidate_index = int(np.argmax(predicted_values[index]))
        candidate = ACTION_ORDER[candidate_index]
        raw_contrast = float(
            predicted_values[index, candidate_index]
            - predicted_values[index, fixed_index]
        )
        if candidate == fixed:
            raw_contrast = 0.0
            p_benefit = 1.0
            p_harm = 0.0
            harm_pass = False
        else:
            p_benefit = float(benefit_probabilities[candidate][index])
            p_harm = 1.0 - p_benefit
            harm_pass = bool(p_harm <= harm_cap)
        score = raw_contrast if harm_pass else 0.0
        headroom = float(
            np.max(actual_values[index]) - actual_values[index, fixed_index]
        )
        if headroom <= g0 + tolerance:
            truth = "NULL"
        elif headroom >= g1 - tolerance:
            truth = "POSITIVE"
        else:
            truth = "AMBIGUOUS"
        row: dict[str, Any] = {
            "family_id": family,
            "original_partition_provenance": str(
                test_data.iloc[index]["partition"]
            ),
            "candidate_action": candidate,
            "raw_predicted_gain_vs_K2": raw_contrast,
            "candidate_benefit_probability": p_benefit,
            "candidate_harm_probability": p_harm,
            "harm_screen_pass": harm_pass,
            "score": score,
            "truth_stratum_evaluation_only": truth,
            "oracle_headroom_evaluation_only": headroom,
        }
        for action_index, action in enumerate(ACTION_ORDER):
            row[f"predicted_value_{action}"] = float(
                predicted_values[index, action_index]
            )
            row[f"measured_value_{action}"] = float(
                actual_values[index, action_index]
            )
            selected_ids = test_ranking[
                index, : int(cfg["actions"]["slots"][action])
            ]
            row[f"rank_indices_{action}"] = "|".join(
                str(int(item)) for item in selected_ids
            )
        rows.append(row)
    return rows


def policy_family_rows(
    predictions: pd.DataFrame,
    policy: str,
    cfg: dict[str, Any],
    threshold: float | None,
    force_fallback: bool = False,
) -> list[dict[str, Any]]:
    fixed = cfg["actions"]["fixed_comparator"]
    tolerance = float(cfg["truth_strata"]["floating_tolerance"])
    rows: list[dict[str, Any]] = []
    for row in predictions.to_dict("records"):
        if policy == "always-K2" or force_fallback:
            selected = fixed
        elif policy == "always-K4":
            selected = "K4"
        else:
            if threshold is None:
                raise HTE07Error(f"threshold missing for policy {policy}")
            active = (
                row["candidate_action"] != fixed
                and bool(row["harm_screen_pass"])
                and float(row["score"]) > float(threshold)
            )
            selected = row["candidate_action"] if active else fixed
        gain = float(row[f"measured_value_{selected}"]) - float(
            row[f"measured_value_{fixed}"]
        )
        active = selected != fixed
        measured_values = np.asarray(
            [float(row[f"measured_value_{action}"]) for action in ACTION_ORDER]
        )
        oracle_optimal = bool(
            active
            and float(row[f"measured_value_{selected}"])
            >= float(measured_values.max()) - tolerance
        )
        rows.append(
            {
                "family_id": row["family_id"],
                "original_partition_provenance": row[
                    "original_partition_provenance"
                ],
                "crossfit_fold": row["crossfit_fold"],
                "model_spec_id": row["model_spec_id"],
                "policy": policy,
                "threshold": "" if threshold is None else threshold,
                "candidate_action": row["candidate_action"],
                "selected_action": selected,
                "active": active,
                "fallback": not active,
                "score": row["score"],
                "raw_predicted_gain_vs_K2": row[
                    "raw_predicted_gain_vs_K2"
                ],
                "candidate_benefit_probability": row[
                    "candidate_benefit_probability"
                ],
                "candidate_harm_probability": row[
                    "candidate_harm_probability"
                ],
                "harm_screen_pass": row["harm_screen_pass"],
                "truth_stratum_evaluation_only": row[
                    "truth_stratum_evaluation_only"
                ],
                "oracle_headroom_evaluation_only": row[
                    "oracle_headroom_evaluation_only"
                ],
                "paired_gain_vs_K2": gain,
                "beneficial_activation": bool(active and gain > 0.0),
                "harmful_activation": bool(active and gain < 0.0),
                "oracle_optimal_activation": oracle_optimal,
                "selected_slots": int(cfg["actions"]["slots"][selected]),
                "incremental_action_cost_vs_K2": float(cfg["actions"]["lambda"])
                * (
                    int(cfg["actions"]["slots"][selected])
                    - int(cfg["actions"]["slots"][fixed])
                ),
            }
        )
    return rows


def summarize_policy_rows(
    rows: list[dict[str, Any]], cfg: dict[str, Any]
) -> dict[str, Any]:
    summary = ORIGINAL_SUMMARIZE_POLICY_ROWS(rows, cfg)
    frame = pd.DataFrame(rows)
    positive = frame["truth_stratum_evaluation_only"].eq("POSITIVE")
    ambiguous = frame["truth_stratum_evaluation_only"].eq("AMBIGUOUS")
    null = frame["truth_stratum_evaluation_only"].eq("NULL")
    active = frame["active"].astype(bool)
    beneficial = frame["beneficial_activation"].astype(bool)
    harmful = frame["harmful_activation"].astype(bool)
    oracle_optimal = frame["oracle_optimal_activation"].astype(bool)
    n_positive = int(positive.sum())
    positive_beneficial = int((positive & beneficial).sum())
    positive_oracle = int((positive & oracle_optimal).sum())
    summary.update(
        {
            "positive_beneficial_action": (
                f"{positive_beneficial}/{n_positive}"
            ),
            "positive_beneficial_action_sensitivity_point": (
                positive_beneficial / n_positive
                if n_positive
                else float("nan")
            ),
            "positive_oracle_optimal_action": (
                f"{positive_oracle}/{n_positive}"
            ),
            "positive_oracle_optimal_action_sensitivity_point": (
                positive_oracle / n_positive
                if n_positive
                else float("nan")
            ),
            "null_harmful_activation": f"{int((null & harmful).sum())}/{int(null.sum())}",
            "ambiguous_harmful_activation": (
                f"{int((ambiguous & harmful).sum())}/{int(ambiguous.sum())}"
            ),
            "positive_harmful_activation": (
                f"{int((positive & harmful).sum())}/{n_positive}"
            ),
            "beneficial_activation": (
                f"{int(beneficial.sum())}/{int(active.sum())}"
            ),
            "beneficial_activation_fraction": (
                float(beneficial.sum() / active.sum())
                if int(active.sum())
                else float("nan")
            ),
            "oracle_optimal_activation": (
                f"{int(oracle_optimal.sum())}/{int(active.sum())}"
            ),
            "mean_candidate_harm_probability_when_active": (
                float(
                    frame.loc[
                        active, "candidate_harm_probability"
                    ].astype(float).mean()
                )
                if int(active.sum())
                else float("nan")
            ),
            "selected_action_counts": frame[
                "selected_action"
            ].value_counts().to_dict(),
        }
    )
    return summary


def threshold_ledger(
    predictions: pd.DataFrame,
    spec: h5.ModelSpec,
    cfg: dict[str, Any],
    outer_label: str,
) -> list[dict[str, Any]]:
    ledger: list[dict[str, Any]] = []
    select_cfg = cfg["development_selection"]
    for threshold in cfg["gate"]["threshold_grid"]:
        rows = policy_family_rows(
            predictions,
            policy="candidate-threshold",
            cfg=cfg,
            threshold=float(threshold),
        )
        summary = summarize_policy_rows(rows, cfg)
        n_null = summary["truth_counts"]["NULL"]
        risk_eligible = (
            n_null >= int(select_cfg["minimum_null_families"])
            and summary["false_activation_cp_upper_99_5"]
            <= float(select_cfg["risk_target"])
        )
        correct_sensitivity = summary[
            "positive_beneficial_action_sensitivity_point"
        ]
        joint_eligible = (
            risk_eligible
            and summary["activation_coverage"]
            >= float(select_cfg["minimum_activation_coverage"])
            and summary["positive_sensitivity_point"]
            >= float(select_cfg["minimum_positive_sensitivity_point"])
            and correct_sensitivity
            >= float(
                select_cfg[
                    "minimum_positive_correct_action_sensitivity_point"
                ]
            )
            and (
                not bool(select_cfg["require_positive_mean_executed_gain"])
                or summary["mean_executed_gain"] > 0.0
            )
            and (
                not bool(select_cfg["require_positive_executed_gain_lcb"])
                or summary["paired_t_lcb_97_5"] > 0.0
            )
        )
        mean_minus_se = (
            summary["mean_executed_gain"] - summary["gain_standard_error"]
        )
        ledger.append(
            {
                "outer_label": outer_label,
                **spec.as_dict(),
                "threshold": float(threshold),
                "n_families": summary["n_families"],
                "n_null": n_null,
                "n_positive": summary["truth_counts"]["POSITIVE"],
                "false_activation_count": summary[
                    "false_activation_count"
                ],
                "false_activation_cp_upper_99_5": summary[
                    "false_activation_cp_upper_99_5"
                ],
                "activation_count": summary["activation_count"],
                "activation_coverage": summary["activation_coverage"],
                "positive_sensitivity_point": summary[
                    "positive_sensitivity_point"
                ],
                "positive_beneficial_action_sensitivity_point": (
                    correct_sensitivity
                ),
                "mean_executed_gain": summary["mean_executed_gain"],
                "paired_t_lcb_97_5": summary["paired_t_lcb_97_5"],
                "gain_standard_error": summary["gain_standard_error"],
                "selection_score_mean_minus_se": mean_minus_se,
                "risk_eligible": risk_eligible,
                "joint_eligible": joint_eligible,
            }
        )
    return ledger


def select_joint_candidate(
    ledger: list[dict[str, Any]],
) -> dict[str, Any] | None:
    eligible = [row for row in ledger if bool(row["joint_eligible"])]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (
            row["paired_t_lcb_97_5"],
            row["selection_score_mean_minus_se"],
            row["positive_beneficial_action_sensitivity_point"],
            row["positive_sensitivity_point"],
            row["activation_coverage"],
            -row["threshold"],
            -row["complexity_rank"],
            row["spec_id"],
        ),
    )


def select_shared_candidate(
    ledger: list[dict[str, Any]],
) -> dict[str, Any]:
    risk = [row for row in ledger if bool(row["risk_eligible"])]
    pool = risk if risk else ledger
    return max(
        pool,
        key=lambda row: (
            bool(row["risk_eligible"]),
            row["paired_t_lcb_97_5"],
            row["selection_score_mean_minus_se"],
            row["positive_beneficial_action_sensitivity_point"],
            row["positive_sensitivity_point"],
            row["activation_coverage"],
            -row["threshold"],
            -row["complexity_rank"],
            row["spec_id"],
        ),
    )


def model_specs(
    cfg: dict[str, Any], quick: bool
) -> list[h5.ModelSpec]:
    specs = h5.model_specs(cfg, quick=False)
    if quick:
        keep = {
            "RANK_METADATA_CONTROL__ridge__alpha_10p0",
            (
                "RANK_TARGET_PATHWAY__extra_trees__"
                "min_samples_leaf_15p0"
            ),
        }
        specs = [spec for spec in specs if spec.spec_id in keep]
    if not specs:
        raise HTE07Error("empty HTE07 model grid")
    return specs


def rename_v4_policy(rows: list[dict[str, Any]]) -> None:
    names = {
        "ENB tau=0": "harm-screened ENB tau=0",
        "simple margin tau=0.01": (
            "harm-screened simple margin tau=0.01"
        ),
        "OPAL-v2 joint development gate": (
            "OPAL-v4 action-biology joint gate"
        ),
    }
    for row in rows:
        row["policy"] = names.get(row["policy"], row["policy"])


def output_hashes(output: Path) -> dict[str, str]:
    result = {}
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        relative = str(path.relative_to(output))
        if relative == "reports/manifest.json":
            continue
        result[relative] = h5.sha256_file(path)
    return result


def load_and_join(
    cfg: dict[str, Any],
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    list[str],
    dict[str, str],
]:
    data, efficacy, ranking, panel_ids, input_hashes = h5.load_data(cfg)
    features = pd.read_csv(
        ROOT / cfg["inputs"]["action_biology_features"],
        dtype={"family_id": str, "DepMap_ID": str},
        keep_default_na=True,
    )
    features["family_id"] = features["family_id"].astype(str)
    if len(features) != len(data) or features["family_id"].duplicated().any():
        raise HTE07Error("action-biology feature table is incomplete")
    data = data.merge(
        features,
        on="family_id",
        how="left",
        validate="one_to_one",
    )
    rank_columns = [f"rank{rank}_compound_id" for rank in range(1, 5)]
    expected_rank = np.asarray(panel_ids, dtype=str)[ranking]
    actual_rank = data[rank_columns].astype(str).to_numpy()
    if not np.array_equal(expected_rank, actual_rank):
        raise HTE07Error(
            "derived action-biology rank alignment differs from frozen v1"
        )
    return data, efficacy, ranking, panel_ids, input_hashes


def run(config_path: Path, output: Path, quick: bool) -> dict[str, Any]:
    if output.exists():
        raise HTE07Error(
            f"refusing to overwrite existing versioned output: {output}"
        )
    cfg = h5.read_json(config_path)
    if cfg["governance"]["old_hte04_runner_permitted"] is not False:
        raise HTE07Error("config does not prohibit the old HTE04 runner")
    if cfg["reporting"]["confirmatory_claim_permitted"] is not False:
        raise HTE07Error("HTE07 improperly permits confirmatory claims")
    if (
        cfg["governance"][
            "post_hte07_parameter_change_on_same_outcomes_permitted"
        ]
        is not False
    ):
        raise HTE07Error("config permits post-result HTE07 parameter changes")
    if sklearn.__version__ != cfg["runtime"]["required_sklearn_version"]:
        raise HTE07Error(
            f"scikit-learn version drift: {sklearn.__version__} "
            f"!= {cfg['runtime']['required_sklearn_version']}"
        )
    protected_before = {
        "hte04": h5.tree_hash(h5.HTE04_PROTECTED),
        "hte05": h5.tree_hash(HTE05_PROTECTED),
        "hte06": h5.tree_hash(HTE06_PROTECTED),
    }
    data, efficacy, ranking, panel_ids, input_hashes = load_and_join(cfg)
    specs = model_specs(cfg, quick)

    originals = {
        "fit_policy": h5.fit_policy,
        "predict_policy": h5.predict_policy,
        "policy_family_rows": h5.policy_family_rows,
        "summarize_policy_rows": h5.summarize_policy_rows,
        "threshold_ledger": h5.threshold_ledger,
        "select_joint_candidate": h5.select_joint_candidate,
        "select_shared_candidate": h5.select_shared_candidate,
    }
    h5.fit_policy = fit_policy
    h5.predict_policy = predict_policy
    h5.policy_family_rows = policy_family_rows
    h5.summarize_policy_rows = summarize_policy_rows
    h5.threshold_ledger = threshold_ledger
    h5.select_joint_candidate = select_joint_candidate
    h5.select_shared_candidate = select_shared_candidate
    try:
        family_rows, selection_rows, inner_ledger = (
            h5.nested_outer_evaluation(
                data, efficacy, ranking, specs, cfg, quick
            )
        )
        rename_v4_policy(family_rows)
        summaries = []
        for policy in cfg["reporting"]["comparators"]:
            rows = [row for row in family_rows if row["policy"] == policy]
            if len(rows) != len(data):
                raise HTE07Error(
                    f"nested result incomplete for comparator {policy}"
                )
            summaries.append(summarize_policy_rows(rows, cfg))

        joint, shared, full_ledger, full_predictions = (
            h5.full_development_selection(
                data, efficacy, ranking, specs, cfg, quick
            )
        )
        lookup = h5.spec_lookup(specs)
        selected_spec = lookup[shared["spec_id"]]
        selected_threshold = (
            None if joint is None else float(joint["threshold"])
        )
        fitted = fit_policy(
            data,
            efficacy,
            ranking,
            selected_spec,
            cfg,
            h5.deterministic_seed(
                int(cfg["runtime"]["random_seed"]),
                "FULL_FIT",
                selected_spec.spec_id,
            ),
            quick,
        )
    finally:
        for name, function in originals.items():
            setattr(h5, name, function)

    raw = output / "raw"
    reports = output / "reports"
    models = output / "models"
    raw.mkdir(parents=True, exist_ok=False)
    reports.mkdir(parents=True, exist_ok=False)
    models.mkdir(parents=True, exist_ok=False)
    h5.write_csv(raw / "nested_oof_policy_family_results.csv", family_rows)
    h5.write_csv(raw / "outer_fold_selection.csv", selection_rows)
    h5.write_csv(raw / "inner_candidate_threshold_ledger.csv", inner_ledger)
    h5.write_csv(raw / "full_development_candidate_ledger.csv", full_ledger)
    full_predictions.to_csv(
        raw / "full_development_selected_spec_oof_predictions.csv",
        index=False,
    )
    h5.write_json(reports / "nested_oof_policy_metrics.json", summaries)
    h5.write_csv(
        reports / "nested_oof_policy_metrics.csv",
        [h5.flatten_summary(summary) for summary in summaries],
    )

    model_path = (
        models / "policy_v4_action_biology_development_candidate.joblib"
    )
    joblib.dump(
        {
            "evidence_status": cfg["evidence_status"],
            "spec": selected_spec.as_dict(),
            "selected_threshold": selected_threshold,
            "joint_development_candidate_found": joint is not None,
            "transformer": fitted.transformer,
            "value_model": fitted.value_model,
            "benefit_models": {
                action: {
                    "estimator": model.estimator,
                    "constant_probability": model.constant_probability,
                }
                for action, model in fitted.benefit_models.items()
            },
            "categorical_columns": fitted.categorical_columns,
            "numeric_columns": fitted.numeric_columns,
            "feature_names": fitted.feature_names,
            "harm_probability_cap": cfg["harm_screen"][
                "maximum_candidate_harm_probability"
            ],
            "frozen_v1_response_ranker_bundle_path": cfg["inputs"][
                "frozen_v1_response_ranker_bundle"
            ],
            "frozen_v1_response_ranker_bundle_sha256": input_hashes[
                "frozen_v1_response_ranker_bundle"
            ],
            "action_biology_features_sha256": input_hashes[
                "action_biology_features"
            ],
            "action_biology_registry_sha256": input_hashes[
                "action_biology_registry"
            ],
            "panel_ids": panel_ids,
            "action_order": ACTION_ORDER,
            "fixed_comparator": cfg["actions"]["fixed_comparator"],
            "lambda": cfg["actions"]["lambda"],
            "config_sha256": h5.sha256_file(config_path),
            "protocol_sha256": h5.sha256_file(PROTOCOL),
        },
        model_path,
    )

    protected_after = {
        "hte04": h5.tree_hash(h5.HTE04_PROTECTED),
        "hte05": h5.tree_hash(HTE05_PROTECTED),
        "hte06": h5.tree_hash(HTE06_PROTECTED),
    }
    if protected_before != protected_after:
        raise HTE07Error(
            "protected HTE04/HTE05/HTE06 history changed during HTE07"
        )

    summary = {
        "schema": "OPAL_HTE07_CTRP_ACTION_BIOLOGY_POLICY_V4_SUMMARY_V1",
        "status": (
            "ADAPTIVE_RETROSPECTIVE_POLICY_V4_CANDIDATE_SELECTED_FOR_FUTURE_LOCK"
            if joint is not None
            else "NO_JOINTLY_ELIGIBLE_POLICY_V4_ALWAYS_K2"
        ),
        "evidence_status": cfg["evidence_status"],
        "quick_smoke": quick,
        "n_families": len(data),
        "original_partition_counts": data["partition"].value_counts().to_dict(),
        "molecular_release": cfg["action_biology_preprocessing"]["release"],
        "molecular_doi": cfg["action_biology_preprocessing"]["doi"],
        "action_biology_profile_coverage": {
            column: int(data[column].sum())
            for column in [
                "depmap_mapping_available",
                "expression_profile_available",
                "mutation_profile_available",
                "copy_number_profile_available",
                "pathway_profile_available",
            ]
        },
        "panel_ids": panel_ids,
        "model_grid_size": len(specs),
        "nested_outer_selections": selection_rows,
        "nested_oof_policy_metrics": summaries,
        "full_development_joint_candidate_found": joint is not None,
        "full_development_selected_spec": selected_spec.as_dict(),
        "full_development_selected_threshold": selected_threshold,
        "full_development_selection_row": joint,
        "harm_probability_cap": cfg["harm_screen"][
            "maximum_candidate_harm_probability"
        ],
        "positive_executed_gain_lcb_required": True,
        "confirmatory_claim_permitted": False,
        "independent_lock_claim_permitted": False,
        "old_hte04_rerun": False,
        "post_hte07_parameter_change_on_same_outcomes_permitted": False,
        "protected_hashes_before": protected_before,
        "protected_hashes_after": protected_after,
    }
    h5.write_json(reports / "run_summary.json", summary)
    manifest = {
        "schema": "OPAL_HTE07_CTRP_ACTION_BIOLOGY_POLICY_V4_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": summary["status"],
        "evidence_status": cfg["evidence_status"],
        "command_role": (
            "NON_EVIDENTIARY_QUICK_SMOKE"
            if quick
            else "ADAPTIVE_RETROSPECTIVE_NESTED_CROSSFIT_POLICY_DEVELOPMENT"
        ),
        "config_sha256": h5.sha256_file(config_path),
        "protocol_sha256": h5.sha256_file(PROTOCOL),
        "implementation_sha256": h5.sha256_file(Path(__file__).resolve()),
        "input_hashes": input_hashes,
        "protected_hashes": protected_after,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "output_hashes": output_hashes(output),
    }
    h5.write_json(reports / "manifest.json", manifest)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a reduced non-evidentiary smoke analysis.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = run(
            args.config.resolve(),
            args.output.resolve(),
            bool(args.quick),
        )
    except Exception as exc:
        print(
            f"HTE07 failure: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(summary, indent=2, default=h5.json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
