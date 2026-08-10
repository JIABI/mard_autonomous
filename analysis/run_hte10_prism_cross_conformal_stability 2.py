#!/usr/bin/env python3
"""Repeated same-model cross-conformal development for the PRISM HTE10 gate."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import StratifiedKFold

import run_hte10_prism_nested_stability as stability
import run_hte10_risk_calibrated_gate_development as h10


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    ROOT / "config/opal_hte10_prism_cross_conformal_stability_v1.json"
)
DEFAULT_OUTPUT = (
    ROOT / "outputs/opal_hte10_prism_cross_conformal_stability_v1"
)


def head_predictions(
    train_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    columns: dict[str, list[str]],
    spec: dict[str, Any],
    cfg: dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    feature_set = str(spec["feature_set"])
    categorical = columns[f"{feature_set}_categorical"]
    numeric_columns = columns[f"{feature_set}_numeric"]
    train_frame = h10.feature_frame(
        train_data, categorical, numeric_columns
    )
    evaluation_frame = h10.feature_frame(
        evaluation_data, categorical, numeric_columns
    )
    transformer = h10.make_transformer(categorical, numeric_columns)
    train_matrix = np.asarray(transformer.fit_transform(train_frame))
    evaluation_matrix = np.asarray(
        transformer.transform(evaluation_frame)
    )
    labels_null = (
        train_data["truth"].astype(str).to_numpy() == "NULL"
    ).astype(int)
    labels_positive = (
        train_data["truth"].astype(str).to_numpy() == "POSITIVE"
    ).astype(int)
    gains = train_data["gain_K4_vs_K2"].to_numpy(dtype=float)
    common = {
        "n_estimators": int(spec["n_estimators"]),
        "min_samples_leaf": int(spec["min_samples_leaf"]),
        "max_features": spec["max_features"],
        "n_jobs": -1,
        "random_state": int(seed),
    }
    null_model = ExtraTreesClassifier(
        **common, class_weight="balanced", criterion="entropy"
    )
    positive_model = ExtraTreesClassifier(
        **common, class_weight="balanced", criterion="entropy"
    )
    gain_model = ExtraTreesRegressor(**common, criterion="squared_error")
    null_model.fit(train_matrix, labels_null)
    positive_model.fit(train_matrix, labels_positive)
    gain_model.fit(train_matrix, gains)
    predicted_null = h10.positive_probability(
        null_model, evaluation_matrix
    )
    predicted_positive = h10.positive_probability(
        positive_model, evaluation_matrix
    )
    tree_predictions = np.column_stack(
        [tree.predict(evaluation_matrix) for tree in gain_model.estimators_]
    )
    predicted_gain_q10 = np.quantile(
        tree_predictions,
        float(cfg["gate"]["gain_lower_quantile"]),
        axis=1,
    )
    ood = h10.ood_percentiles(
        train_matrix,
        evaluation_matrix,
        int(cfg["gate"]["ood_neighbours"]),
        int(cfg["gate"]["ood_pca_components"]),
        int(seed) + 1,
    )
    gain_scale = max(
        float(cfg["gate"]["gain_scale_floor"]),
        float(cfg["gate"]["gain_score_scale"]),
    )
    safety = np.clip(1.0 - predicted_null, 1e-6, 1.0)
    opportunity = np.clip(predicted_positive, 1e-6, 1.0)
    value = np.clip(expit(predicted_gain_q10 / gain_scale), 1e-6, 1.0)
    trust = np.clip(1.0 - 0.5 * ood, 1e-6, 1.0)
    score = np.exp(
        (
            np.log(safety)
            + np.log(opportunity)
            + np.log(value)
            + np.log(trust)
        )
        / 4.0
    )
    return pd.DataFrame(
        {
            "authorization_score": score,
            "predicted_null_probability": predicted_null,
            "predicted_positive_probability": predicted_positive,
            "predicted_gain_q10": predicted_gain_q10,
            "ood_percentile": ood,
        }
    )


def conformal_null_p_values(
    calibration_scores: np.ndarray, test_scores: np.ndarray
) -> np.ndarray:
    calibration_scores = np.asarray(calibration_scores, dtype=float)
    test_scores = np.asarray(test_scores, dtype=float)
    if len(calibration_scores) == 0:
        return np.ones(len(test_scores), dtype=float)
    return np.asarray(
        [
            (1.0 + np.sum(calibration_scores >= score))
            / (len(calibration_scores) + 1.0)
            for score in test_scores
        ],
        dtype=float,
    )


def cross_conformal_repeat(
    data: pd.DataFrame,
    columns: dict[str, list[str]],
    spec: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    data = data.reset_index(drop=True).copy()
    strata = data["truth"].astype(str).to_numpy()
    outer_splitter = StratifiedKFold(
        n_splits=int(cfg["cross_fitting"]["outer_folds"]),
        shuffle=True,
        random_state=int(cfg["seed"]),
    )
    output = data[
        ["dataset", "row_id", "truth", "gain_K4_vs_K2"]
    ].copy()
    output["outer_fold"] = -1
    output["conformal_null_p_max"] = np.nan
    output["conformal_null_p_median"] = np.nan
    output["predicted_gain_q10_min"] = np.nan
    output["predicted_gain_q10_median"] = np.nan
    output["ood_percentile_max"] = np.nan
    output["authorization_score_median"] = np.nan
    output["cross_conformal_active"] = False
    for outer_fold, (outer_train, outer_test) in enumerate(
        outer_splitter.split(data, strata)
    ):
        outer_train_data = data.iloc[outer_train].reset_index(drop=True)
        outer_test_data = data.iloc[outer_test].reset_index(drop=True)
        inner_strata = outer_train_data["truth"].astype(str).to_numpy()
        inner_splitter = StratifiedKFold(
            n_splits=int(cfg["cross_fitting"]["calibration_folds"]),
            shuffle=True,
            random_state=int(cfg["seed"]) + 1000 + outer_fold,
        )
        test_p_values = []
        test_qgains = []
        test_oods = []
        test_scores = []
        for calibration_fold, (model_train, calibration) in enumerate(
            inner_splitter.split(outer_train_data, inner_strata)
        ):
            train_data = outer_train_data.iloc[model_train].reset_index(
                drop=True
            )
            calibration_data = outer_train_data.iloc[
                calibration
            ].reset_index(drop=True)
            combined_evaluation = pd.concat(
                [calibration_data, outer_test_data], ignore_index=True
            )
            predictions = head_predictions(
                train_data,
                combined_evaluation,
                columns,
                spec,
                cfg,
                seed=(
                    int(cfg["seed"])
                    + 10000 * outer_fold
                    + 100 * calibration_fold
                ),
            )
            calibration_predictions = predictions.iloc[
                : len(calibration_data)
            ]
            test_predictions = predictions.iloc[len(calibration_data) :]
            null_calibration = (
                calibration_data["truth"].astype(str).to_numpy() == "NULL"
            )
            p_values = conformal_null_p_values(
                calibration_predictions.loc[
                    null_calibration, "authorization_score"
                ].to_numpy(dtype=float),
                test_predictions["authorization_score"].to_numpy(
                    dtype=float
                ),
            )
            test_p_values.append(p_values)
            test_qgains.append(
                test_predictions["predicted_gain_q10"].to_numpy(dtype=float)
            )
            test_oods.append(
                test_predictions["ood_percentile"].to_numpy(dtype=float)
            )
            test_scores.append(
                test_predictions["authorization_score"].to_numpy(dtype=float)
            )
        p_matrix = np.column_stack(test_p_values)
        qgain_matrix = np.column_stack(test_qgains)
        ood_matrix = np.column_stack(test_oods)
        score_matrix = np.column_stack(test_scores)
        p_max = p_matrix.max(axis=1)
        qgain_min = qgain_matrix.min(axis=1)
        ood_max = ood_matrix.max(axis=1)
        active = (
            p_max <= float(cfg["gate"]["conformal_null_p_maximum"])
        ) & (
            qgain_min >= float(cfg["gate"]["gain_quantile_minimum"])
        ) & (
            ood_max <= float(cfg["gate"]["ood_percentile_maximum"])
        )
        output.loc[outer_test, "outer_fold"] = outer_fold
        output.loc[outer_test, "conformal_null_p_max"] = p_max
        output.loc[outer_test, "conformal_null_p_median"] = np.median(
            p_matrix, axis=1
        )
        output.loc[outer_test, "predicted_gain_q10_min"] = qgain_min
        output.loc[outer_test, "predicted_gain_q10_median"] = np.median(
            qgain_matrix, axis=1
        )
        output.loc[outer_test, "ood_percentile_max"] = ood_max
        output.loc[outer_test, "authorization_score_median"] = np.median(
            score_matrix, axis=1
        )
        output.loc[outer_test, "cross_conformal_active"] = active
    if output.isna().any().any() or (output["outer_fold"] < 0).any():
        raise h10.HTE10Error("incomplete cross-conformal predictions")
    metrics = h10.gate_metrics(
        output,
        output["cross_conformal_active"].to_numpy(dtype=bool),
        cfg,
    )
    return output, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    cfg = json.loads(arguments.config.read_text())
    output = arguments.output
    raw = output / "raw"
    reports = output / "reports"
    raw.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    data, columns = h10.load_prism()
    spec = cfg["model"]
    prediction_rows = []
    metric_rows = []
    for repeat in range(int(cfg["stability_repeats"])):
        repeat_cfg = copy.deepcopy(cfg)
        repeat_cfg["seed"] = int(cfg["seed"]) + 10000 * repeat
        predictions, metrics = cross_conformal_repeat(
            data, columns, spec, repeat_cfg
        )
        predictions["repeat"] = repeat
        predictions["repeat_seed"] = repeat_cfg["seed"]
        prediction_rows.append(predictions)
        metric_rows.append(
            {
                "repeat": repeat,
                "repeat_seed": repeat_cfg["seed"],
                **metrics,
            }
        )
        print(
            json.dumps(
                {
                    "repeat": repeat,
                    "n_active": metrics["n_active"],
                    "false_activations": metrics["false_activations"],
                    "positive_activations": metrics["positive_activations"],
                    "false_activation_ucb": metrics[
                        "false_activation_ucb"
                    ],
                    "executed_gain_lcb": metrics["executed_gain_lcb"],
                    "joint_minimal_contract_met": metrics[
                        "joint_minimal_contract_met"
                    ],
                }
            ),
            flush=True,
        )
    predictions_frame = pd.concat(prediction_rows, ignore_index=True)
    metrics_frame = pd.DataFrame(metric_rows)
    activation_frequency = (
        predictions_frame.groupby(["row_id", "truth"], as_index=False)
        .agg(
            activation_count=("cross_conformal_active", "sum"),
            mean_conformal_null_p_max=("conformal_null_p_max", "mean"),
            gain_K4_vs_K2=("gain_K4_vs_K2", "first"),
        )
        .sort_values(
            ["activation_count", "mean_conformal_null_p_max"],
            ascending=[False, True],
            kind="mergesort",
        )
    )
    activation_frequency["activation_frequency"] = (
        activation_frequency["activation_count"]
        / int(cfg["stability_repeats"])
    )
    predictions_frame.to_csv(
        raw / "repeated_cross_conformal_predictions.csv", index=False
    )
    metrics_frame.to_csv(reports / "repeat_metrics.csv", index=False)
    activation_frequency.to_csv(
        reports / "activation_frequency.csv", index=False
    )
    summary: dict[str, Any] = {
        "experiment_id": cfg["experiment_id"],
        "status": cfg["status"],
        "model": spec,
        "gate": cfg["gate"],
        "risk_contract": cfg["risk_contract"],
        "repeat_summary": stability.summarize_repeats(metrics_frame),
        "governance_warning": (
            "PRISM outcomes were available before this development. "
            "Same-model conformal calibration fixes a score-exchangeability "
            "defect, but repeated cross-fitting is not a new external lock."
        ),
    }
    h10.write_json(reports / "results_summary.json", summary)
    manifest = {
        "experiment_id": cfg["experiment_id"],
        "config": str(arguments.config.resolve()),
        "config_sha256": h10.sha256_file(arguments.config),
        "source_script_sha256": h10.sha256_file(Path(__file__)),
        "shared_gate_script_sha256": h10.sha256_file(
            Path(h10.__file__).resolve()
        ),
        "inputs": {
            str(path.resolve()): h10.sha256_file(path)
            for path in (
                h10.PRISM_ASSIGNMENTS,
                h10.PRISM_ACTUAL,
                h10.PRISM_FEATURES,
            )
        },
        "outputs": {
            str(path.name): h10.sha256_file(path)
            for path in (
                raw / "repeated_cross_conformal_predictions.csv",
                reports / "repeat_metrics.csv",
                reports / "activation_frequency.csv",
                reports / "results_summary.json",
            )
        },
    }
    h10.write_json(reports / "manifest.json", manifest)
    print(json.dumps(summary, indent=2, default=h10.json_default))


if __name__ == "__main__":
    main()
