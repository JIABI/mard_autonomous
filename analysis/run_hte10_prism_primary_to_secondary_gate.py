#!/usr/bin/env python3
"""Fit/calibrate on PRISM 23Q2 primary and transport to 19Q4 secondary."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

import run_hte10_prism_cross_conformal_stability as conformal
import run_hte10_prism_nested_stability as stability
import run_hte10_risk_calibrated_gate_development as h10


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    ROOT / "config/opal_hte10_prism_primary_to_secondary_gate_v1.json"
)
DEFAULT_OUTPUT = (
    ROOT / "outputs/opal_hte10_prism_primary_to_secondary_gate_v1"
)
PRIMARY_OUTPUT = (
    ROOT / "outputs/opal_hte09_prism_expanded_primary_development_v1"
)
PRIMARY_POLICY_FILES = (
    PRIMARY_OUTPUT / "calibration_policy_rows.csv",
    PRIMARY_OUTPUT / "primary_adaptive_diagnostic_policy_rows.csv",
)
PRIMARY_RANKING_FILES = (
    PRIMARY_OUTPUT / "calibration_rankings.csv",
    PRIMARY_OUTPUT / "primary_adaptive_diagnostic_rankings.csv",
)


def assemble_prism_data(
    actual: pd.DataFrame,
    rankings: pd.DataFrame,
    features: pd.DataFrame,
    dataset_label: str,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    h10.require_unique(actual, "depmap_id", f"{dataset_label} actual")
    h10.require_unique(rankings, "depmap_id", f"{dataset_label} rankings")
    h10.require_unique(features, "depmap_id", "PRISM features")
    rank_biology = h10.prism_rank_biology(rankings, features)
    ranking_columns = [
        "depmap_id",
        *[
            f"rank_{rank}_{suffix}"
            for rank in range(1, 5)
            for suffix in ("index", "compound", "predicted_efficacy")
        ],
    ]
    data = actual.drop(
        columns=[f"rank_{rank}_compound" for rank in range(1, 5)],
        errors="ignore",
    ).merge(
        rankings[ranking_columns],
        on="depmap_id",
        how="left",
        validate="one_to_one",
    )
    data = data.merge(features, on="depmap_id", how="left", validate="one_to_one")
    data = data.merge(
        rank_biology, on="depmap_id", how="left", validate="one_to_one"
    )
    data["row_id"] = data["depmap_id"].astype(str)
    data["dataset"] = dataset_label
    data["truth"] = data["truth_stratum_evaluation_only"].astype(str)
    for action in ("K1", "K2", "K4"):
        data[f"measured_value_{action}"] = h10.numeric(
            data[f"measured_value_{action}"]
        )
    data["gain_K4_vs_K2"] = (
        data["measured_value_K4"] - data["measured_value_K2"]
    )
    for rank in range(1, 5):
        data[f"rank_{rank}_predicted_efficacy"] = h10.numeric(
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
        data[column] = h10.numeric(data[column])
    columns = {
        "META_categorical": meta_categorical,
        "META_numeric": list(dict.fromkeys(meta_numeric)),
        "OMICS_categorical": meta_categorical,
        "OMICS_numeric": list(
            dict.fromkeys([*meta_numeric, *omics_numeric, *rank_numeric])
        ),
    }
    return data, columns


def load_primary_and_secondary():
    primary_parts = []
    ranking_parts = []
    for policy_file, ranking_file in zip(
        PRIMARY_POLICY_FILES, PRIMARY_RANKING_FILES
    ):
        actual = h10.read_csv(policy_file, dtype={"depmap_id": str})
        ranking = h10.read_csv(ranking_file, dtype={"depmap_id": str})
        ranking = ranking.loc[
            ranking["depmap_id"].astype(str).isin(
                set(actual["depmap_id"].astype(str))
            )
        ].copy()
        primary_parts.append(actual)
        ranking_parts.append(ranking)
    primary_actual = pd.concat(primary_parts, ignore_index=True)
    primary_rankings = pd.concat(ranking_parts, ignore_index=True)
    features = h10.read_csv(h10.PRISM_FEATURES, dtype={"depmap_id": str})
    primary, columns = assemble_prism_data(
        primary_actual,
        primary_rankings,
        features,
        "PRISM_PRIMARY_23Q2",
    )
    secondary, secondary_columns = h10.load_prism()
    if columns != secondary_columns:
        raise h10.HTE10Error("primary/secondary feature schema mismatch")
    return primary, secondary, columns


def maximum_null_threshold(
    calibration: pd.DataFrame,
    predictions: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    null = calibration["truth"].astype(str).to_numpy() == "NULL"
    eligible = (
        predictions["predicted_gain_q10"].to_numpy(dtype=float)
        >= float(cfg["gate"]["gain_quantile_minimum"])
    ) & (
        predictions["ood_percentile"].to_numpy(dtype=float)
        <= float(cfg["gate"]["ood_percentile_maximum"])
    )
    effective_score = np.where(
        eligible,
        predictions["authorization_score"].to_numpy(dtype=float),
        -math.inf,
    )
    n_null = int(null.sum())
    allowed = h10.maximum_allowed_false_activations(n_null, cfg)
    null_scores = np.sort(effective_score[null])[::-1]
    if allowed < 0:
        threshold = math.inf
    elif len(null_scores) <= allowed:
        threshold = -math.inf
    elif allowed == 0:
        threshold = float(np.nextafter(null_scores[0], math.inf))
    else:
        threshold = float(np.nextafter(null_scores[allowed - 1], math.inf))
    active = eligible & (effective_score >= threshold)
    metrics = h10.gate_metrics(calibration, active, cfg)
    return {
        "threshold": threshold,
        "n_null": n_null,
        "maximum_allowed_false_activations": allowed,
        "eligible_count": int(eligible.sum()),
        "active_count": int(active.sum()),
        "metrics": metrics,
    }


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
    primary, secondary, columns = load_primary_and_secondary()
    spec = cfg["model"]
    prediction_rows = []
    calibration_rows = []
    metric_rows = []
    for repeat in range(int(cfg["stability_repeats"])):
        repeat_cfg = copy.deepcopy(cfg)
        repeat_cfg["seed"] = int(cfg["seed"]) + 10000 * repeat
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=float(cfg["calibration_fraction"]),
            random_state=int(repeat_cfg["seed"]),
        )
        model_train, calibration_index = next(
            splitter.split(primary, primary["truth"].astype(str))
        )
        train_data = primary.iloc[model_train].reset_index(drop=True)
        calibration_data = primary.iloc[
            calibration_index
        ].reset_index(drop=True)
        combined = pd.concat(
            [calibration_data, secondary], ignore_index=True
        )
        combined_predictions = conformal.head_predictions(
            train_data,
            combined,
            columns,
            spec,
            repeat_cfg,
            seed=int(repeat_cfg["seed"]),
        )
        calibration_predictions = combined_predictions.iloc[
            : len(calibration_data)
        ].reset_index(drop=True)
        secondary_predictions = combined_predictions.iloc[
            len(calibration_data) :
        ].reset_index(drop=True)
        calibration_result = maximum_null_threshold(
            calibration_data,
            calibration_predictions,
            repeat_cfg,
        )
        threshold = float(calibration_result["threshold"])
        eligible_secondary = (
            secondary_predictions["predicted_gain_q10"].to_numpy(dtype=float)
            >= float(cfg["gate"]["gain_quantile_minimum"])
        ) & (
            secondary_predictions["ood_percentile"].to_numpy(dtype=float)
            <= float(cfg["gate"]["ood_percentile_maximum"])
        )
        active_secondary = eligible_secondary & (
            secondary_predictions["authorization_score"].to_numpy(
                dtype=float
            )
            >= threshold
        )
        secondary_output = secondary[
            ["dataset", "row_id", "truth", "gain_K4_vs_K2"]
        ].reset_index(drop=True)
        secondary_output = pd.concat(
            [secondary_output, secondary_predictions], axis=1
        )
        secondary_output["active"] = active_secondary
        secondary_output["repeat"] = repeat
        secondary_output["repeat_seed"] = repeat_cfg["seed"]
        secondary_output["calibrated_threshold"] = threshold
        metrics = h10.gate_metrics(
            secondary_output, active_secondary, repeat_cfg
        )
        prediction_rows.append(secondary_output)
        calibration_rows.append(
            {
                "repeat": repeat,
                "repeat_seed": repeat_cfg["seed"],
                "model_train_n": len(train_data),
                "calibration_n": len(calibration_data),
                **{
                    key: value
                    for key, value in calibration_result.items()
                    if key != "metrics"
                },
                **{
                    f"calibration_{key}": value
                    for key, value in calibration_result["metrics"].items()
                },
            }
        )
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
                    "calibration_threshold": threshold,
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
    calibrations_frame = pd.DataFrame(calibration_rows)
    metrics_frame = pd.DataFrame(metric_rows)
    predictions_frame.to_csv(
        raw / "primary_to_secondary_predictions.csv", index=False
    )
    calibrations_frame.to_csv(
        reports / "primary_calibration_metrics.csv", index=False
    )
    metrics_frame.to_csv(
        reports / "secondary_repeat_metrics.csv", index=False
    )
    summary = {
        "experiment_id": cfg["experiment_id"],
        "status": cfg["status"],
        "primary_n": len(primary),
        "primary_truth_counts": primary["truth"].value_counts().to_dict(),
        "secondary_n": len(secondary),
        "secondary_truth_counts": secondary["truth"].value_counts().to_dict(),
        "overlapping_units": len(
            set(primary["row_id"]) & set(secondary["row_id"])
        ),
        "repeat_summary": stability.summarize_repeats(metrics_frame),
        "governance_warning": (
            "The model is trained/calibrated on primary endpoints and applied "
            "to secondary endpoints, but the gate was designed after the "
            "secondary outcomes were inspected. This is not an independent "
            "endpoint lock."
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
                *PRIMARY_POLICY_FILES,
                *PRIMARY_RANKING_FILES,
                h10.PRISM_ACTUAL,
                h10.PRISM_ASSIGNMENTS,
                h10.PRISM_FEATURES,
            )
        },
        "outputs": {
            str(path.name): h10.sha256_file(path)
            for path in (
                raw / "primary_to_secondary_predictions.csv",
                reports / "primary_calibration_metrics.csv",
                reports / "secondary_repeat_metrics.csv",
                reports / "results_summary.json",
            )
        },
    }
    h10.write_json(reports / "manifest.json", manifest)
    print(json.dumps(summary, indent=2, default=h10.json_default))


if __name__ == "__main__":
    main()
