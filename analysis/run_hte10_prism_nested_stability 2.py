#!/usr/bin/env python3
"""Repeated nested-cross-fit stability analysis for the HTE10 PRISM gate."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import run_hte10_risk_calibrated_gate_development as h10


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/opal_hte10_prism_nested_stability_v1.json"
DEFAULT_OUTPUT = ROOT / "outputs/opal_hte10_prism_nested_stability_v1"


def summarize_repeats(metrics: pd.DataFrame) -> dict[str, Any]:
    numeric_columns = [
        "n_active",
        "false_activations",
        "false_activation_ucb",
        "positive_activations",
        "positive_sensitivity",
        "mean_executed_gain",
        "executed_gain_lcb",
        "harmful_activations",
    ]
    summary: dict[str, Any] = {
        "n_repeats": len(metrics),
        "risk_contract_passes": int(metrics["risk_contract_met"].sum()),
        "positive_value_passes": int(metrics["positive_value_met"].sum()),
        "joint_minimal_contract_passes": int(
            metrics["joint_minimal_contract_met"].sum()
        ),
        "joint_strict_contract_passes": int(
            metrics["joint_strict_contract_met"].sum()
        ),
        "all_repeats_joint_minimal": bool(
            metrics["joint_minimal_contract_met"].all()
        ),
    }
    for column in numeric_columns:
        values = pd.to_numeric(metrics[column], errors="coerce")
        summary[column] = {
            "minimum": float(values.min()),
            "median": float(values.median()),
            "maximum": float(values.max()),
        }
    return summary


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
    metric_rows = []
    prediction_rows = []
    calibration_rows = []
    for repeat in range(int(cfg["stability_repeats"])):
        repeat_cfg = copy.deepcopy(cfg)
        repeat_cfg["seed"] = int(cfg["seed"]) + 10000 * repeat
        outer = h10.crossfit_model(data, columns, spec, repeat_cfg)
        predictions, calibration, metrics = h10.nested_risk_calibrated_policy(
            data, columns, spec, outer, repeat_cfg
        )
        predictions["repeat"] = repeat
        predictions["repeat_seed"] = repeat_cfg["seed"]
        calibration["repeat"] = repeat
        calibration["repeat_seed"] = repeat_cfg["seed"]
        prediction_rows.append(predictions)
        calibration_rows.append(calibration)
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
                    "false_activation_ucb": metrics["false_activation_ucb"],
                    "executed_gain_lcb": metrics["executed_gain_lcb"],
                    "joint_minimal_contract_met": metrics[
                        "joint_minimal_contract_met"
                    ],
                }
            ),
            flush=True,
        )
    predictions_frame = pd.concat(prediction_rows, ignore_index=True)
    calibrations_frame = pd.concat(calibration_rows, ignore_index=True)
    metrics_frame = pd.DataFrame(metric_rows)
    activation_frequency = (
        predictions_frame.groupby(["row_id", "truth"], as_index=False)
        .agg(
            activation_count=("nested_active", "sum"),
            mean_authorization_score=("authorization_score", "mean"),
            gain_K4_vs_K2=("gain_K4_vs_K2", "first"),
        )
        .sort_values(
            ["activation_count", "mean_authorization_score"],
            ascending=[False, False],
            kind="mergesort",
        )
    )
    activation_frequency["activation_frequency"] = (
        activation_frequency["activation_count"]
        / int(cfg["stability_repeats"])
    )
    predictions_frame.to_csv(
        raw / "repeated_nested_predictions.csv", index=False
    )
    calibrations_frame.to_csv(
        raw / "repeated_nested_calibration.csv", index=False
    )
    metrics_frame.to_csv(reports / "repeat_metrics.csv", index=False)
    activation_frequency.to_csv(
        reports / "activation_frequency.csv", index=False
    )
    summary = {
        "experiment_id": cfg["experiment_id"],
        "status": cfg["status"],
        "model": spec,
        "gate": cfg["gate"],
        "risk_contract": cfg["risk_contract"],
        "repeat_summary": summarize_repeats(metrics_frame),
        "governance_warning": (
            "All PRISM 19Q4 outcomes were available before this analysis. "
            "Repeated cross-fitting is a stability diagnostic, not a new lock."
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
                raw / "repeated_nested_predictions.csv",
                raw / "repeated_nested_calibration.csv",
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
