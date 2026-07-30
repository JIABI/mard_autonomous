#!/usr/bin/env python3
"""Independently recompute HTE10 gate metrics from saved row-level outputs."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import run_hte10_risk_calibrated_gate_development as h10


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/opal_hte10_gate_experiments_validation_v1"


def same(left: Any, right: Any) -> bool:
    if left == "" and isinstance(right, (float, np.floating)) and math.isnan(
        float(right)
    ):
        return True
    if right == "" and isinstance(left, (float, np.floating)) and math.isnan(
        float(left)
    ):
        return True
    if isinstance(left, (bool, np.bool_)) or isinstance(
        right, (bool, np.bool_)
    ):
        return bool(left) == bool(right)
    try:
        left_value = float(left)
        right_value = float(right)
    except (TypeError, ValueError):
        return left == right
    if math.isnan(left_value) and math.isnan(right_value):
        return True
    return math.isclose(
        left_value, right_value, rel_tol=1e-10, abs_tol=1e-12
    )


def check_metrics(
    label: str,
    rows: pd.DataFrame,
    active_column: str,
    reported: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    recomputed = h10.gate_metrics(
        rows,
        rows[active_column].astype(bool).to_numpy(),
        cfg,
    )
    mismatches = {
        key: {
            "reported": reported.get(key),
            "recomputed": value,
        }
        for key, value in recomputed.items()
        if key not in reported or not same(reported[key], value)
    }
    return {
        "check": label,
        "passed": not mismatches,
        "mismatches": mismatches,
        "recomputed": recomputed,
    }


def validate_development_v2() -> list[dict[str, Any]]:
    directory = ROOT / "outputs/opal_hte10_risk_calibrated_gate_development_v2"
    cfg = json.loads(
        (
            ROOT
            / "config/opal_hte10_risk_calibrated_gate_development_v2.json"
        ).read_text()
    )
    summary = json.loads((directory / "reports/results_summary.json").read_text())
    rows = pd.read_csv(
        directory / "raw/nested_policy_predictions.csv",
        keep_default_na=False,
    )
    checks = []
    for dataset, dataset_summary in summary.items():
        for model_id, model_summary in dataset_summary["models"].items():
            subset = rows.loc[
                (rows["dataset"] == dataset)
                & (rows["model_id"] == model_id)
            ].copy()
            checks.append(
                check_metrics(
                    f"development_v2:{dataset}:{model_id}",
                    subset,
                    "nested_active",
                    model_summary["nested_risk_calibrated_policy"],
                    cfg,
                )
            )
    return checks


def validate_repeats(
    experiment_directory: str,
    config_file: str,
    predictions_file: str,
    metrics_file: str,
    active_column: str,
) -> list[dict[str, Any]]:
    directory = ROOT / "outputs" / experiment_directory
    cfg = json.loads((ROOT / "config" / config_file).read_text())
    rows = pd.read_csv(
        directory / "raw" / predictions_file, keep_default_na=False
    )
    metrics = pd.read_csv(
        directory / "reports" / metrics_file, keep_default_na=False
    )
    checks = []
    for _, reported in metrics.iterrows():
        repeat = int(reported["repeat"])
        subset = rows.loc[rows["repeat"].astype(int) == repeat].copy()
        checks.append(
            check_metrics(
                f"{experiment_directory}:repeat_{repeat}",
                subset,
                active_column,
                reported.to_dict(),
                cfg,
            )
        )
    return checks


def validate_manifests() -> list[dict[str, Any]]:
    directories = [
        ROOT / "outputs/opal_hte10_risk_calibrated_gate_development_v2",
        ROOT / "outputs/opal_hte10_prism_nested_stability_v1",
        ROOT / "outputs/opal_hte10_prism_hallmark_stability_v1",
        ROOT / "outputs/opal_hte10_prism_cross_conformal_stability_v1",
        ROOT / "outputs/opal_hte10_prism_primary_to_secondary_gate_v1",
    ]
    checks = []
    named_outputs = {
        "baseline_metrics_sha256": "baseline_metrics.csv",
        "crossfit_head_predictions_sha256": "crossfit_head_predictions.csv",
        "nested_fold_calibration_sha256": "nested_fold_calibration.csv",
        "nested_policy_predictions_sha256": "nested_policy_predictions.csv",
        "results_summary_sha256": "results_summary.json",
        "risk_sensitivity_frontier_sha256": "risk_sensitivity_frontier.csv",
    }
    for directory in directories:
        manifest = json.loads((directory / "reports/manifest.json").read_text())
        mismatches = {}
        config_path = Path(manifest["config"])
        if (
            not config_path.exists()
            or h10.sha256_file(config_path) != manifest["config_sha256"]
        ):
            mismatches["config_sha256"] = "mismatch or missing"
        for input_path, expected in manifest.get("inputs", {}).items():
            path = Path(input_path)
            if not path.exists() or h10.sha256_file(path) != expected:
                mismatches[f"input:{input_path}"] = "mismatch or missing"
        for output_key, expected in manifest["outputs"].items():
            filename = named_outputs.get(output_key, output_key)
            candidates = [
                directory / "raw" / filename,
                directory / "reports" / filename,
            ]
            path = next((item for item in candidates if item.exists()), None)
            if path is None:
                mismatches[filename] = "missing"
            else:
                observed = h10.sha256_file(path)
                if observed != expected:
                    mismatches[filename] = {
                        "expected": expected,
                        "observed": observed,
                    }
        checks.append(
            {
                "check": f"manifest:{directory.name}",
                "passed": not mismatches,
                "mismatches": mismatches,
            }
        )
    return checks


def main() -> None:
    checks = validate_development_v2()
    checks += validate_repeats(
        "opal_hte10_prism_nested_stability_v1",
        "opal_hte10_prism_nested_stability_v1.json",
        "repeated_nested_predictions.csv",
        "repeat_metrics.csv",
        "nested_active",
    )
    checks += validate_repeats(
        "opal_hte10_prism_hallmark_stability_v1",
        "opal_hte10_prism_hallmark_stability_v1.json",
        "repeated_nested_predictions.csv",
        "repeat_metrics.csv",
        "nested_active",
    )
    checks += validate_repeats(
        "opal_hte10_prism_cross_conformal_stability_v1",
        "opal_hte10_prism_cross_conformal_stability_v1.json",
        "repeated_cross_conformal_predictions.csv",
        "repeat_metrics.csv",
        "cross_conformal_active",
    )
    checks += validate_repeats(
        "opal_hte10_prism_primary_to_secondary_gate_v1",
        "opal_hte10_prism_primary_to_secondary_gate_v1.json",
        "primary_to_secondary_predictions.csv",
        "secondary_repeat_metrics.csv",
        "active",
    )
    checks += validate_manifests()
    report = {
        "validation_id": "OPAL_HTE10_GATE_EXPERIMENTS_VALIDATION_V1",
        "n_checks": len(checks),
        "n_passed": int(sum(item["passed"] for item in checks)),
        "all_passed": bool(all(item["passed"] for item in checks)),
        "checks": checks,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    h10.write_json(OUTPUT / "validation_report.json", report)
    print(json.dumps(report, indent=2, default=h10.json_default))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
