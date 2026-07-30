#!/usr/bin/env python3
"""Test a low-dimensional whole-transcriptome Hallmark extension of HTE10."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import pandas as pd

import run_hte10_prism_nested_stability as stability
import run_hte10_risk_calibrated_gate_development as h10


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/opal_hte10_prism_hallmark_stability_v1.json"
DEFAULT_OUTPUT = ROOT / "outputs/opal_hte10_prism_hallmark_stability_v1"
CCLE_GSEA = (
    ROOT
    / "external_data/hte/HTE06_DEPMAP24Q4_CCLE/raw/"
    "OmicsExpressionGeneSetEnrichment.csv"
)


def load_prism_with_hallmarks():
    data, columns = h10.load_prism()
    header = pd.read_csv(CCLE_GSEA, nrows=0).columns.astype(str).tolist()
    identifier = header[0]
    hallmark_columns = [
        column for column in header if column.startswith("HALLMARK_")
    ]
    if len(hallmark_columns) != 50:
        raise h10.HTE10Error(
            f"expected 50 Hallmark scores, found {len(hallmark_columns)}"
        )
    hallmark = pd.read_csv(
        CCLE_GSEA,
        usecols=[identifier, *hallmark_columns],
        keep_default_na=False,
    ).rename(columns={identifier: "depmap_id"})
    hallmark["depmap_id"] = hallmark["depmap_id"].astype(str)
    h10.require_unique(hallmark, "depmap_id", "CCLE Hallmark scores")
    data = data.merge(
        hallmark,
        on="depmap_id",
        how="left",
        validate="one_to_one",
    )
    for column in hallmark_columns:
        data[column] = h10.numeric(data[column])
    columns["OMICS_HALLMARK_categorical"] = list(
        columns["OMICS_categorical"]
    )
    columns["OMICS_HALLMARK_numeric"] = list(
        dict.fromkeys([*columns["OMICS_numeric"], *hallmark_columns])
    )
    coverage = {
        "n_rows": len(data),
        "n_hallmark_features": len(hallmark_columns),
        "rows_with_any_hallmark": int(
            data[hallmark_columns].notna().any(axis=1).sum()
        ),
        "rows_missing_all_hallmarks": int(
            data[hallmark_columns].isna().all(axis=1).sum()
        ),
    }
    return data, columns, coverage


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
    data, columns, coverage = load_prism_with_hallmarks()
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
        "feature_coverage": coverage,
        "model": spec,
        "gate": cfg["gate"],
        "risk_contract": cfg["risk_contract"],
        "repeat_summary": stability.summarize_repeats(metrics_frame),
        "governance_warning": (
            "PRISM outcomes were available before feature development. "
            "Hallmark scores are outcome-independent, but this is not a new "
            "lock."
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
        "hallmark_source": str(CCLE_GSEA.resolve()),
        "hallmark_source_sha256": h10.sha256_file(CCLE_GSEA),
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
