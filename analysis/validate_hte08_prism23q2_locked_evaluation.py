#!/usr/bin/env python3
"""Validate HTE08 PRISM chronology, hashes, metrics and fallback logic."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_distribution
from scipy.stats import t as student_t

import run_hte05_ctrp_v2_retrospective as h5


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/opal_hte08_prism23q2_locked_evaluation_v1"
REPORT = (
    ROOT
    / "reports/opal_hte08_prism23q2_validation_v1/"
    "validation_report.json"
)
CONFIG = ROOT / "config/opal_hte08_prism23q2_panel_v1.json"
PROTOCOL = (
    ROOT / "protocol/OPAL_HTE08_PRISM23Q2_LOCKED_EVALUATION_PROTOCOL_V1.md"
)
IMPLEMENTATION = (
    ROOT / "analysis/run_hte08_prism23q2_locked_evaluation.py"
)
PARTITION = ROOT / "governance/OPAL_HTE08_PRISM23Q2_PARTITION_V1.csv"
PARTITION_SEAL = (
    ROOT / "governance/OPAL_HTE08_PRISM23Q2_PARTITION_SEAL_V1.json"
)
FEATURE_MANIFEST = (
    ROOT
    / "external_data/hte/PRISM23Q2/reports/"
    "hte08_action_biology_feature_manifest.json"
)


def sha256_file(path: Path) -> str:
    return h5.sha256_file(path)


def cp_upper(x: int, n: int, alpha: float = 0.005) -> float:
    if x >= n:
        return 1.0
    return float(beta_distribution.ppf(1 - alpha, x + 1, n - x))


def lcb(values: np.ndarray, alpha: float = 0.025) -> float:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    if sd == 0:
        return mean
    return mean - float(student_t.ppf(1 - alpha, len(values) - 1)) * (
        sd / math.sqrt(len(values))
    )


def close(a: Any, b: Any) -> bool:
    try:
        left = float(a)
        right = float(b)
    except (TypeError, ValueError):
        return a == b
    if math.isnan(left) and math.isnan(right):
        return True
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)


def main() -> int:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, details: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "details": details})

    cfg = json.loads(CONFIG.read_text())
    partition_seal = json.loads(PARTITION_SEAL.read_text())
    feature_manifest = json.loads(FEATURE_MANIFEST.read_text())
    development_seal = json.loads(
        (OUTPUT / "development/development_seal.json").read_text()
    )
    calibration_summary = json.loads(
        (OUTPUT / "calibration/calibration_summary.json").read_text()
    )
    assignment_seal = json.loads(
        (OUTPUT / "assignment/locked_assignment_seal.json").read_text()
    )
    run_summary = json.loads(
        (OUTPUT / "evaluation/run_summary.json").read_text()
    )
    manifest = json.loads(
        (OUTPUT / "evaluation/manifest.json").read_text()
    )
    metrics = json.loads(
        (OUTPUT / "evaluation/locked_policy_metrics.json").read_text()
    )
    partition = pd.read_csv(PARTITION, dtype=str, keep_default_na=False)
    ledger = pd.read_csv(
        OUTPUT / "calibration/calibration_threshold_ledger.csv"
    )
    assignment = pd.read_csv(
        OUTPUT / "assignment/locked_policy_assignment_preoutcome.csv",
        dtype={"depmap_id": str},
        keep_default_na=False,
    )
    family = pd.read_csv(
        OUTPUT / "evaluation/locked_policy_family_results.csv",
        dtype={"depmap_id": str},
        keep_default_na=False,
    )

    required = [
        OUTPUT / "development/development_policy_artifact.joblib",
        OUTPUT / "development/development_seal.json",
        OUTPUT / "calibration/calibration_threshold_ledger.csv",
        OUTPUT / "calibration/calibration_summary.json",
        OUTPUT / "assignment/locked_policy_assignment_preoutcome.csv",
        OUTPUT / "assignment/locked_assignment_seal.json",
        OUTPUT / "evaluation/locked_policy_family_results.csv",
        OUTPUT / "evaluation/locked_policy_metrics.json",
        OUTPUT / "evaluation/run_summary.json",
        OUTPUT / "evaluation/manifest.json",
    ]
    check(
        "required_artifacts_present",
        all(path.is_file() for path in required),
        [str(path.relative_to(ROOT)) for path in required],
    )
    check(
        "outcome_blind_partition_and_features",
        partition_seal["matrix_body_rows_read_by_partition_program"] == 0
        and partition_seal["partition_sha256"] == sha256_file(PARTITION)
        and feature_manifest["outcome_matrix_body_rows_read"] == 0
        and not feature_manifest["outcome_values_used"],
        {
            "partition_rows_read": partition_seal[
                "matrix_body_rows_read_by_partition_program"
            ],
            "feature_rows_read": feature_manifest[
                "outcome_matrix_body_rows_read"
            ],
        },
    )
    expected_counts = {
        "DEVELOPMENT": 414,
        "CALIBRATION": 230,
        "LOCKED_EVALUATION": 275,
    }
    check(
        "partition_unique_and_counts_fixed",
        len(partition) == 919
        and partition["depmap_id"].nunique() == 919
        and partition["partition"].value_counts().to_dict() == expected_counts,
        partition["partition"].value_counts().to_dict(),
    )
    check(
        "development_sealed_before_later_outcomes",
        development_seal["calibration_columns_opened"] == 0
        and development_seal["locked_columns_opened"] == 0
        and development_seal["artifact_sha256"]
        == sha256_file(
            OUTPUT / "development/development_policy_artifact.joblib"
        ),
        {
            "calibration_opened": development_seal[
                "calibration_columns_opened"
            ],
            "locked_opened": development_seal["locked_columns_opened"],
        },
    )
    check(
        "locked_assignment_sealed_before_locked_opening",
        assignment_seal["locked_outcome_columns_opened_before_assignment"] == 0
        and assignment_seal["assignment_sha256"]
        == sha256_file(
            OUTPUT / "assignment/locked_policy_assignment_preoutcome.csv"
        )
        and assignment[
            "produced_before_locked_outcome_opening"
        ].astype(bool).all(),
        {
            "assignments": len(assignment),
            "locked_opened_before": assignment_seal[
                "locked_outcome_columns_opened_before_assignment"
            ],
        },
    )
    check(
        "complete_case_counts_match",
        run_summary["complete_case_counts"]
        == {
            "DEVELOPMENT": 234,
            "CALIBRATION": 127,
            "LOCKED_EVALUATION": 160,
        },
        run_summary["complete_case_counts"],
    )
    check(
        "calibration_has_no_joint_candidate",
        len(ledger) == 12
        and not ledger["joint_eligible"].astype(bool).any()
        and calibration_summary["joint_candidate_found"] is False
        and calibration_summary["selected_threshold"] is None,
        {
            "risk_eligible": int(ledger["risk_eligible"].astype(bool).sum()),
            "joint_eligible": int(
                ledger["joint_eligible"].astype(bool).sum()
            ),
        },
    )
    locked_partition_ids = set(
        partition.loc[
            partition["partition"].eq("LOCKED_EVALUATION"), "depmap_id"
        ]
    )
    check(
        "all_275_locked_assignments_are_preassigned_and_fallback",
        len(assignment) == 275
        and assignment["depmap_id"].nunique() == 275
        and set(assignment["depmap_id"]) == locked_partition_ids
        and assignment["selected_action"].eq("K2").all()
        and not assignment["active"].astype(bool).any(),
        assignment["selected_action"].value_counts().to_dict(),
    )
    expected_policies = [
        "always-K2",
        "always-K4",
        "harm-screened ENB tau=0",
        "harm-screened simple margin tau=0.01",
        "calibration risk-only gate",
        "OPAL PRISM joint gate",
    ]
    check(
        "locked_policy_rows_complete",
        family.groupby("policy").size().reindex(expected_policies).eq(160).all()
        and set(family["depmap_id"]).issubset(locked_partition_ids),
        family.groupby("policy").size().to_dict(),
    )
    metric_map = {item["policy"]: item for item in metrics}
    errors = []
    for policy in expected_policies:
        rows = family.loc[family["policy"].eq(policy)]
        reported = metric_map[policy]
        null = rows["truth_stratum_evaluation_only"].eq("NULL")
        positive = rows["truth_stratum_evaluation_only"].eq("POSITIVE")
        active = rows["active"].astype(bool)
        beneficial = rows["beneficial_activation"].astype(bool)
        false = int((null & active).sum())
        gains = rows["paired_gain_vs_K2"].astype(float).to_numpy()
        expected = {
            "false_activation_count": false,
            "false_activation_cp_upper_99_5": cp_upper(
                false, int(null.sum())
            ),
            "activation_count": int(active.sum()),
            "activation_coverage": float(active.mean()),
            "positive_sensitivity_point": (
                int((positive & active).sum()) / int(positive.sum())
            ),
            "positive_beneficial_action_sensitivity_point": (
                int((positive & beneficial).sum()) / int(positive.sum())
            ),
            "mean_executed_gain": float(gains.mean()),
            "total_executed_gain": float(gains.sum()),
            "paired_t_lcb_97_5": lcb(gains),
        }
        for key, value in expected.items():
            if not close(value, reported[key]):
                errors.append(f"{policy}:{key}:{value}!={reported[key]}")
    check(
        "locked_metrics_independently_recalculated",
        not errors,
        errors or "all six locked summaries agree",
    )
    check(
        "locked_truth_counts_are_exact",
        run_summary["locked_truth_counts"] == {"NULL": 158, "POSITIVE": 2}
        and all(
            item["truth_counts"]
            == {"NULL": 158, "AMBIGUOUS": 0, "POSITIVE": 2}
            for item in metrics
        ),
        run_summary["locked_truth_counts"],
    )
    opal = metric_map["OPAL PRISM joint gate"]
    check(
        "final_opal_policy_is_trivial_fallback",
        opal["activation_count"] == 0
        and opal["false_activation"] == "0/158"
        and opal["positive_sensitivity"] == "0/2"
        and opal["paired_t_lcb_97_5"] == 0.0,
        {
            "activation": opal["activation"],
            "false_activation": opal["false_activation"],
            "positive_sensitivity": opal["positive_sensitivity"],
            "lcb": opal["paired_t_lcb_97_5"],
        },
    )
    model = joblib.load(
        OUTPUT / "development/development_policy_artifact.joblib"
    )
    check(
        "development_artifact_loads",
        set(model["benefit_models"]) == {"K1", "K4"}
        and len(model["compound_keys"]) == 4
        and close(model["robust_scale_iqr"], 2.3618673729749995),
        {
            "compound_keys": model["compound_keys"],
            "scale": model["robust_scale_iqr"],
        },
    )
    manifest_errors = []
    if manifest["config_sha256"] != sha256_file(CONFIG):
        manifest_errors.append("config")
    if manifest["protocol_sha256"] != sha256_file(PROTOCOL):
        manifest_errors.append("protocol")
    if manifest["implementation_sha256"] != sha256_file(IMPLEMENTATION):
        manifest_errors.append("implementation")
    for relative, expected in manifest["output_hashes"].items():
        if sha256_file(OUTPUT / relative) != expected:
            manifest_errors.append(relative)
    check(
        "manifest_hashes_recomputed",
        not manifest_errors,
        manifest_errors or "all hashes agree",
    )
    check(
        "ctrp_history_unchanged",
        run_summary["ctrp_conclusion_modified"] is False
        and run_summary["protected_ctrp_tree_sha256_before"]
        == run_summary["protected_ctrp_tree_sha256_after"],
        run_summary["protected_ctrp_tree_sha256_after"],
    )
    check(
        "public_archive_limitation_explicit",
        "not newly generated external data"
        in run_summary["public_archive_limitation"],
        run_summary["public_archive_limitation"],
    )

    passed = sum(item["passed"] for item in checks)
    report = {
        "schema": "OPAL_HTE08_PRISM23Q2_VALIDATION_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASS" if passed == len(checks) else "FAIL",
        "checks_passed": passed,
        "checks_total": len(checks),
        "validated_output": str(OUTPUT.relative_to(ROOT)),
        "checks": checks,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
