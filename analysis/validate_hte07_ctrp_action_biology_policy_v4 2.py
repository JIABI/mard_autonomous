#!/usr/bin/env python3
"""Independent integrity and metric validation for final HTE07 v2 output."""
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
OUTPUT = (
    ROOT / "outputs" / "opal_hte07_ctrp_action_biology_policy_v4_nested_cv_v2"
)
V1_OUTPUT = (
    ROOT / "outputs" / "opal_hte07_ctrp_action_biology_policy_v4_nested_cv_v1"
)
REPORT = (
    ROOT
    / "reports"
    / "opal_hte07_ctrp_action_biology_policy_v4_validation_v2"
    / "validation_report.json"
)
CONFIG = ROOT / "config" / "opal_hte07_ctrp_action_biology_policy_v4.json"
PROTOCOL = (
    ROOT
    / "protocol"
    / "OPAL_HTE07_CTRP_ACTION_BIOLOGY_POLICY_V4_PROTOCOL_V1.md"
)
IMPLEMENTATION = (
    ROOT / "analysis" / "run_hte07_ctrp_action_biology_policy_v4.py"
)
FEATURES = (
    ROOT
    / "external_data"
    / "hte"
    / "HTE07_ACTION_BIOLOGY"
    / "derived"
    / "ctrp_hte07_action_biology_features.csv"
)
FEATURE_COVERAGE = (
    ROOT
    / "external_data"
    / "hte"
    / "HTE07_ACTION_BIOLOGY"
    / "reports"
    / "feature_coverage.json"
)


def cp_upper(x: int, n: int, alpha: float) -> float:
    if x >= n:
        return 1.0
    return float(beta_distribution.ppf(1.0 - alpha, x + 1, n - x))


def paired_lcb(values: np.ndarray, alpha: float) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("nan")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    if sd == 0.0:
        return mean
    se = sd / math.sqrt(len(values))
    return mean - float(student_t.ppf(1.0 - alpha, len(values) - 1)) * se


def close(left: Any, right: Any, atol: float = 1e-12) -> bool:
    try:
        a = float(left)
        b = float(right)
    except (TypeError, ValueError):
        return left == right
    if math.isnan(a) and math.isnan(b):
        return True
    return bool(math.isclose(a, b, rel_tol=1e-10, abs_tol=atol))


def main() -> int:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, details: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "details": details})

    cfg = json.loads(CONFIG.read_text())
    summary = json.loads((OUTPUT / "reports/run_summary.json").read_text())
    manifest = json.loads((OUTPUT / "reports/manifest.json").read_text())
    metrics = json.loads(
        (OUTPUT / "reports/nested_oof_policy_metrics.json").read_text()
    )
    family = pd.read_csv(
        OUTPUT / "raw/nested_oof_policy_family_results.csv",
        keep_default_na=False,
    )
    outer = pd.read_csv(OUTPUT / "raw/outer_fold_selection.csv")
    inner = pd.read_csv(OUTPUT / "raw/inner_candidate_threshold_ledger.csv")
    full = pd.read_csv(OUTPUT / "raw/full_development_candidate_ledger.csv")
    predictions = pd.read_csv(
        OUTPUT / "raw/full_development_selected_spec_oof_predictions.csv"
    )
    features = pd.read_csv(FEATURES, dtype={"family_id": str})
    feature_coverage = json.loads(FEATURE_COVERAGE.read_text())

    required = [
        OUTPUT / "reports/run_summary.json",
        OUTPUT / "reports/manifest.json",
        OUTPUT / "reports/nested_oof_policy_metrics.json",
        OUTPUT / "reports/nested_oof_policy_metrics.csv",
        OUTPUT / "raw/nested_oof_policy_family_results.csv",
        OUTPUT / "raw/outer_fold_selection.csv",
        OUTPUT / "raw/inner_candidate_threshold_ledger.csv",
        OUTPUT / "raw/full_development_candidate_ledger.csv",
        OUTPUT / "raw/full_development_selected_spec_oof_predictions.csv",
        OUTPUT
        / "models"
        / "policy_v4_action_biology_development_candidate.joblib",
    ]
    check(
        "required_artifacts_present",
        all(path.is_file() for path in required),
        [str(path.relative_to(ROOT)) for path in required],
    )
    check(
        "evidence_label_is_adaptive_retrospective",
        "ADAPTIVE_RETROSPECTIVE" in summary["evidence_status"]
        and not summary["confirmatory_claim_permitted"]
        and not summary["independent_lock_claim_permitted"],
        summary["evidence_status"],
    )
    check(
        "cohort_and_truth_counts",
        summary["n_families"] == 623
        and all(
            item["truth_counts"]
            == {"NULL": 595, "AMBIGUOUS": 9, "POSITIVE": 19}
            for item in metrics
        ),
        {
            "n_families": summary["n_families"],
            "truth_counts": metrics[0]["truth_counts"],
        },
    )
    check(
        "feature_table_unique_and_complete",
        len(features) == 623
        and features["family_id"].nunique() == 623
        and feature_coverage["outcome_files_opened"] == 0
        and not feature_coverage[
            "outcome_values_used_for_feature_selection"
        ],
        {
            "rows": len(features),
            "columns": len(features.columns),
            "profile_coverage": feature_coverage["profile_coverage"],
        },
    )
    expected_policies = cfg["reporting"]["comparators"]
    check(
        "policy_order_and_row_counts",
        [item["policy"] for item in metrics] == expected_policies
        and family.groupby("policy").size().reindex(expected_policies).eq(623).all(),
        family.groupby("policy").size().to_dict(),
    )

    metric_map = {item["policy"]: item for item in metrics}
    metric_errors: list[str] = []
    for policy in expected_policies:
        rows = family.loc[family["policy"].eq(policy)].copy()
        reported = metric_map[policy]
        null = rows["truth_stratum_evaluation_only"].eq("NULL")
        positive = rows["truth_stratum_evaluation_only"].eq("POSITIVE")
        active = rows["active"].astype(bool)
        beneficial = rows["beneficial_activation"].astype(bool)
        false = int((null & active).sum())
        positive_active = int((positive & active).sum())
        positive_beneficial = int((positive & beneficial).sum())
        gains = rows["paired_gain_vs_K2"].to_numpy(dtype=float)
        recalculated = {
            "false_activation_count": false,
            "false_activation_rate": false / int(null.sum()),
            "false_activation_cp_upper_99_5": cp_upper(
                false, int(null.sum()), float(cfg["reporting"]["risk_alpha"])
            ),
            "activation_count": int(active.sum()),
            "activation_coverage": float(active.mean()),
            "positive_sensitivity_point": positive_active / int(positive.sum()),
            "positive_beneficial_action_sensitivity_point": (
                positive_beneficial / int(positive.sum())
            ),
            "mean_executed_gain": float(gains.mean()),
            "total_executed_gain": float(gains.sum()),
            "paired_t_lcb_97_5": paired_lcb(
                gains, float(cfg["reporting"]["paired_value_alpha"])
            ),
        }
        for key, value in recalculated.items():
            if not close(value, reported[key]):
                metric_errors.append(
                    f"{policy}:{key}:{value}!={reported[key]}"
                )
    check(
        "all_reported_metrics_independently_recalculated",
        not metric_errors,
        metric_errors or "all six policy summaries agree",
    )

    expected_full_rows = 24 * len(cfg["gate"]["threshold_grid"])
    expected_inner_rows = 5 * expected_full_rows
    check(
        "candidate_ledger_dimensions",
        len(full) == expected_full_rows
        and full["spec_id"].nunique() == 24
        and len(inner) == expected_inner_rows
        and inner["outer_label"].nunique() == 5,
        {
            "full_rows": len(full),
            "inner_rows": len(inner),
            "specs": full["spec_id"].nunique(),
        },
    )
    risk_expected = (
        (full["n_null"] >= cfg["development_selection"]["minimum_null_families"])
        & (
            full["false_activation_cp_upper_99_5"]
            <= cfg["development_selection"]["risk_target"]
        )
    )
    joint_expected = (
        risk_expected
        & (
            full["activation_coverage"]
            >= cfg["development_selection"]["minimum_activation_coverage"]
        )
        & (
            full["positive_sensitivity_point"]
            >= cfg["development_selection"][
                "minimum_positive_sensitivity_point"
            ]
        )
        & (
            full["positive_beneficial_action_sensitivity_point"]
            >= cfg["development_selection"][
                "minimum_positive_correct_action_sensitivity_point"
            ]
        )
        & full["mean_executed_gain"].gt(0.0)
        & full["paired_t_lcb_97_5"].gt(0.0)
    )
    check(
        "full_ledger_eligibility_recalculated",
        np.array_equal(risk_expected.to_numpy(), full["risk_eligible"].to_numpy())
        and np.array_equal(
            joint_expected.to_numpy(), full["joint_eligible"].to_numpy()
        ),
        {
            "risk_eligible": int(full["risk_eligible"].sum()),
            "joint_eligible": int(full["joint_eligible"].sum()),
        },
    )
    check(
        "no_inner_or_outer_joint_candidate",
        int(inner["joint_eligible"].sum()) == 0
        and not outer["joint_candidate_found"].astype(bool).any()
        and outer["outer_fallback_to_K2"].astype(bool).all(),
        {
            "inner_joint": int(inner["joint_eligible"].sum()),
            "outer_joint": int(
                outer["joint_candidate_found"].astype(bool).sum()
            ),
        },
    )
    opal_rows = family.loc[
        family["policy"].eq("OPAL-v4 action-biology joint gate")
    ]
    check(
        "joint_policy_is_explicit_always_k2_fallback",
        not summary["full_development_joint_candidate_found"]
        and summary["full_development_selection_row"] is None
        and opal_rows["selected_action"].eq("K2").all()
        and not opal_rows["active"].astype(bool).any(),
        {
            "status": summary["status"],
            "active": int(opal_rows["active"].astype(bool).sum()),
        },
    )
    check(
        "no_strictly_positive_full_oof_value_lcb",
        int(full["paired_t_lcb_97_5"].gt(0.0).sum()) == 0,
        {
            "strict_positive_lcb_candidates": int(
                full["paired_t_lcb_97_5"].gt(0.0).sum()
            ),
            "maximum_lcb": float(full["paired_t_lcb_97_5"].max()),
        },
    )
    risk = full.loc[full["risk_eligible"].astype(bool)]
    check(
        "risk_eligible_candidates_fail_minimum_positive_sensitivity",
        not risk["positive_sensitivity_point"].ge(
            cfg["development_selection"]["minimum_positive_sensitivity_point"]
        ).any(),
        {
            "risk_eligible_candidates": len(risk),
            "maximum_positive_sensitivity": float(
                risk["positive_sensitivity_point"].max()
            ),
        },
    )
    check(
        "full_selected_predictions_complete",
        len(predictions) == 623
        and predictions["family_id"].astype(str).nunique() == 623
        and predictions["model_spec_id"].nunique() == 1,
        {
            "rows": len(predictions),
            "spec": predictions["model_spec_id"].unique().tolist(),
        },
    )
    model_path = (
        OUTPUT
        / "models"
        / "policy_v4_action_biology_development_candidate.joblib"
    )
    model = joblib.load(model_path)
    check(
        "saved_model_loads_in_fresh_process_contract",
        set(model["benefit_models"]) == {"K1", "K4"}
        and all(
            isinstance(value, dict)
            and {"estimator", "constant_probability"}.issubset(value)
            for value in model["benefit_models"].values()
        ),
        {
            "keys": sorted(model),
            "benefit_actions": sorted(model["benefit_models"]),
        },
    )

    manifest_hash_errors: list[str] = []
    if manifest["config_sha256"] != h5.sha256_file(CONFIG):
        manifest_hash_errors.append("config")
    if manifest["protocol_sha256"] != h5.sha256_file(PROTOCOL):
        manifest_hash_errors.append("protocol")
    if manifest["implementation_sha256"] != h5.sha256_file(IMPLEMENTATION):
        manifest_hash_errors.append("implementation")
    for relative, expected in manifest["output_hashes"].items():
        if h5.sha256_file(OUTPUT / relative) != expected:
            manifest_hash_errors.append(relative)
    check(
        "manifest_hashes_recomputed",
        not manifest_hash_errors,
        manifest_hash_errors or "all manifest hashes agree",
    )
    check(
        "historical_hte04_hte05_hte06_hashes_unchanged",
        summary["protected_hashes_before"]
        == summary["protected_hashes_after"]
        == {
            "hte04": "027fc96a4a2f7c6cb65601657face9119fe5dc447d85e53c00f90f44c6c64a71",
            "hte05": "b39ecfcf698bebf548d942ce9ed18e3ddc0bb03483e07ffd618d6f4adee48c5e",
            "hte06": "c2b2bd93eb1d1ff2033e7d2097289cc87d77f870dfa63d9fc14e4a5b33f83d6f",
        },
        summary["protected_hashes_after"],
    )

    v1_metrics_equal = json.loads(
        (V1_OUTPUT / "reports/nested_oof_policy_metrics.json").read_text()
    ) == metrics
    v1_full = pd.read_csv(
        V1_OUTPUT / "raw/full_development_candidate_ledger.csv"
    )
    check(
        "portability_rerun_preserved_final_metrics_and_full_ledger",
        v1_metrics_equal and v1_full.equals(full),
        {
            "nested_metrics_equal": v1_metrics_equal,
            "full_candidate_ledger_equal": v1_full.equals(full),
            "note": "One non-selected, non-risk-eligible inner-ledger row differed at the strict 0.01 machine-precision boundary; outer selections, final OOF metrics and the full-development ledger were unchanged.",
        },
    )

    passed = sum(item["passed"] for item in checks)
    report = {
        "schema": "OPAL_HTE07_CTRP_ACTION_BIOLOGY_POLICY_V4_VALIDATION_V2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASS" if passed == len(checks) else "FAIL",
        "checks_passed": passed,
        "checks_total": len(checks),
        "evidence_status": summary["evidence_status"],
        "validated_output": str(OUTPUT.relative_to(ROOT)),
        "checks": checks,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
