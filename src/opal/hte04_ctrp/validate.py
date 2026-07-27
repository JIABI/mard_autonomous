"""Fail-closed validators for HTE04 assignment and locked evaluation."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pandas as pd

from opal.hte03_ctrp import development as D
from opal.hte04_ctrp import evaluation as E


def _json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def validate_assignment(output_dir: Path) -> dict:
    raw = output_dir / "raw"
    reports = output_dir / "reports"
    required = [
        raw / "locked_policy_assignment_preoutcome.csv",
        reports / "assignment_summary.json",
        reports / "preoutcome_assignment_seal.json",
        reports / "manifest.json",
    ]
    checks: dict[str, bool] = {"01_required_files": all(p.is_file() for p in required)}
    if not checks["01_required_files"]:
        failed = [key for key, value in checks.items() if not value]
        return {
            "status": "HTE04_ASSIGNMENT_VALIDATION_FAIL",
            "checks": checks, "failed": failed, "n_checks": len(checks),
            "n_failed": len(failed),
        }
    rows = _rows(required[0])
    summary = _json(required[1])
    seal = _json(required[2])
    manifest = _json(required[3])
    checks["02_role"] = manifest.get("run_role") == E.ASSIGNMENT_ROLE
    checks["03_no_outcome_access"] = (
        manifest.get("outcome_partitions_accessed") == []
        and manifest.get("locked_evaluation_outcomes_accessed") is False
        and manifest.get("formal_outcome_claim_evaluated") is False
    )
    checks["04_assignment_seal_hash"] = (
        seal.get("assignment_sha256") == D.sha256_file(required[0])
        and manifest.get("assignment_sha256") == seal.get("assignment_sha256")
    )
    checks["05_exact_family_count"] = (
        len(rows) == 254
        and len({row["family_id"] for row in rows}) == 254
        and int(seal.get("assignment_rows", -1)) == 254
    )
    checks["06_locked_partition_only"] = all(
        row.get("partition") == "LOCKED_EVALUATION" for row in rows
    )
    checks["07_observable_only_flags"] = all(
        _bool(row.get("produced_before_outcome_join"))
        and not _bool(row.get("locked_outcome_used_for_assignment"))
        for row in rows
    )
    calibrated, development = E.load_calibrated_bundle()
    cfg = D.load_frozen_contract()
    expected = E.build_locked_assignments(
        E.locked_observables(), development, calibrated, cfg
    )
    by_family = {row["family_id"]: row for row in rows}
    comparable = [
        "fixed_action", "candidate_action", "selected_action", "score_status",
        "ranked_compound_ids", "K1_compound_ids", "K2_compound_ids",
        "K4_compound_ids", "decision_input_sha256", "activation_operator",
    ]
    numeric = [
        "predicted_candidate_value", "predicted_fixed_value",
        "predicted_contrast", "bootstrap_contrast_se", "score", "selected_tau",
    ]
    booleans = ["forced_fallback", "active", "fallback"]
    recompute_ok = set(by_family) == {row["family_id"] for row in expected}
    if recompute_ok:
        for expected_row in expected:
            actual = by_family[expected_row["family_id"]]
            if any(str(actual.get(key)) != str(expected_row.get(key)) for key in comparable):
                recompute_ok = False
                break
            if any(
                not math.isclose(
                    float(actual[key]), float(expected_row[key]),
                    rel_tol=0.0, abs_tol=1e-12,
                )
                for key in numeric
            ):
                recompute_ok = False
                break
            if any(_bool(actual[key]) != bool(expected_row[key]) for key in booleans):
                recompute_ok = False
                break
    checks["08_assignment_reconstructs_from_observables"] = recompute_ok
    checks["09_calibrated_rule_exact"] = all(
        float(row["selected_tau"]) == float(calibrated["selected_tau"])
        and row["fixed_action"] == calibrated["fixed_action"]
        and _bool(row["active"]) == (
            row["candidate_action"] != row["fixed_action"]
            and not _bool(row["forced_fallback"])
            and float(row["score"]) > float(row["selected_tau"])
        )
        and row["selected_action"] == (
            row["candidate_action"] if _bool(row["active"])
            else row["fixed_action"]
        )
        for row in rows
    )
    checks["10_summary_consistent"] = (
        int(summary.get("n_locked_families", -1)) == len(rows)
        and int(summary.get("active_count", -1))
        == sum(_bool(row["active"]) for row in rows)
        and int(summary.get("fallback_count", -1))
        == sum(_bool(row["fallback"]) for row in rows)
        and summary.get("locked_evaluation_outcomes_accessed") is False
    )
    checks["11_frozen_inputs_current"] = (
        seal.get("development_bundle_sha256") == D.sha256_file(E.C.DEV_BUNDLE)
        and seal.get("calibrated_bundle_sha256") == D.sha256_file(E.CAL_BUNDLE)
        and seal.get("calibration_freeze_sha256") == D.sha256_file(E.CAL_FREEZE)
    )
    text = "\n".join(path.read_text() for path in required if path.is_file())
    checks["12_no_pending_or_outcome_columns"] = (
        "AUTHOR_PENDING" not in text
        and "normalized_auc" not in rows[0]
        and "efficacy" not in rows[0]
        and "oracle_headroom" not in rows[0]
        and "truth_stratum" not in rows[0]
    )
    checks["13_family_index_hash"] = seal.get("family_index_sha256") == D.sha256_obj(
        [row["family_id"] for row in rows]
    )
    checks["14_calibration_freeze_current"] = bool(E.verify_calibration_freeze())
    failed = [key for key, value in checks.items() if not value]
    return {
        "status": (
            "HTE04_ASSIGNMENT_VALIDATION_PASS"
            if not failed else "HTE04_ASSIGNMENT_VALIDATION_FAIL"
        ),
        "checks": checks, "failed": failed, "n_checks": len(checks),
        "n_failed": len(failed),
    }


def validate_evaluation(
    output_dir: Path,
    assignment_dir: Path,
    expected_role: str,
) -> dict:
    raw = output_dir / "raw"
    reports = output_dir / "reports"
    required = [
        raw / "locked_policy_assignment_frozen.csv",
        raw / "locked_response_outcomes.csv",
        raw / "locked_family_primary_evaluation.csv",
        raw / "locked_cost_scale_evaluation.csv",
        raw / "locked_summary_by_stratum.csv",
        reports / "outcome_isolation_audit.json",
        reports / "locked_evaluation_summary.json",
        reports / "manifest.json",
    ]
    checks: dict[str, bool] = {"01_required_files": all(p.is_file() for p in required)}
    if not checks["01_required_files"]:
        failed = [key for key, value in checks.items() if not value]
        return {
            "status": "HTE04_LOCKED_EVALUATION_VALIDATION_FAIL",
            "checks": checks, "failed": failed, "n_checks": len(checks),
            "n_failed": len(failed),
        }
    assignment_validation = validate_assignment(assignment_dir)
    assignments = _rows(required[0])
    outcomes = pd.read_csv(required[1], dtype={"family_id": str, "master_cpd_id": str})
    primary = _rows(required[2])
    scales = _rows(required[3])
    isolation = _json(required[5])
    summary = _json(required[6])
    manifest = _json(required[7])
    seal = _json(assignment_dir / "reports" / "preoutcome_assignment_seal.json")
    original_assignment = (
        assignment_dir / "raw" / "locked_policy_assignment_preoutcome.csv"
    )
    checks["02_assignment_validation"] = assignment_validation["n_failed"] == 0
    checks["03_role"] = manifest.get("run_role") == expected_role
    checks["04_locked_partition_only"] = (
        manifest.get("outcome_partitions_accessed") == ["LOCKED_EVALUATION"]
        and manifest.get("locked_evaluation_outcomes_accessed") is True
        and all(row.get("partition") == "LOCKED_EVALUATION" for row in assignments)
        and set(outcomes["partition"].astype(str)) == {"LOCKED_EVALUATION"}
    )
    checks["05_assignment_unchanged"] = (
        manifest.get("assignment_sha256") == seal.get("assignment_sha256")
        and D.sha256_file(required[0]) == D.sha256_file(original_assignment)
    )
    checks["06_assignment_precedes_outcome_join"] = (
        manifest.get("assignment_sealed_before_outcome_join") is True
        and int(manifest.get("assignment_sealed_unix_ns", 0))
        < int(manifest.get("outcome_join_started_unix_ns", 0))
    )
    checks["07_exact_family_and_outcome_support"] = (
        len(assignments) == 254
        and len(primary) == 254
        and len(outcomes) == 254 * 4
        and len(set(outcomes["family_id"].astype(str))) == 254
    )
    checks["08_normalized_auc_identity"] = all(
        math.isclose(
            float(row.efficacy), 1.0 - float(row.normalized_auc),
            rel_tol=0.0, abs_tol=1e-12,
        )
        for row in outcomes.itertuples()
    )
    checks["09_isolation_semantics"] = (
        isolation.get("semantic_partitions_parsed") == ["LOCKED_EVALUATION"]
        and isolation.get("development_auc_values_parsed") == 0
        and isolation.get("calibration_auc_values_parsed") == 0
        and isolation.get("outcome_clipping") is False
    )
    checks["10_primary_cost_scale"] = (
        len(scales) == 254 * 4
        and {float(row["lambda"]) for row in scales} == {0.0, 0.005, 0.01, 0.02}
        and len([row for row in scales if row["cost_scale"] == "PRIMARY"]) == 254
    )
    cfg = D.load_frozen_contract()
    _, development = E.load_calibrated_bundle()
    recomputed = E.evaluate_locked(assignments, outcomes, development, cfg)
    checks["11_summary_exact_reconstruction"] = recomputed["summary"] == summary
    actual_primary = {row["family_id"]: row for row in primary}
    recomputed_primary = {
        row["family_id"]: row for row in recomputed["primary_rows"]
    }
    numeric = [
        "fixed_measured_value", "selected_measured_value",
        "oracle_measured_value", "paired_gain_vs_fixed", "oracle_headroom",
    ]
    identity_ok = set(actual_primary) == set(recomputed_primary)
    if identity_ok:
        for family, expected in recomputed_primary.items():
            actual = actual_primary[family]
            if (
                actual["selected_action"] != expected["selected_action"]
                or actual["truth_stratum_evaluation_only"]
                != expected["truth_stratum_evaluation_only"]
                or any(
                    not math.isclose(
                        float(actual[key]), float(expected[key]),
                        rel_tol=0.0, abs_tol=1e-12,
                    )
                    for key in numeric
                )
            ):
                identity_ok = False
                break
    checks["12_measured_value_identity"] = identity_ok
    null = summary["null_risk"]
    checks["13_exact_cp_reconstruction"] = math.isclose(
        float(null["exact_cp_upper"]),
        E.cp_upper(
            int(null["false_activations"]),
            int(null["n_null"]),
            float(null["exact_cp_upper_alpha"]),
        ),
        rel_tol=0.0, abs_tol=1e-12,
    )
    paired = summary["paired_value"]
    reconstructed_paired = E.paired_t_bounds(
        pd.Series([float(row["paired_gain_vs_fixed"]) for row in primary]).to_numpy(),
        float(paired["one_sided_alpha"]),
    )
    checks["14_paired_bound_reconstruction"] = all(
        (
            math.isnan(float(paired[key])) and math.isnan(float(value))
        ) or math.isclose(
            float(paired[key]), float(value), rel_tol=0.0, abs_tol=1e-12
        )
        for key, value in reconstructed_paired.items()
    )
    risk_supported = (
        int(null["n_null"]) >= int(null["minimum_null"])
        and float(null["exact_cp_upper"]) <= float(null["risk_target"])
    )
    value_supported = float(paired["lower"]) > 0.0
    adverse = float(paired["upper"]) < 0.0
    expected_status = (
        "FAIL_SIGNIFICANT_ADVERSE_PAIRED_VALUE" if adverse
        else "SUPPORTED" if risk_supported and value_supported
        else "NOT_SUPPORTED_NULL_RISK" if not risk_supported
        else "NOT_SUPPORTED_VALUE_LOWER_BOUND"
    )
    checks["15_primary_status_logic"] = summary.get("primary_status") == expected_status
    checks["16_sensitivity_nonbinding"] = (
        summary["positive_sensitivity_estimation_only"]["binding_threshold"] is None
    )
    checks["17_recovered_fraction_guard"] = all(
        (
            row["recovered_fraction_status"] == "DEFINED_POSITIVE_HEADROOM"
            and row["recovered_fraction"] not in {"", None}
        ) or (
            row["recovered_fraction_status"]
            == "NOT_DEFINED_NONPOSITIVE_OR_EMPTY_HEADROOM"
            and row["recovered_fraction"] in {"", None}
        )
        for row in _rows(required[4])
    )
    checks["18_formal_role_semantics"] = (
        (
            expected_role == E.EVALUATION_ROLE
            and manifest.get("formal_evidence_eligible") is True
            and manifest.get("one_time_locked_evaluation") is True
        ) or (
            expected_role == E.SMOKE_ROLE
            and manifest.get("formal_evidence_eligible") is False
            and manifest.get("one_time_locked_evaluation") is False
        )
    )
    text = "\n".join(path.read_text() for path in required if path.is_file())
    checks["19_no_pending_or_nonfinite_text"] = (
        "AUTHOR_PENDING" not in text
        and "NaN" not in text
        and "Infinity" not in text
    )
    checks["20_no_online_or_economic_overclaim"] = (
        summary.get("online_deployment_claim") is False
        and summary.get("facility_economics_claim") is False
        and summary.get("offline_exact_counterfactual_measured_outcomes") is True
    )
    failed = [key for key, value in checks.items() if not value]
    return {
        "status": (
            "HTE04_LOCKED_EVALUATION_VALIDATION_PASS"
            if not failed else "HTE04_LOCKED_EVALUATION_VALIDATION_FAIL"
        ),
        "run_role": expected_role,
        "checks": checks, "failed": failed, "n_checks": len(checks),
        "n_failed": len(failed),
    }
