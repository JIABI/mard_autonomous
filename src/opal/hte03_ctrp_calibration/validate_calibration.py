"""Fail-closed validator for HTE03 calibration artifacts."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

from opal.hte03_ctrp_calibration import calibration as C
from opal.hte03_ctrp import development as D


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _truth(value) -> bool:
    return str(value).lower() == "true"


def validate(output_dir: Path, expected_role: str | None = None) -> dict:
    raw = output_dir / "raw"
    reports = output_dir / "reports"
    names = [
        raw / "calibration_policy_assignment_preoutcome.csv",
        raw / "calibration_response_outcomes.csv",
        raw / "calibration_measured_value_ledger.csv",
        raw / "calibration_family_evaluation.csv",
        raw / "tau_calibration_ledger.csv",
        raw / "tau_unit_evaluation.csv",
        raw / "frozen_calibrated_policy_bundle.json",
        reports / "preoutcome_assignment_seal.json",
        reports / "outcome_isolation_audit.json",
        reports / "calibration_summary.json",
        reports / "manifest.json",
    ]
    checks: dict[str, bool] = {}
    checks["01_required_files"] = all(path.is_file() for path in names)
    if not checks["01_required_files"]:
        failed = [name for name, passed in checks.items() if not passed]
        return {
            "status": "HTE03_CALIBRATION_VALIDATION_FAIL",
            "n_checks": len(checks),
            "n_failed": len(failed),
            "failed": failed,
            "checks": checks,
        }
    manifest = D.read_json(reports / "manifest.json")
    seal = D.read_json(reports / "preoutcome_assignment_seal.json")
    isolation = D.read_json(reports / "outcome_isolation_audit.json")
    summary = D.read_json(reports / "calibration_summary.json")
    bundle = D.read_json(raw / "frozen_calibrated_policy_bundle.json")
    assignments = _rows(raw / "calibration_policy_assignment_preoutcome.csv")
    outcomes = _rows(raw / "calibration_response_outcomes.csv")
    values = _rows(raw / "calibration_measured_value_ledger.csv")
    family = _rows(raw / "calibration_family_evaluation.csv")
    tau = _rows(raw / "tau_calibration_ledger.csv")
    units = _rows(raw / "tau_unit_evaluation.csv")
    role = manifest.get("run_role")
    checks["02_role"] = expected_role is None or role == expected_role
    checks["03_calibration_only_manifest"] = (
        manifest.get("outcome_partitions_accessed") == ["CALIBRATION"]
        and manifest.get("development_outcomes_accessed_in_this_run") is False
        and manifest.get("locked_evaluation_outcomes_accessed") is False
        and manifest.get("hte04_locked_evaluation_run") is False
    )
    checks["04_no_formal_external_claim"] = (
        manifest.get("formal_evidence_eligible") is False
        and manifest.get("hte04_claim_evaluated") is False
    )
    assignment_path = raw / "calibration_policy_assignment_preoutcome.csv"
    checks["05_assignment_seal_hash"] = (
        seal.get("assignment_sha256") == D.sha256_file(assignment_path)
        == manifest.get("preoutcome_assignment_sha256")
    )
    checks["06_assignment_precedes_outcome_join"] = (
        seal.get("produced_before_calibration_outcome_join") is True
        and int(seal["sealed_unix_ns"])
        < int(manifest["outcome_join_started_unix_ns"])
        and manifest.get("assignment_sealed_before_outcome_join") is True
    )
    checks["07_isolation_semantics"] = (
        isolation.get("semantic_partitions_parsed") == ["CALIBRATION"]
        and int(isolation.get("development_auc_values_parsed", -1)) == 0
        and int(isolation.get("locked_evaluation_auc_values_parsed", -1)) == 0
        and isolation.get("outcome_clipping") is False
    )
    tables = [assignments, outcomes, values, family, units]
    checks["08_all_rows_calibration"] = all(
        all(row.get("partition") == "CALIBRATION" for row in table)
        for table in tables
    )
    family_ids = {row["family_id"] for row in assignments}
    panel_ids = {
        str(row["master_cpd_id"]) for row in C.load_development_bundle()["panel"]
    }
    checks["09_exact_family_count"] = (
        len(family_ids) == 244 == int(manifest["n_calibration_families"])
        and len(assignments) == 244
    )
    checks["10_complete_outcome_support"] = {
        (row["family_id"], row["master_cpd_id"]) for row in outcomes
    } == {
        (family_id, compound) for family_id in family_ids for compound in panel_ids
    }
    checks["11_normalized_auc_identity"] = all(
        math.isfinite(float(row["normalized_auc"]))
        and math.isfinite(float(row["efficacy"]))
        and abs(
            float(row["efficacy"]) - (1.0 - float(row["normalized_auc"]))
        ) < 1e-12
        for row in outcomes
    )
    checks["12_complete_measured_values"] = {
        (row["family_id"], row["action"]) for row in values
    } == {
        (family_id, action)
        for family_id in family_ids for action in D.ACTION_ORDER
    }
    value_identity = True
    for row in values:
        value_identity &= abs(
            float(row["measured_value"])
            - (
                float(row["max_selected_efficacy"])
                - float(row["incremental_cost"])
            )
        ) < 1e-12
        value_identity &= len(row["selected_compound_ids"].split("|")) == (
            D.ACTION_SLOTS[row["action"]]
        )
    checks["13_value_identity"] = bool(value_identity)
    checks["14_family_evaluation_complete"] = (
        len(family) == 244
        and {row["family_id"] for row in family} == family_ids
        and all(
            row["truth_stratum_evaluation_only"]
            in {"NULL", "AMBIGUOUS", "POSITIVE"}
            for row in family
        )
    )
    cfg = D.read_json(D.CONFIG)
    grid = [float(value) for value in cfg["calibration"]["threshold_grid"]]
    checks["15_tau_grid_exact"] = (
        len(tau) == len(grid)
        and [float(row["tau"]) for row in tau] == grid
        and all(
            row["activation_operator"]
            == "SCORE_STRICTLY_GREATER_THAN_TAU"
            for row in tau
        )
    )
    n_null = sum(
        row["truth_stratum_evaluation_only"] == "NULL" for row in family
    )
    checks["16_null_count_consistent"] = all(
        int(row["n_null_families"]) == n_null for row in tau
    )
    risk_alpha = float(cfg["calibration"]["risk_alpha"])
    risk_target = float(cfg["calibration"]["risk_target"])
    minimum = int(cfg["calibration"]["minimum_null_families"])
    cp_ok = True
    for row in tau:
        k = int(row["false_activations"])
        expected_ucb = C.cp_upper(k, n_null, risk_alpha)
        cp_ok &= abs(float(row["false_activation_cp_upper"]) - expected_ucb) < 1e-12
        expected_qualifies = (
            n_null >= minimum and expected_ucb <= risk_target
        )
        cp_ok &= _truth(row["qualifies_risk_rule"]) == expected_qualifies
    checks["17_exact_cp_reconstruction"] = bool(cp_ok)
    eligible = [
        float(row["tau"]) for row in tau if _truth(row["qualifies_risk_rule"])
    ]
    selected = [
        float(row["tau"]) for row in tau if _truth(row["selected_threshold"])
    ]
    if eligible:
        expected_tau = min(eligible)
        threshold_ok = selected == [expected_tau]
        threshold_ok &= bundle["selected_tau"] == expected_tau
        threshold_ok &= bundle["always_fallback"] is False
    else:
        threshold_ok = not selected
        threshold_ok &= bundle["selected_tau"] is None
        threshold_ok &= bundle["always_fallback"] is True
    checks["18_threshold_rule"] = bool(threshold_ok)
    checks["19_tau_unit_rows_complete"] = (
        len(units) == len(grid) * len(family_ids)
        and {
            (row["family_id"], float(row["tau"])) for row in units
        }
        == {
            (family_id, threshold)
            for family_id in family_ids for threshold in grid
        }
    )
    unit_identity = all(
        abs(
            float(row["paired_gain_vs_fixed"])
            - (
                float(row["executed_measured_value"])
                - float(row["fixed_measured_value"])
            )
        ) < 1e-12
        for row in units
    )
    checks["20_unit_gain_identity"] = unit_identity
    checks["21_bundle_development_hash"] = (
        bundle["development_bundle_sha256"] == D.sha256_file(C.DEV_BUNDLE)
        == manifest["development_bundle_sha256"]
    )
    checks["22_bundle_blocks_hte04"] = (
        bundle.get("hte04_locked_evaluation_permitted") is False
        and bundle.get("locked_evaluation_outcomes_accessed") is False
    )
    checks["23_summary_consistent"] = (
        summary["status"] == bundle["calibration_status"]
        == manifest["calibration_status"]
        and summary["selected_tau"] == bundle["selected_tau"]
        == manifest["selected_tau"]
        and summary["always_fallback"] == bundle["always_fallback"]
        == manifest["always_fallback"]
    )
    recomputed = C.assign_observables(
        C.calibration_observables(), C.load_development_bundle(), cfg
    )
    by_id = {row["family_id"]: row for row in assignments}
    assignment_ok = len(recomputed) == len(assignments)
    for expected in recomputed:
        observed = by_id.get(expected["family_id"], {})
        for key in (
            "fixed_action", "candidate_action", "score_status",
            "ranked_compound_ids", "decision_input_sha256",
        ):
            assignment_ok &= str(observed.get(key)) == str(expected[key])
        for key in (
            "predicted_candidate_value", "predicted_fixed_value",
            "predicted_contrast", "bootstrap_contrast_se", "score",
        ):
            assignment_ok &= abs(
                float(observed.get(key, "nan")) - float(expected[key])
            ) < 1e-12
    checks["24_assignment_reconstructs_from_observables"] = bool(assignment_ok)
    checks["25_no_author_pending"] = "AUTHOR_PENDING" not in json.dumps({
        "manifest": manifest, "seal": seal, "summary": summary, "bundle": bundle
    })
    checks["26_development_freeze_current"] = bool(
        C.verify_development_freeze()
    )
    checks["27_corrected_source_bound"] = (
        manifest["auc_source_corrigendum_freeze_sha256"]
        == D.sha256_file(D.CORRIGENDUM_FREEZE)
    )
    checks["28_no_locked_family_ids"] = not (
        family_ids
        & set(
            pd_id
            for pd_id in pd_read_locked_family_ids()
        )
    )
    failed = [name for name, passed in checks.items() if not passed]
    result = {
        "status": (
            "HTE03_CALIBRATION_VALIDATION_PASS"
            if not failed else "HTE03_CALIBRATION_VALIDATION_FAIL"
        ),
        "run_role": role,
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed": failed,
        "checks": checks,
    }
    D.write_json(reports / "validation_report.json", result)
    return result


def pd_read_locked_family_ids() -> set[str]:
    _, partitions, _ = D.frozen_registries()
    return set(
        partitions.loc[
            partitions["partition"].eq("LOCKED_EVALUATION"), "family_id"
        ].astype(str)
    )
