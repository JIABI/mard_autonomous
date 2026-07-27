"""Independent data-flow and numerical validator for the HTE evidence layer."""
from __future__ import annotations

import json
import math
from pathlib import Path

from opal.hte_exact import audit as A
from opal.hte_exact import common as C
from opal.hte_exact import engine as E


def _close(a, b, tol=1e-10) -> bool:
    if a in (None, "") and b in (None, ""):
        return True
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    if math.isnan(fa) and math.isnan(fb):
        return True
    return math.isclose(fa, fb, rel_tol=tol, abs_tol=tol)


def validate(
    config_path: str | Path,
    canonical_dir: str | Path,
    output_dir: str | Path,
) -> dict:
    config_path, canonical_dir, output_dir = map(Path, (config_path, canonical_dir, output_dir))
    cfg = C.read_json(config_path)
    raw, summary, reports = output_dir / "raw", output_dir / "summary", output_dir / "reports"
    checks: dict[str, bool] = {}
    audit = A.audit(config_path, canonical_dir)
    checks["01_compatibility_audit_pass"] = audit["status"] == "HTE_COMPATIBILITY_AUDIT_PASS"
    manifest_path = reports / "hte_analysis_manifest.json"
    checks["02_analysis_manifest_present"] = manifest_path.is_file()
    manifest = C.read_json(manifest_path) if manifest_path.is_file() else {}
    checks["03_config_hash_bound"] = manifest.get("config_sha256") == C.sha256_file(config_path)
    checks["04_source_manifest_hash_bound"] = (
        manifest.get("source_manifest_sha256") == C.sha256_file(canonical_dir / C.SOURCE_MANIFEST)
    )
    checks["05_outcome_hash_bound"] = (
        manifest.get("canonical_outcome_sha256") == C.sha256_file(canonical_dir / C.OUTCOME_FILE)
    )
    checks["06_observable_hash_bound"] = (
        manifest.get("canonical_observable_sha256") == C.sha256_file(canonical_dir / C.OBSERVABLE_FILE)
    )
    assignment_path = raw / C.ASSIGNMENT_FILE
    checks["07_assignment_file_sealed"] = (
        assignment_path.is_file()
        and manifest.get("assignment_sha256") == C.sha256_file(assignment_path)
    )
    seal_path = reports / "policy_assignment_seal.json"
    seal = C.read_json(seal_path) if seal_path.is_file() else {}
    checks["08_assignment_precedes_outcome_join"] = (
        seal.get("produced_before_locked_outcome_join") is True
        and seal.get("assignment_sha256") == manifest.get("assignment_sha256")
    )
    bundle_path = raw / "frozen_policy_bundle.json"
    checks["09_policy_bundle_hash_bound"] = (
        bundle_path.is_file()
        and manifest.get("policy_bundle_sha256") == C.sha256_file(bundle_path)
    )

    outcomes, observables, source_manifest = C.load_canonical(canonical_dir)
    locked_obs = [r for r in observables if r["partition"] == "LOCKED_EVALUATION"]
    locked_out = [r for r in outcomes if r["partition"] == "LOCKED_EVALUATION"]
    assignments = C.read_csv(assignment_path) if assignment_path.is_file() else []
    policy = C.RidgeValuePolicy.from_dict(C.read_json(bundle_path)) if bundle_path.is_file() else None
    recomputed_assignments = C.assign_policy(
        policy, locked_obs, policy_id=cfg["policy"]["policy_id"]
    ) if policy is not None else []
    observed_assignment = {C.unit_key(r): r for r in assignments}
    expected_assignment = {C.unit_key(r): r for r in recomputed_assignments}
    checks["10_assignment_units_recompute"] = set(observed_assignment) == set(expected_assignment)
    checks["11_selected_actions_recompute"] = checks["10_assignment_units_recompute"] and all(
        observed_assignment[k]["selected_action"] == expected_assignment[k]["selected_action"]
        for k in expected_assignment
    )
    checks["12_fallback_recomputes"] = checks["10_assignment_units_recompute"] and all(
        C.as_bool(observed_assignment[k]["fallback"]) == C.as_bool(expected_assignment[k]["fallback"])
        for k in expected_assignment
    )
    checks["13_predicted_gain_recomputes"] = checks["10_assignment_units_recompute"] and all(
        _close(observed_assignment[k]["predicted_gain"], expected_assignment[k]["predicted_gain"])
        for k in expected_assignment
    )
    checks["14_decision_input_hash_recomputes"] = checks["10_assignment_units_recompute"] and all(
        observed_assignment[k]["decision_input_sha256"] == expected_assignment[k]["decision_input_sha256"]
        for k in expected_assignment
    )
    checks["15_all_assignments_prejoin"] = all(
        C.as_bool(r["produced_before_outcome_join"]) for r in assignments
    )

    expected_units, expected_summary = C.evaluate_assignments(
        locked_out, assignments, list(cfg["registered_actions"]),
        policy.fixed_action if policy else "",
        cfg["outcome_orientation"], float(cfg["truth_strata"]["g0"]),
        float(cfg["truth_strata"]["g1"]),
        float(cfg["costs"]["information_cost_per_unit"]),
        interval_alpha=float(cfg["policy"]["risk_alpha"]),
    ) if assignments and policy else ([], [])
    actual_units = C.read_csv(raw / "exact_measured_unit_evaluation.csv") if (
        raw / "exact_measured_unit_evaluation.csv"
    ).is_file() else []
    actual_by_unit = {C.unit_key(r): r for r in actual_units}
    expected_by_unit = {C.unit_key(r): r for r in expected_units}
    checks["16_exact_unit_rows_recompute"] = set(actual_by_unit) == set(expected_by_unit)
    numeric_fields = [
        "measured_fixed_value", "measured_selected_value_before_information_cost",
        "information_cost", "measured_selected_value", "measured_oracle_value",
        "delta_vs_fixed", "oracle_headroom",
    ]
    checks["17_exact_numeric_values_recompute"] = checks["16_exact_unit_rows_recompute"] and all(
        _close(actual_by_unit[k][field], expected_by_unit[k][field])
        for k in expected_by_unit for field in numeric_fields
    )
    checks["18_truth_and_actions_recompute"] = checks["16_exact_unit_rows_recompute"] and all(
        all(actual_by_unit[k][field] == str(expected_by_unit[k][field])
            for field in ("truth_stratum", "selected_action", "oracle_action", "fixed_action"))
        for k in expected_by_unit
    )
    checks["19_exact_lookup_flag_true"] = all(
        C.as_bool(r["exact_counterfactual_lookup"]) for r in actual_units
    )

    actual_summary = C.read_csv(summary / "exact_measured_policy_summary.csv") if (
        summary / "exact_measured_policy_summary.csv"
    ).is_file() else []
    a_summary = {r["truth_stratum"]: r for r in actual_summary}
    e_summary = {r["truth_stratum"]: r for r in expected_summary}
    checks["20_summary_strata_recompute"] = set(a_summary) == set(e_summary)
    summary_numeric = [
        "n_units", "active_rate", "fallback_rate", "mean_delta_vs_fixed",
        "mean_oracle_headroom", "recovered_fraction",
    ]
    checks["21_summary_numbers_recompute"] = checks["20_summary_strata_recompute"] and all(
        _close(a_summary[k].get(field), e_summary[k].get(field))
        for k in e_summary for field in summary_numeric
    )
    checks["22_recovered_fraction_domain_guard"] = all(
        (
            float(r["mean_oracle_headroom"]) > 0
            and r["recovered_fraction_status"] == "DEFINED_POSITIVE_HEADROOM"
        ) or (
            float(r["mean_oracle_headroom"]) <= 0
            and r["recovered_fraction_status"] == "NOT_DEFINED_NONPOSITIVE_HEADROOM"
            and r.get("recovered_fraction") in ("", None)
        )
        for r in actual_summary if int(float(r["n_units"])) > 0
    )

    dev_out = [r for r in outcomes if r["partition"] == "DEVELOPMENT"]
    fixed, _ = C.select_fixed_action(
        dev_out, list(cfg["registered_actions"]), cfg["outcome_orientation"]
    )
    checks["23_fixed_action_development_only_recomputes"] = (
        policy is not None and policy.fixed_action == fixed
        and manifest.get("fixed_action_selected_on_development_only") == fixed
    )
    tau_rows = C.read_csv(raw / "tau_calibration_ledger.csv") if (
        raw / "tau_calibration_ledger.csv"
    ).is_file() else []
    checks["24_tau_single_score_family"] = bool(tau_rows) and all(
        C.as_bool(r["same_score_family"]) for r in tau_rows
    )
    selected_tau_rows = [r for r in tau_rows if C.as_bool(r["selected"])]
    checks["25_tau_selection_consistent"] = (
        (math.isinf(policy.tau) and not selected_tau_rows)
        or (
            len(selected_tau_rows) == 1
            and _close(selected_tau_rows[0]["tau"], policy.tau)
            and C.as_bool(selected_tau_rows[0]["risk_eligible"])
        )
    ) if policy else False
    checks["26_locked_outcomes_not_in_fit_or_calibration"] = (
        manifest.get("locked_outcomes_used_in_policy_fit_or_tau_selection") is False
    )
    checks["27_family_partitions_disjoint"] = audit["checks"].get(
        "13_family_level_partitions_disjoint", False
    )
    checks["28_complete_measured_action_support"] = audit["checks"].get(
        "20_complete_action_coverage_every_unit", False
    )
    checks["29_no_propensity_required_only_due_exact_coverage"] = (
        checks["28_complete_measured_action_support"]
        and source_manifest.get("static_potential_outcomes_supported") is True
    )
    checks["30_role_consistent"] = all(
        r.get("evidence_role") == cfg["run_role"]
        for r in assignments + actual_units + actual_summary + tau_rows
    )
    formal = cfg["run_role"] == C.EVIDENCE_ROLE
    checks["31_synthetic_never_formal"] = (
        not cfg.get("synthetic_fixture", False) or not formal
    )
    checks["32_formal_claim_boundary"] = (
        not formal or manifest.get("claim_boundary")
        == "OFFLINE_EXACT_COUNTERFACTUAL_POLICY_EVALUATION_ON_MEASURED_HTE"
    )
    checks["33_no_online_deployment_overclaim"] = (
        "prospective_online_deployment" in manifest.get("not_claimed", [])
    )
    checks["34_no_author_pending"] = "AUTHOR_PENDING" not in json.dumps(
        {"manifest": manifest, "config": cfg}, sort_keys=True
    )
    checks["35_protected_frozen_history_unchanged"] = E.protected_unchanged()

    failed = [name for name, passed in checks.items() if not passed]
    status = "HTE_EXACT_VALIDATION_PASS" if not failed else "HTE_EXACT_VALIDATION_FAIL"
    result = {
        "schema": "OPAL_HTE_EXACT_VALIDATION_V1",
        "status": status, "run_role": cfg["run_role"],
        "formal_evidence_eligible": bool(formal and not failed),
        "n_checks": len(checks), "n_failed": len(failed),
        "failed": failed, "checks": checks,
    }
    C.write_json(reports / "hte_validation.json", result)
    C.write_csv(
        reports / "hte_validation_checks.csv",
        [{"check": key, "pass": value} for key, value in checks.items()],
    )
    return result

