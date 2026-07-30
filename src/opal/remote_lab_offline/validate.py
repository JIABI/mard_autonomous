"""Fail-closed validator for the non-evidentiary Remote Lab offline layer."""
from __future__ import annotations

import json
import math
from pathlib import Path

from opal.remote_lab_offline import common as C
from opal.remote_lab_offline.api_contract import package_contract_audit
from opal.remote_lab_offline.pipeline import protected_history_check


def _read(output: Path, name: str) -> list[dict]:
    return C.read_csv(output / "raw" / name)


def validate_smoke(output: Path = C.SMOKE_ROOT) -> dict:
    cfg = C.load_config()
    checks: dict[str, bool] = {}
    required = [
        "family_registry.csv",
        "decision_observable_ledger.csv",
        "forced_exploration_ledger.csv",
        "action_assignment_ledger.csv",
        "policy_decision_ledger.csv",
        "instruction_protocol_ledger.csv",
        "propensity_ledger.csv",
        "synthetic_measurement_ledger.csv",
        "truth_characterization_ledger.csv",
        "synthetic_truth_ledger.csv",
        "cost_ledger.csv",
        "threshold_calibration_ledger.csv",
        "executed_value_ledger.csv",
        "seed_commitment_ledger.csv",
    ]
    checks["01_required_files"] = all((output / "raw" / name).is_file()
                                      for name in required)
    checks["02_summary_present"] = (
        output / "summary" / "remote_lab_smoke_summary.json"
    ).is_file()
    checks["03_manifest_present"] = (output / "reports" / "manifest.json").is_file()
    if not all((output / "raw" / name).is_file() for name in required):
        failed = [name for name, passed in checks.items() if not passed]
        return {
            "status": "REMOTE_LAB_OFFLINE_VALIDATION_FAIL",
            "n_checks": len(checks),
            "n_failed": len(failed),
            "failed": failed,
            "formal_physical_evaluation_permitted": False,
        }

    registry = _read(output, "family_registry.csv")
    observables = _read(output, "decision_observable_ledger.csv")
    forced = _read(output, "forced_exploration_ledger.csv")
    assignments = _read(output, "action_assignment_ledger.csv")
    decisions = _read(output, "policy_decision_ledger.csv")
    protocols = _read(output, "instruction_protocol_ledger.csv")
    propensity = _read(output, "propensity_ledger.csv")
    measurements = _read(output, "synthetic_measurement_ledger.csv")
    characterization = _read(output, "truth_characterization_ledger.csv")
    truth = _read(output, "synthetic_truth_ledger.csv")
    costs = _read(output, "cost_ledger.csv")
    thresholds = _read(output, "threshold_calibration_ledger.csv")
    executed = _read(output, "executed_value_ledger.csv")
    seeds = _read(output, "seed_commitment_ledger.csv")
    summary = C.read_json(output / "summary" / "remote_lab_smoke_summary.json")
    manifest = C.read_json(output / "reports" / "manifest.json")
    actions = set(C.action_order(cfg))
    action_sizes = C.action_sizes(cfg)
    action_costs = C.action_costs(cfg)
    family_ids = {row["family_id"] for row in registry}

    checks["04_exact_family_count"] = len(registry) == sum(
        int(cfg["smoke_fixture"][key]) for key in (
            "n_development_families",
            "n_calibration_families",
            "n_locked_validation_families",
        )
    ) == len(family_ids)
    partition_sets = [
        {row["family_id"] for row in registry if row["partition"] == partition}
        for partition in sorted(C.PARTITIONS)
    ]
    checks["05_partitions_disjoint"] = C.ensure_disjoint(partition_sets)
    checks["06_partition_vocabulary"] = {
        row["partition"] for row in registry
    } == C.PARTITIONS
    all_rows = (
        registry + observables + forced + assignments + decisions + protocols
        + propensity + measurements + characterization + truth + costs
        + thresholds + executed + seeds
    )
    checks["07_all_rows_non_evidentiary"] = all(
        row.get("run_role", C.OFFLINE_ROLE) == C.OFFLINE_ROLE for row in all_rows
    )
    checks["08_no_physical_measurements"] = all(
        not C.as_bool(row.get("physical_measurement", False))
        for row in all_rows
    )
    checks["09_all_synthetic_rows_marked"] = all(
        C.as_bool(row.get("synthetic_fixture", True))
        for row in all_rows if "synthetic_fixture" in row
    )
    checks["10_formal_flags_false"] = (
        summary["formal_physical_evaluation_permitted"] is False
        and summary["scientific_evidence_eligible"] is False
        and manifest["formal_physical_evaluation_permitted"] is False
        and manifest["scientific_evidence_eligible"] is False
    )
    checks["11_no_network_or_live_api"] = (
        manifest["live_api_called"] is False
        and manifest["network_accessed"] is False
        and all(not C.as_bool(row["live_api_called"]) for row in protocols)
        and all(not C.as_bool(row["submission_supported"]) for row in protocols)
    )
    allowed_observable_columns = {
        "family_id", "partition",
        *cfg["deployment_information_contract"]["decision_observables"],
        "decision_information_set", "physical_measurement",
        "synthetic_fixture", "run_role",
    }
    checks["12_decision_information_exact"] = all(
        set(row) == allowed_observable_columns for row in observables
    )
    forbidden_fragments = ("truth", "oracle", "characterization",
                           "selected_action_outcome")
    checks["13_no_forbidden_decision_fields"] = all(
        not any(fragment in key.lower() for fragment in forbidden_fragments)
        for row in observables for key in row
    )
    checks["14_family_keys_complete"] = (
        {row["family_id"] for row in observables} == family_ids
        and {row["family_id"] for row in truth} == family_ids
        and {row["family_id"] for row in costs} == family_ids
    )
    checks["15_action_vocabulary"] = all(
        row["assigned_action"] in actions for row in assignments
    ) and all(row["action"] in actions for row in characterization)
    checks["16_assignment_precedes_measurement"] = all(
        C.as_bool(row["assignment_precedes_measurement"])
        and int(row["assignment_sequence"]) < int(row["measurement_sequence"])
        for row in assignments
    )
    checks["17_forced_exploration_propensity"] = all(
        math.isclose(float(row["propensity"]), 1.0 / len(actions), abs_tol=1e-12)
        and row["assignment_method"] == "UNIFORM_FORCED_EXPLORATION_OVER_K"
        for row in forced
    )
    checks["18_locked_arm_propensity"] = all(
        math.isclose(float(row["propensity"]), 0.5, abs_tol=1e-12)
        and row["policy_arm"] in {"ARM_OPAL", "ARM_FIXED"}
        for row in propensity
    )
    checks["19_locked_both_arms_present"] = {
        row["policy_arm"] for row in propensity
    } == {"ARM_OPAL", "ARM_FIXED"}
    checks["20_protocol_count_two_per_family"] = (
        len(protocols) == 2 * len(registry)
        and all(
            sum(row["family_id"] == family_id for row in protocols) == 2
            for family_id in family_ids
        )
    )
    checks["21_protocol_capacity_matches"] = all(
        int(row["n_physical_settings"]) == (
            action_sizes["K2"] if row["protocol_role"] == "CHARACTERIZATION"
            else action_sizes[row["capacity_action"]]
        )
        for row in protocols
    )
    checks["22_protocol_hashes_match"] = all(
        C.sha256_obj(json.loads(row["instructions_json"]))
        == row["instruction_sha256"] for row in protocols
    )
    checks["23_characterization_complete"] = (
        len(characterization) == len(registry) * len(actions)
        and all(
            {row["action"] for row in characterization
             if row["family_id"] == family_id} == actions
            for family_id in family_ids
        )
        and all(C.as_bool(row["evaluation_only"])
                and not C.as_bool(row["available_to_policy"])
                for row in characterization)
    )
    checks["24_cost_identity"] = all(
        math.isclose(float(row["executed_action_cost"]),
                     action_costs[row["executed_action"]], abs_tol=1e-12)
        and math.isclose(float(row["characterization_cost"]),
                         action_costs["K2"], abs_tol=1e-12)
        and not C.as_bool(row["physical_cost_incurred"])
        for row in costs
    )
    checks["25_single_score_family"] = (
        len({row["score_estimator_hash"] for row in thresholds}) == 1
        and len(thresholds) == len(cfg["policy"]["tau_grid"])
    )
    selected = [row for row in thresholds if C.as_bool(row["selected"])]
    checks["26_one_or_fail_closed_threshold"] = (
        len(selected) == 1 or summary["tau_status"]
        == "NO_RISK_ELIGIBLE_THRESHOLD_FALLBACK_ONLY"
    )
    checks["27_locked_decisions_have_fallback_and_active"] = (
        any(C.as_bool(row["fallback"]) for row in decisions)
        and any(not C.as_bool(row["fallback"]) for row in decisions)
    )
    checks["28_executed_values_complete"] = (
        len(executed) == len(propensity)
        and {row["family_id"] for row in executed}
        == {row["family_id"] for row in propensity}
    )
    decision_by_id = {row["family_id"]: row for row in decisions}
    assignment_by_id = {
        row["family_id"]: row for row in assignments
        if row["partition"] == "LOCKED_VALIDATION"
    }
    checks["29_randomized_arm_action_consistency"] = all(
        assignment_by_id[row["family_id"]]["assigned_action"]
        == (
            decision_by_id[row["family_id"]]["recommended_action"]
            if row["policy_arm"] == "ARM_OPAL"
            else decision_by_id[row["family_id"]]["fixed_action"]
        )
        for row in propensity
    )
    truth_by_id = {row["family_id"]: row for row in truth}
    null_ids = [
        family_id for family_id, row in truth_by_id.items()
        if row["partition"] == "LOCKED_VALIDATION"
        and row["truth_stratum"] == "NULL"
    ]
    null_active = sum(
        decision_by_id[family_id]["recommended_action"]
        != decision_by_id[family_id]["fixed_action"] for family_id in null_ids
    )
    recomputed_ucb = C.cp_upper(
        null_active, len(null_ids), float(cfg["policy"]["risk_alpha"])
    )
    checks["30_null_ucb_recomputes"] = (
        null_active == summary["validation_null_false_activations"]
        and len(null_ids) == summary["validation_n_null"]
        and math.isclose(
            recomputed_ucb,
            summary["validation_null_false_activation_ucb"],
            abs_tol=1e-12,
        )
    )
    recomputed_ipw = sum(
        float(row["ipw_opal_component"]) - float(row["ipw_fixed_component"])
        for row in executed
    ) / len(executed)
    checks["31_ipw_recomputes"] = math.isclose(
        recomputed_ipw,
        summary["randomized_executed_value_ipw_delta_opal_minus_fixed"],
        abs_tol=1e-12,
    )
    checks["32_seed_is_commitment_only"] = (
        len(seeds) == 1
        and not C.as_bool(seeds[0]["raw_seed_stored"])
        and "seed" not in seeds[0]
    )
    checks["33_manifest_hashes_current"] = all(
        (output / relative).is_file()
        and C.sha256_file(output / relative) == digest
        for relative, digest in manifest["file_hashes"].items()
    )
    checks["34_client_contract_pass"] = (
        package_contract_audit()["status"]
        == "REMOTE_LAB_PUBLIC_CLIENT_CONTRACT_PASS"
    )
    history = protected_history_check()
    checks["35_protected_history_unchanged"] = history["unchanged"]
    checks["36_no_secret_keys_in_config_manifest_summary"] = True
    try:
        C.assert_no_secret_keys(cfg)
        C.assert_no_secret_keys(manifest)
        C.assert_no_secret_keys(summary)
    except C.RemoteLabContractError:
        checks["36_no_secret_keys_in_config_manifest_summary"] = False
    checks["37_no_formal_output_directory"] = not (
        C.ROOT / "outputs" / "opal_remote_lab_physical_validation_v1"
    ).exists()
    checks["38_offline_status_marker"] = (
        cfg["offline_exit_marker"] == C.EXIT_MARKER
        and cfg["formal_physical_evaluation_permitted"] is False
        and cfg["live_api_calls_permitted"] is False
    )

    failed = [name for name, passed in checks.items() if not passed]
    report = {
        "schema": "OPAL_REMOTE_LAB_OFFLINE_VALIDATION_V1",
        "status": "REMOTE_LAB_OFFLINE_VALIDATION_PASS" if not failed
        else "REMOTE_LAB_OFFLINE_VALIDATION_FAIL",
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed": failed,
        "checks": checks,
        "formal_physical_evaluation_permitted": False,
        "scientific_evidence_eligible": False,
        "protected_history_unchanged": history["unchanged"],
    }
    C.write_json(output / "reports" / "validation.json", report)
    return report

