"""Synthetic, value-free fixtures for the safe-return contract tests.

The numbers below are deliberately generated examples and are not official
LINCS or GR observations.
"""

from __future__ import annotations

import copy
from typing import Any

from safe_return_contract import (
    CLAIM_CEILING,
    DEVELOPMENT_HASH_KEYS,
    DIAGNOSTIC_KEYS,
    ESTIMAND_SCOPE,
    METHOD_KEYS,
    MISSING_ONLY_GENERALIZATION,
    PARTITIONS,
    PROTOCOL_ID,
    SCHEMA_VERSION,
    SCREEN_KEYS,
    SOURCE_KEYS,
    SUPPORT_FIELDS,
    SUPPORT_HASH_KEYS,
    _expected_status,
    _validate_aggregate_document,
    build_manifest,
    build_primary_registry_commitment_hashes,
    canonical_json_bytes,
)


HASHES = {
    key: format(index + 1, "064x")
    for index, key in enumerate((*DEVELOPMENT_HASH_KEYS, *SUPPORT_HASH_KEYS))
}
REGISTRY_LEAVES = {
    "CERTIFICATION/PRIMARY": format(101, "064x"),
    "FINAL_LOCK/PRIMARY": format(103, "064x"),
}
EVALUATION_HASHES = {
    "CERTIFICATION/PRIMARY": format(201, "064x"),
    "FINAL_LOCK/PRIMARY": format(203, "064x"),
}
MODEL_PAIR_SHA256 = format(301, "064x")


def _structural_go() -> dict[str, Any]:
    primary = {"LEARN": 1620, "CALIBRATION": 810, "CERTIFICATION": 810, "FINAL_LOCK": 809}
    components = {"LEARN": 42, "CALIBRATION": 21, "CERTIFICATION": 21, "FINAL_LOCK": 21}
    return {
        "source_checks": {key: "PASS" for key in SOURCE_KEYS},
        "representation_check": "PASS",
        "mapping_check": "PASS",
        "custody_check": "PASS",
        "estimand_scope": ESTIMAND_SCOPE,
        "primary_totals": {
            "components": 105,
            "direct_ids": 105,
            "episodes": 4049,
        },
        "excluded_xz_without_m": {
            "components": 2,
            "direct_ids": 2,
            "episodes": 70,
            "overlap_with_primary_components": 0,
            "overlap_with_primary_direct_ids": 0,
            "cross_source_candidate_inventory_direct_ids": 1,
            "signature_only_direct_ids": 1,
            "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
            "identifiers_returned": False,
            "partitioned": False,
            "action_authorized": False,
            "registry_authorized": False,
            "sensitivity_authorized": False,
        },
        "missing_only_generalization": MISSING_ONLY_GENERALIZATION,
        "partitions": {
            partition: {
                "components": components[partition],
                "primary_episodes": primary[partition],
                "nonpositive_dose_count": 0,
            }
            for partition in PARTITIONS
        },
    }


def _development_pristine() -> dict[str, Any]:
    return {
        "split_and_crossfit_check": None,
        "numerical_environment_check": None,
        "numerical_contract_check": None,
        "development_m_frame_check": None,
        "rule_freeze_status": "NOT_REACHED",
        "screen_summary": {key: None for key in SCREEN_KEYS},
        "artifact_hashes": {key: None for key in DEVELOPMENT_HASH_KEYS},
    }


def _development_go() -> dict[str, Any]:
    result = _development_pristine()
    for key in (
        "split_and_crossfit_check",
        "numerical_environment_check",
        "numerical_contract_check",
        "development_m_frame_check",
    ):
        result[key] = "PASS"
    result["rule_freeze_status"] = "FROZEN"
    result["screen_summary"] = {key: True for key in SCREEN_KEYS}
    result["artifact_hashes"] = {key: HASHES[key] for key in DEVELOPMENT_HASH_KEYS}
    return result


def _support_pristine() -> dict[str, Any]:
    return {
        "CERTIFICATION": {key: None for key in SUPPORT_FIELDS},
        "FINAL_LOCK": {key: None for key in SUPPORT_FIELDS},
        "artifact_hashes": {key: None for key in SUPPORT_HASH_KEYS},
    }


def _support_go() -> dict[str, Any]:
    result = _support_pristine()
    for partition, primary in (("CERTIFICATION", 810), ("FINAL_LOCK", 809)):
        result[partition] = {
            "primary_components": 21,
            "primary_episodes": primary,
            "activated_components": 15,
            "activated_primary_episodes": 500,
            "component_equal_activation_fraction": 0.62,
            "represented_groups": 10,
            "represented_batches": 2,
            "represented_cells": 6,
            "max_component_equal_action_weight_share": 0.30,
            "primary_action_registry_sha256": REGISTRY_LEAVES[
                f"{partition}/PRIMARY"
            ],
        }
    result["artifact_hashes"] = {
        **build_primary_registry_commitment_hashes(
            REGISTRY_LEAVES,
            calibration_rule_sha256=HASHES["rule_manifest_sha256"],
            model_pair_sha256=MODEL_PAIR_SHA256,
        ),
        "calibration_rule_sha256": HASHES["rule_manifest_sha256"],
        "model_pair_sha256": MODEL_PAIR_SHA256,
    }
    return result


def _outcome_pristine(partition: str) -> dict[str, Any]:
    return {
        "partition": partition,
        "frame_kind": "PRIMARY",
        "committed_primary_registry_sha256": None,
        "evaluation_artifact_sha256": None,
        "evaluated_components": None,
        "activated_components": None,
        "selected_primary_episodes": None,
        "selected_unevaluable_primary_episodes": None,
        "fdp_ucb": None,
        "value_lcb": None,
        "twelve_group_diagnostics": {key: None for key in DIAGNOSTIC_KEYS},
    }


def _outcome_pass(partition: str) -> dict[str, Any]:
    return {
        "partition": partition,
        "frame_kind": "PRIMARY",
        "committed_primary_registry_sha256": REGISTRY_LEAVES[
            f"{partition}/PRIMARY"
        ],
        "evaluation_artifact_sha256": EVALUATION_HASHES[
            f"{partition}/PRIMARY"
        ],
        "evaluated_components": 21,
        "activated_components": 15,
        "selected_primary_episodes": 500,
        "selected_unevaluable_primary_episodes": 2,
        "fdp_ucb": 0.30,
        "value_lcb": 0.10,
        "twelve_group_diagnostics": {
            "groups_evaluated": 12,
            "absolute_contribution_share_min": 0.01,
            "absolute_contribution_share_max": 0.30,
            "leave_one_group_out_value_min": 0.03,
            "leave_one_group_out_value_max": 0.15,
            "zero_absolute_contribution_denominator": False,
            "zero_remaining_episode_component": False,
        },
    }


def _registry_not_reached() -> dict[str, str]:
    return {key: "NOT_REACHED" for key in METHOD_KEYS}


def _registry_frozen() -> dict[str, str]:
    registry = {key: "FROZEN" for key in METHOD_KEYS}
    registry["ORACLE_NET_GAIN_MATCHED"] = "DESCRIPTIVE_NOT_IMPLEMENTED"
    for key in ("EDDI_FULL_AFA", "FULL_EVSI", "SPIBB", "CSPI_MT"):
        registry[key] = "NOT_APPLICABLE"
    return registry


def _base(stage: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "stage": stage,
        "structural": _structural_go(),
        "development": _development_pristine(),
        "support": _support_pristine(),
        "certification": _outcome_pristine("CERTIFICATION"),
        "final": _outcome_pristine("FINAL_LOCK"),
        "baseline_registry": _registry_not_reached(),
        "comparator_interpretation": "DESCRIPTIVE_ONLY_NO_ALGORITHMIC_SUPERIORITY_CERTIFIED",
    }


ROUTE_STAGE = {
    "HOLD_STRUCTURAL_PREFLIGHT": "STRUCTURAL",
    "STOP_STRUCTURAL_CONTRACT": "STRUCTURAL",
    "GO_STRUCTURAL_PREFLIGHT": "STRUCTURAL",
    "STOP_SPLIT_OR_CROSSFIT_LEAKAGE": "DEVELOPMENT_RULE_FROZEN_OR_STOP",
    "STOP_NUMERICAL_ENVIRONMENT": "DEVELOPMENT_RULE_FROZEN_OR_STOP",
    "STOP_NUMERICAL_CONTRACT": "DEVELOPMENT_RULE_FROZEN_OR_STOP",
    "STOP_DEVELOPMENT_M_FRAME_DRIFT": "DEVELOPMENT_RULE_FROZEN_OR_STOP",
    "STOP_CALIBRATION_NO_RULE": "DEVELOPMENT_RULE_FROZEN_OR_STOP",
    "GO_DEVELOPMENT_RULE_FROZEN": "DEVELOPMENT_RULE_FROZEN_OR_STOP",
    "STOP_PREOUTCOME_SUPPORT": "SUPPORT_STOP",
    "STOP_CERTIFICATION_FDP": "CERT_STOP",
    "STOP_CERTIFICATION_VALUE": "CERT_STOP",
    "HOLD_CERTIFICATION_TECHNICAL_INFLUENCE": "CERT_STOP",
    "FINAL_FAIL_PRIMARY_GATE": "FINAL_TERMINAL",
    "HOLD_FINAL_TECHNICAL_INFLUENCE": "FINAL_TERMINAL",
    "FINAL_PASS_COMPLETE_CASE_ONLY": "FINAL_TERMINAL",
}


def _hide_structural_counts(structural: dict[str, Any]) -> None:
    structural["mapping_check"] = None
    for key in structural["primary_totals"]:
        structural["primary_totals"][key] = None
    excluded = structural["excluded_xz_without_m"]
    for key in (
        "components",
        "direct_ids",
        "episodes",
        "overlap_with_primary_components",
        "overlap_with_primary_direct_ids",
        "cross_source_candidate_inventory_direct_ids",
        "signature_only_direct_ids",
    ):
        excluded[key] = None
    for row in structural["partitions"].values():
        for key in row:
            row[key] = None


def _aggregate_for_route(route: str) -> dict[str, Any]:
    stage = ROUTE_STAGE[route]
    result = _base(stage)
    if route == "HOLD_STRUCTURAL_PREFLIGHT":
        result["structural"]["source_checks"]["level5_matrix"] = None
        _hide_structural_counts(result["structural"])
        return result
    if route == "STOP_STRUCTURAL_CONTRACT":
        result["structural"]["source_checks"]["sig_info"] = "FAIL"
        _hide_structural_counts(result["structural"])
        return result
    if route == "GO_STRUCTURAL_PREFLIGHT":
        return result

    development = _development_pristine()
    if route == "STOP_SPLIT_OR_CROSSFIT_LEAKAGE":
        development["split_and_crossfit_check"] = "FAIL"
    elif route == "STOP_NUMERICAL_ENVIRONMENT":
        development["split_and_crossfit_check"] = "PASS"
        development["numerical_environment_check"] = "FAIL"
    elif route == "STOP_NUMERICAL_CONTRACT":
        development["split_and_crossfit_check"] = "PASS"
        development["numerical_environment_check"] = "PASS"
        development["numerical_contract_check"] = "FAIL"
    elif route == "STOP_DEVELOPMENT_M_FRAME_DRIFT":
        development["split_and_crossfit_check"] = "PASS"
        development["numerical_environment_check"] = "PASS"
        development["numerical_contract_check"] = "PASS"
        development["development_m_frame_check"] = "FAIL"
    elif route == "STOP_CALIBRATION_NO_RULE":
        development = _development_go()
        development["rule_freeze_status"] = "NO_ELIGIBLE_RULE"
        development["screen_summary"]["any_candidate_passed_all_screens"] = False
        development["artifact_hashes"]["rule_manifest_sha256"] = None
        development["artifact_hashes"]["baseline_registry_manifest_sha256"] = None
    else:
        development = _development_go()
    result["development"] = development
    if route.startswith("STOP_") and route != "STOP_PREOUTCOME_SUPPORT" and stage == "DEVELOPMENT_RULE_FROZEN_OR_STOP":
        return result
    if route == "GO_DEVELOPMENT_RULE_FROZEN":
        result["baseline_registry"] = _registry_frozen()
        return result

    result["baseline_registry"] = _registry_frozen()
    result["support"] = _support_go()
    if route == "STOP_PREOUTCOME_SUPPORT":
        result["support"]["CERTIFICATION"]["activated_components"] = 10
        result["support"]["CERTIFICATION"]["component_equal_activation_fraction"] = 0.40
        return result

    result["certification"] = _outcome_pass("CERTIFICATION")
    if route == "STOP_CERTIFICATION_FDP":
        result["certification"]["fdp_ucb"] = 0.40
        return result
    if route == "STOP_CERTIFICATION_VALUE":
        result["certification"]["value_lcb"] = 0.0
        return result
    if route == "HOLD_CERTIFICATION_TECHNICAL_INFLUENCE":
        result["certification"]["twelve_group_diagnostics"]["absolute_contribution_share_max"] = 0.60
        return result

    result["final"] = _outcome_pass("FINAL_LOCK")
    if route == "FINAL_FAIL_PRIMARY_GATE":
        result["final"]["fdp_ucb"] = 0.40
    elif route == "HOLD_FINAL_TECHNICAL_INFLUENCE":
        result["final"]["twelve_group_diagnostics"]["leave_one_group_out_value_min"] = 0.0
    return result


def _custody(stage: str, route: str) -> dict[str, Any]:
    source_complete = stage != "STRUCTURAL" or route == "GO_STRUCTURAL_PREFLIGHT"
    early = route in {
        "HOLD_STRUCTURAL_PREFLIGHT",
        "STOP_STRUCTURAL_CONTRACT",
        "GO_STRUCTURAL_PREFLIGHT",
        "STOP_SPLIT_OR_CROSSFIT_LEAKAGE",
        "STOP_NUMERICAL_ENVIRONMENT",
        "STOP_NUMERICAL_CONTRACT",
    }
    development = "UNOPENED" if early else "OPENED_ONCE"
    certification = "OPENED_ONCE" if stage in {"CERT_STOP", "FINAL_TERMINAL"} else "UNOPENED"
    final = "OPENED_ONCE" if stage == "FINAL_TERMINAL" else "UNOPENED"
    scope = "UNOPENED"
    if development == "OPENED_ONCE":
        scope = "LEARN_CALIBRATION_ONLY"
    if certification == "OPENED_ONCE":
        scope = "THROUGH_CERTIFICATION"
    if final == "OPENED_ONCE":
        scope = "THROUGH_FINAL"
    transition = "NOT_REACHED"
    if stage == "CERT_STOP":
        transition = "CERT_STOP_FINAL_UNOPENED"
    elif stage == "FINAL_TERMINAL":
        transition = "AUTO_CONTINUED_NO_HUMAN_PAUSE"
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "stage": stage,
        "matrix_structural_scan": "AUTOMATED_STRUCTURE_INDEX_AND_FINITE_STATUS_ONLY" if source_complete else "NOT_STARTED",
        "gr_whole_file_hash_access": "AUTOMATED_WHOLE_FILE_HASH_COMPLETED" if source_complete else "NOT_STARTED",
        "gr_identity_metadata_parse": "AUTOMATED_ALLOWLISTED_IDENTITY_FIELDS_ONLY" if source_complete else "NOT_STARTED",
        "gr_endpoint_access_scope": scope,
        "matrix_outcome_access_scope": scope,
        "development_outcomes_access": development,
        "certification_outcomes_access": certification,
        "final_outcomes_access": final,
        "final_atomic_claim": "CLAIMED_BEFORE_FIRST_FINAL_READ" if final == "OPENED_ONCE" else "NOT_CLAIMED",
        "certification_to_final_transition": transition,
        "human_decision_between_certification_and_final": False,
        "final_rerun_executed": False,
        "manual_value_preview": False,
        "scientific_episode_values_returned": False,
        "private_identifiers_or_rows_returned": False,
        "source_payload_modified": False,
        "outward_regular_file_count": 4,
    }


def make_documents(route: str = "FINAL_PASS_COMPLETE_CASE_ONLY") -> dict[str, bytes]:
    aggregate = _aggregate_for_route(route)
    derived_route, detail = _validate_aggregate_document(aggregate)
    if derived_route != route:
        raise AssertionError((route, derived_route))
    stage = aggregate["stage"]
    terminal, scientific_gate = _expected_status(stage, route)
    status = {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "stage": stage,
        "route": route,
        "route_detail": detail,
        "terminal": terminal,
        "scientific_gate": scientific_gate,
        "estimand_scope": ESTIMAND_SCOPE,
        "claim_ceiling": CLAIM_CEILING,
        "missing_only_generalization": MISSING_ONLY_GENERALIZATION,
        "comparator_interpretation": "DESCRIPTIVE_ONLY_NO_ALGORITHMIC_SUPERIORITY_CERTIFIED",
    }
    custody = _custody(stage, route)
    documents = {
        "RETURN_STATUS.json": canonical_json_bytes(status),
        "SAFE_AGGREGATES.json": canonical_json_bytes(aggregate),
        "CUSTODY_SUMMARY.json": canonical_json_bytes(custody),
    }
    manifest = build_manifest(documents, stage, route)
    documents["RETURN_MANIFEST.json"] = canonical_json_bytes(manifest)
    return documents


def clone_documents(documents: dict[str, bytes]) -> dict[str, bytes]:
    return copy.deepcopy(documents)
