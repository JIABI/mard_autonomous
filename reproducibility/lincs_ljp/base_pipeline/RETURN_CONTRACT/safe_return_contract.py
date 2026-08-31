"""Closed, value-safe LINCS-LJP Gate 1 return contract.

This module is deliberately standard-library-only.  It validates already-created
safe-return documents; it never opens an official scientific payload.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


PROTOCOL_ID = "LINCS_LJP_GATE1_SAFE_RETURN_V2_20260820"
SCHEMA_VERSION = "2.0"
PACKABLE_FILES = (
    "RETURN_STATUS.json",
    "SAFE_AGGREGATES.json",
    "CUSTODY_SUMMARY.json",
    "RETURN_MANIFEST.json",
)
MANIFESTED_FILES = PACKABLE_FILES[:3]
SOURCE_KEYS = (
    "level5_matrix",
    "gene_info",
    "sig_info",
    "pert_info",
    "cell_info",
    "gr_data2",
)
PARTITIONS = ("LEARN", "CALIBRATION", "CERTIFICATION", "FINAL_LOCK")
EXPECTED_COMPONENTS = {
    "LEARN": 42,
    "CALIBRATION": 21,
    "CERTIFICATION": 21,
    "FINAL_LOCK": 21,
}
STAGES = (
    "STRUCTURAL",
    "DEVELOPMENT_RULE_FROZEN_OR_STOP",
    "SUPPORT_STOP",
    "CERT_STOP",
    "FINAL_TERMINAL",
)
HASH_RE = frozenset("0123456789abcdef")
MAX_MEMBER_BYTES = 1_000_000

METHOD_KEYS = (
    "PRIMARY",
    "UNGATED_ENB",
    "RISK_ONLY_LTT",
    "VALUE_ONLY_SIMULTANEOUS_SAFE_IMPROVEMENT",
    "SHARED_SCORE_NO_JOINT_AUTHORIZATION",
    "HASH_RANDOM_MATCHED_100",
    "X_ERROR_RISK_MATCHED",
    "METADATA_GAIN_MATCHED",
    "X_NORM_NOVELTY_MATCHED",
    "NEVER_Z",
    "ALWAYS_Z",
    "ORACLE_NET_GAIN_MATCHED",
    "EDDI_FULL_AFA",
    "FULL_EVSI",
    "SPIBB",
    "CSPI_MT",
)

ROUTES_BY_STAGE = {
    "STRUCTURAL": frozenset(
        {
            "HOLD_STRUCTURAL_PREFLIGHT",
            "STOP_STRUCTURAL_CONTRACT",
            "GO_STRUCTURAL_PREFLIGHT",
        }
    ),
    "DEVELOPMENT_RULE_FROZEN_OR_STOP": frozenset(
        {
            "STOP_SPLIT_OR_CROSSFIT_LEAKAGE",
            "STOP_NUMERICAL_ENVIRONMENT",
            "STOP_NUMERICAL_CONTRACT",
            "STOP_DEVELOPMENT_M_FRAME_DRIFT",
            "STOP_CALIBRATION_NO_RULE",
            "GO_DEVELOPMENT_RULE_FROZEN",
        }
    ),
    "SUPPORT_STOP": frozenset({"STOP_PREOUTCOME_SUPPORT"}),
    "CERT_STOP": frozenset(
        {
            "STOP_CERTIFICATION_FDP",
            "STOP_CERTIFICATION_VALUE",
            "HOLD_CERTIFICATION_TECHNICAL_INFLUENCE",
        }
    ),
    "FINAL_TERMINAL": frozenset(
        {
            "FINAL_FAIL_PRIMARY_GATE",
            "HOLD_FINAL_TECHNICAL_INFLUENCE",
            "FINAL_PASS_COMPLETE_CASE_ONLY",
        }
    ),
}

ESTIMAND_SCOPE = "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY"
CLAIM_CEILING = "COMPLETE_CASE_ONLY"
MISSING_ONLY_GENERALIZATION = "NOT_CLAIMED"


class ContractError(Exception):
    """An allowlisted, non-value-bearing validation failure."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class ValidatedReturn:
    stage: str
    route: str
    route_detail: str


def _fail(code: str) -> None:
    raise ContractError(code)


def canonical_json_bytes(value: Any) -> bytes:
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        _fail("JSON_VALUE_INVALID")
    return (text + "\n").encode("ascii")


def _no_duplicate_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("JSON_DUPLICATE_KEY")
        result[key] = value
    return result


def parse_json_bytes(data: bytes) -> dict[str, Any]:
    if len(data) > MAX_MEMBER_BYTES:
        _fail("MEMBER_TOO_LARGE")
    if data.startswith(b"\xef\xbb\xbf"):
        _fail("JSON_UTF8_INVALID")
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        _fail("JSON_UTF8_INVALID")
    try:
        value = json.loads(
            text,
            object_pairs_hook=_no_duplicate_object,
            parse_constant=lambda _token: _fail("JSON_NONFINITE_CONSTANT"),
        )
    except ContractError:
        raise
    except (json.JSONDecodeError, RecursionError):
        _fail("JSON_SYNTAX_INVALID")
    if type(value) is not dict:
        _fail("JSON_ROOT_NOT_OBJECT")
    if canonical_json_bytes(value) != data:
        _fail("JSON_NOT_CANONICAL")
    return value


def _keys(value: Any, expected: tuple[str, ...] | set[str] | frozenset[str]) -> dict[str, Any]:
    if type(value) is not dict:
        _fail("SCHEMA_TYPE_INVALID")
    if set(value) != set(expected):
        _fail("SCHEMA_FIELD_SET_INVALID")
    return value


def _enum(value: Any, allowed: set[str] | frozenset[str] | tuple[str, ...]) -> str:
    if type(value) is not str or value not in allowed:
        _fail("SCHEMA_ENUM_INVALID")
    return value


def _bool(value: Any) -> bool:
    if type(value) is not bool:
        _fail("SCHEMA_TYPE_INVALID")
    return value


def _nullable_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return _bool(value)


def _integer(value: Any, low: int = 0, high: int = 10_000_000) -> int:
    if type(value) is not int or not low <= value <= high:
        _fail("SCHEMA_RANGE_INVALID")
    return value


def _nullable_integer(value: Any, low: int = 0, high: int = 10_000_000) -> int | None:
    if value is None:
        return None
    return _integer(value, low, high)


def _number(value: Any, low: float, high: float) -> float:
    if type(value) not in (int, float):
        _fail("SCHEMA_TYPE_INVALID")
    numeric = float(value)
    if not math.isfinite(numeric) or not low <= numeric <= high:
        _fail("SCHEMA_RANGE_INVALID")
    return numeric


def _nullable_number(value: Any, low: float, high: float) -> float | None:
    if value is None:
        return None
    return _number(value, low, high)


def _hash(value: Any, nullable: bool = False) -> str | None:
    if nullable and value is None:
        return None
    if type(value) is not str or len(value) != 64 or any(ch not in HASH_RE for ch in value):
        _fail("SCHEMA_HASH_INVALID")
    return value


def _common_header(value: Mapping[str, Any], include_stage: bool = True) -> None:
    if value["schema_version"] != SCHEMA_VERSION or value["protocol_id"] != PROTOCOL_ID:
        _fail("SCHEMA_PROTOCOL_INVALID")
    if include_stage:
        _enum(value["stage"], STAGES)


def _status(value: Any) -> str | None:
    if value is None:
        return None
    return _enum(value, ("PASS", "FAIL"))


def _validate_structural(value: Any) -> tuple[str, str]:
    obj = _keys(
        value,
        {
            "source_checks",
            "representation_check",
            "mapping_check",
            "custody_check",
            "estimand_scope",
            "primary_totals",
            "excluded_xz_without_m",
            "missing_only_generalization",
            "partitions",
        },
    )
    sources = _keys(obj["source_checks"], set(SOURCE_KEYS))
    source_states = {key: _status(sources[key]) for key in SOURCE_KEYS}
    representation = _status(obj["representation_check"])
    mapping = _status(obj["mapping_check"])
    custody = _status(obj["custody_check"])
    if obj["estimand_scope"] != ESTIMAND_SCOPE:
        _fail("SCHEMA_ENUM_INVALID")
    if obj["missing_only_generalization"] != MISSING_ONLY_GENERALIZATION:
        _fail("SCHEMA_ENUM_INVALID")
    primary_totals = _keys(
        obj["primary_totals"], {"components", "direct_ids", "episodes"}
    )
    primary_expected = {
        "components": 105,
        "direct_ids": 105,
        "episodes": 4049,
    }
    primary_numeric = {
        key: _nullable_integer(primary_totals[key], 0, expected)
        for key, expected in primary_expected.items()
    }
    excluded = _keys(
        obj["excluded_xz_without_m"],
        {
            "direct_ids",
            "components",
            "episodes",
            "overlap_with_primary_direct_ids",
            "overlap_with_primary_components",
            "cross_source_candidate_inventory_direct_ids",
            "signature_only_direct_ids",
            "role",
            "identifiers_returned",
            "partitioned",
            "action_authorized",
            "registry_authorized",
            "sensitivity_authorized",
        },
    )
    excluded_expected = {
        "direct_ids": 2,
        "components": 2,
        "episodes": 70,
        "overlap_with_primary_direct_ids": 0,
        "overlap_with_primary_components": 0,
        "cross_source_candidate_inventory_direct_ids": 1,
        "signature_only_direct_ids": 1,
    }
    excluded_numeric = {
        key: _nullable_integer(excluded[key], 0, max(1, expected))
        for key, expected in excluded_expected.items()
    }
    if {
        "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
        "identifiers_returned": False,
        "partitioned": False,
        "action_authorized": False,
        "registry_authorized": False,
        "sensitivity_authorized": False,
    } != {
        key: excluded[key]
        for key in (
            "role",
            "identifiers_returned",
            "partitioned",
            "action_authorized",
            "registry_authorized",
            "sensitivity_authorized",
        )
    }:
        _fail("STRUCTURAL_EXCLUSION_INVALID")
    observed_frame_failure = False
    numeric_is_exact = (
        primary_numeric == primary_expected
        and excluded_numeric == excluded_expected
    )
    numeric_is_hidden = all(value is None for value in primary_numeric.values()) and all(
        value is None for value in excluded_numeric.values()
    )
    if mapping == "PASS":
        if not numeric_is_exact:
            observed_frame_failure = True
    elif not numeric_is_hidden:
        _fail("STRUCTURAL_EXCLUSION_INVALID")
    partitions = _keys(obj["partitions"], set(PARTITIONS))

    any_null = any(state is None for state in source_states.values())
    any_null = any_null or representation is None or mapping is None or custody is None
    any_null = any_null or not numeric_is_exact
    primary_counts: list[int] = []
    partition_numeric: list[int | None] = []
    for partition in PARTITIONS:
        row = _keys(
            partitions[partition],
            {"components", "primary_episodes", "nonpositive_dose_count"},
        )
        components = _nullable_integer(row["components"], 0, 105)
        primary = _nullable_integer(row["primary_episodes"], 0, 4049)
        nonpositive = _nullable_integer(row["nonpositive_dose_count"], 0, 4049)
        any_null = any_null or any(
            v is None for v in (components, primary, nonpositive)
        )
        partition_numeric.extend((components, primary, nonpositive))
        if components is not None and components != EXPECTED_COMPONENTS[partition]:
            observed_frame_failure = True
        if nonpositive is not None and nonpositive != 0:
            observed_frame_failure = True
        if primary is not None:
            primary_counts.append(primary)
    if len(primary_counts) == 4 and sum(primary_counts) != 4049:
        observed_frame_failure = True
    if mapping != "PASS" and any(
        value is not None for value in partition_numeric
    ):
        _fail("STRUCTURAL_EXCLUSION_INVALID")

    if any(state == "FAIL" for state in source_states.values()):
        return "STOP_STRUCTURAL_CONTRACT", "SOURCE_CONTRACT_FAIL"
    if representation == "FAIL":
        return "STOP_STRUCTURAL_CONTRACT", "REPRESENTATION_CONTRACT_FAIL"
    if mapping == "FAIL":
        return "STOP_STRUCTURAL_CONTRACT", "MAPPING_CONTRACT_FAIL"
    if custody == "FAIL":
        return "STOP_STRUCTURAL_CONTRACT", "STRUCTURAL_CUSTODY_CONTRACT_FAIL"
    if observed_frame_failure:
        return "STOP_STRUCTURAL_CONTRACT", "PARTITION_FRAME_CONTRACT_FAIL"
    if any_null:
        return "HOLD_STRUCTURAL_PREFLIGHT", "PREFLIGHT_INCOMPLETE_NO_OBSERVED_CONTRADICTION"
    return "GO_STRUCTURAL_PREFLIGHT", "STRUCTURAL_PREFLIGHT_PASS"


CHECK_KEYS = (
    "split_and_crossfit_check",
    "numerical_environment_check",
    "numerical_contract_check",
    "development_m_frame_check",
)
SCREEN_KEYS = (
    "candidate_set_evaluated",
    "any_candidate_passed_activated_component_screen",
    "any_candidate_passed_activation_fraction_screen",
    "any_candidate_passed_fdp_screen",
    "any_candidate_passed_value_screen",
    "any_candidate_passed_action_distribution_screen",
    "any_candidate_passed_all_screens",
)
DEVELOPMENT_HASH_KEYS = (
    "numerical_profile_sha256",
    "development_artifact_manifest_sha256",
    "rule_manifest_sha256",
    "baseline_registry_manifest_sha256",
)


def _development_pristine(obj: Mapping[str, Any]) -> bool:
    return (
        all(obj[key] is None for key in CHECK_KEYS)
        and obj["rule_freeze_status"] == "NOT_REACHED"
        and all(obj["screen_summary"][key] is None for key in SCREEN_KEYS)
        and all(obj["artifact_hashes"][key] is None for key in DEVELOPMENT_HASH_KEYS)
    )


def _validate_development(value: Any) -> tuple[str, str] | None:
    obj = _keys(
        value,
        set(CHECK_KEYS) | {"rule_freeze_status", "screen_summary", "artifact_hashes"},
    )
    checks = {key: _status(obj[key]) for key in CHECK_KEYS}
    rule_status = _enum(obj["rule_freeze_status"], ("NOT_REACHED", "NO_ELIGIBLE_RULE", "FROZEN"))
    screens = _keys(obj["screen_summary"], set(SCREEN_KEYS))
    for key in SCREEN_KEYS:
        _nullable_bool(screens[key])
    artifacts = _keys(obj["artifact_hashes"], set(DEVELOPMENT_HASH_KEYS))
    for key in DEVELOPMENT_HASH_KEYS:
        _hash(artifacts[key], nullable=True)

    ordered = (
        ("split_and_crossfit_check", "STOP_SPLIT_OR_CROSSFIT_LEAKAGE", "SPLIT_OR_CROSSFIT_LEAKAGE"),
        ("numerical_environment_check", "STOP_NUMERICAL_ENVIRONMENT", "NUMERICAL_ENVIRONMENT_MISMATCH"),
        ("numerical_contract_check", "STOP_NUMERICAL_CONTRACT", "NUMERICAL_CONTRACT_MISMATCH"),
        ("development_m_frame_check", "STOP_DEVELOPMENT_M_FRAME_DRIFT", "DEVELOPMENT_M_FRAME_DRIFT"),
    )
    for index, (key, route, detail) in enumerate(ordered):
        if checks[key] == "FAIL":
            if any(checks[later[0]] is not None for later in ordered[index + 1 :]):
                _fail("DEVELOPMENT_STATE_INVALID")
            if rule_status != "NOT_REACHED" or any(screens[k] is not None for k in SCREEN_KEYS):
                _fail("DEVELOPMENT_STATE_INVALID")
            if any(artifacts[k] is not None for k in DEVELOPMENT_HASH_KEYS):
                _fail("DEVELOPMENT_STATE_INVALID")
            return route, detail
        if checks[key] != "PASS":
            return None

    if screens["candidate_set_evaluated"] is not True:
        _fail("DEVELOPMENT_STATE_INVALID")
    if any(screens[k] is None for k in SCREEN_KEYS[1:]):
        _fail("DEVELOPMENT_STATE_INVALID")
    all_pass = screens["any_candidate_passed_all_screens"]
    if all_pass is True:
        if rule_status != "FROZEN" or any(screens[k] is not True for k in SCREEN_KEYS[1:-1]):
            _fail("DEVELOPMENT_STATE_INVALID")
        if any(artifacts[k] is None for k in DEVELOPMENT_HASH_KEYS):
            _fail("DEVELOPMENT_STATE_INVALID")
        return "GO_DEVELOPMENT_RULE_FROZEN", "DEVELOPMENT_RULE_FROZEN"
    if all_pass is False:
        if rule_status != "NO_ELIGIBLE_RULE":
            _fail("DEVELOPMENT_STATE_INVALID")
        if artifacts["numerical_profile_sha256"] is None or artifacts["development_artifact_manifest_sha256"] is None:
            _fail("DEVELOPMENT_STATE_INVALID")
        if artifacts["rule_manifest_sha256"] is not None or artifacts["baseline_registry_manifest_sha256"] is not None:
            _fail("DEVELOPMENT_STATE_INVALID")
        return "STOP_CALIBRATION_NO_RULE", "NO_CALIBRATION_RULE"
    _fail("DEVELOPMENT_STATE_INVALID")


SUPPORT_FIELDS = (
    "primary_components",
    "primary_episodes",
    "activated_components",
    "activated_primary_episodes",
    "component_equal_activation_fraction",
    "represented_groups",
    "represented_batches",
    "represented_cells",
    "max_component_equal_action_weight_share",
    "primary_action_registry_sha256",
)
SUPPORT_HASH_KEYS = (
    "primary_action_registry_manifest_sha256",
    "all_methods_action_registry_manifest_sha256",
    "calibration_rule_sha256",
    "model_pair_sha256",
)
PRIMARY_REGISTRY_KEYS = (
    "CERTIFICATION/PRIMARY",
    "FINAL_LOCK/PRIMARY",
)
PRIMARY_REGISTRY_PAIR_PROTOCOL = (
    "LINCS_LJP_GATE1_RETURN_PRIMARY_REGISTRY_PAIR_V2_20260820"
)
PRIMARY_REGISTRY_AGGREGATE_PROTOCOL = (
    "LINCS_LJP_GATE1_PRIMARY_REGISTRY_AGGREGATE_V1_20260820"
)


def _commitment_sha256(value: Mapping[str, Any]) -> str:
    """Match the frozen model registry-commitment JSON algorithm exactly."""
    try:
        payload = json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError):
        _fail("REGISTRY_COMMITMENT_INVALID")
    return hashlib.sha256(payload).hexdigest()


def build_primary_registry_commitment_hashes(
    registries: Mapping[str, str],
    *,
    calibration_rule_sha256: str,
    model_pair_sha256: str,
) -> dict[str, str]:
    """Recompute the two frozen primary-only registry roots."""
    if type(registries) is not dict or set(registries) != set(
        PRIMARY_REGISTRY_KEYS
    ):
        _fail("REGISTRY_COMMITMENT_INVALID")
    for key in PRIMARY_REGISTRY_KEYS:
        _hash(registries[key])
    _hash(calibration_rule_sha256)
    _hash(model_pair_sha256)
    leaves = {key: registries[key] for key in PRIMARY_REGISTRY_KEYS}
    return {
        "primary_action_registry_manifest_sha256": _commitment_sha256(
            {
                "frame_kind": "PRIMARY",
                "protocol": PRIMARY_REGISTRY_PAIR_PROTOCOL,
                "registries": leaves,
            }
        ),
        "all_methods_action_registry_manifest_sha256": _commitment_sha256(
            {
                "calibration_rule_sha256": calibration_rule_sha256,
                "model_pair_sha256": model_pair_sha256,
                "protocol": PRIMARY_REGISTRY_AGGREGATE_PROTOCOL,
                "registries": leaves,
            }
        ),
    }


def _support_row(value: Any) -> dict[str, Any]:
    row = _keys(value, set(SUPPORT_FIELDS))
    _nullable_integer(row["primary_components"], 0, 21)
    _nullable_integer(row["primary_episodes"], 0, 4049)
    _nullable_integer(row["activated_components"], 0, 21)
    _nullable_integer(row["activated_primary_episodes"], 0, 4049)
    _nullable_integer(row["represented_groups"], 0, 12)
    _nullable_integer(row["represented_batches"], 0, 2)
    _nullable_integer(row["represented_cells"], 0, 6)
    _nullable_number(row["component_equal_activation_fraction"], 0.0, 1.0)
    _nullable_number(row["max_component_equal_action_weight_share"], 0.0, 1.0)
    _hash(row["primary_action_registry_sha256"], nullable=True)
    return row


def _support_pristine(obj: Mapping[str, Any]) -> bool:
    return all(obj[p][k] is None for p in ("CERTIFICATION", "FINAL_LOCK") for k in SUPPORT_FIELDS) and all(
        obj["artifact_hashes"][k] is None for k in SUPPORT_HASH_KEYS
    )


def _support_pass(row: Mapping[str, Any]) -> bool:
    max_share_key = "max_component_equal_action_weight_share"
    required = tuple(key for key in SUPPORT_FIELDS if key != max_share_key)
    if any(row[key] is None for key in required):
        _fail("SUPPORT_STATE_INVALID")
    if row["primary_components"] != 21:
        _fail("SUPPORT_STATE_INVALID")
    if row["activated_components"] > row["primary_components"]:
        _fail("SUPPORT_STATE_INVALID")
    if row["activated_primary_episodes"] > row["primary_episodes"]:
        _fail("SUPPORT_STATE_INVALID")
    primary_is_inactive = row["activated_primary_episodes"] == 0
    if primary_is_inactive:
        if (
            row["activated_components"] != 0
            or row["component_equal_activation_fraction"] != 0.0
            or row["represented_groups"] != 0
            or row["represented_batches"] != 0
            or row["represented_cells"] != 0
            or row[max_share_key] is not None
        ):
            _fail("SUPPORT_STATE_INVALID")
        return False
    if (
        row["activated_components"] == 0
        or row["activated_components"] > row["activated_primary_episodes"]
        or row["component_equal_activation_fraction"] <= 0.0
        or row["component_equal_activation_fraction"]
        > row["activated_components"] / row["primary_components"]
        or row["represented_groups"] == 0
        or row["represented_groups"] > row["activated_primary_episodes"]
        or row["represented_batches"] == 0
        or row["represented_cells"] == 0
        or row["represented_groups"] < row["represented_batches"]
        or row["represented_groups"] < row["represented_cells"]
        or row["represented_groups"]
        > row["represented_batches"] * row["represented_cells"]
        or row[max_share_key] is None
        or row[max_share_key] <= 0.0
        or row[max_share_key] * row["represented_groups"] < 1.0 - 1e-12
    ):
        _fail("SUPPORT_STATE_INVALID")
    return bool(
        row["activated_components"] >= 14
        and row["component_equal_activation_fraction"] > 0.5395375244676814
        and row["represented_groups"] >= 8
        and row["represented_batches"] == 2
        and row["represented_cells"] == 6
        and row[max_share_key] <= 0.50
    )


def _validate_support(value: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    obj = _keys(value, {"CERTIFICATION", "FINAL_LOCK", "artifact_hashes"})
    cert = _support_row(obj["CERTIFICATION"])
    final = _support_row(obj["FINAL_LOCK"])
    hashes = _keys(obj["artifact_hashes"], set(SUPPORT_HASH_KEYS))
    for key in SUPPORT_HASH_KEYS:
        _hash(hashes[key], nullable=True)
    return cert, final, hashes


def _validate_support_commitments(
    cert: Mapping[str, Any],
    final: Mapping[str, Any],
    hashes: Mapping[str, Any],
    *,
    development_rule_sha256: str,
) -> None:
    leaves = {
        "CERTIFICATION/PRIMARY": cert["primary_action_registry_sha256"],
        "FINAL_LOCK/PRIMARY": final["primary_action_registry_sha256"],
    }
    if any(value is None for value in leaves.values()):
        _fail("REGISTRY_COMMITMENT_INVALID")
    if len(set(leaves.values())) != 2:
        _fail("REGISTRY_COMMITMENT_INVALID")
    calibration_rule = hashes["calibration_rule_sha256"]
    model_pair = hashes["model_pair_sha256"]
    if calibration_rule is None or model_pair is None:
        _fail("REGISTRY_COMMITMENT_INVALID")
    if calibration_rule != development_rule_sha256:
        _fail("REGISTRY_COMMITMENT_INVALID")
    expected = build_primary_registry_commitment_hashes(
        leaves,
        calibration_rule_sha256=calibration_rule,
        model_pair_sha256=model_pair,
    )
    if any(hashes[key] != expected[key] for key in expected):
        _fail("REGISTRY_COMMITMENT_INVALID")


DIAGNOSTIC_KEYS = (
    "groups_evaluated",
    "absolute_contribution_share_min",
    "absolute_contribution_share_max",
    "leave_one_group_out_value_min",
    "leave_one_group_out_value_max",
    "zero_absolute_contribution_denominator",
    "zero_remaining_episode_component",
)
OUTCOME_KEYS = (
    "partition",
    "frame_kind",
    "committed_primary_registry_sha256",
    "evaluation_artifact_sha256",
    "evaluated_components",
    "activated_components",
    "selected_primary_episodes",
    "selected_unevaluable_primary_episodes",
    "fdp_ucb",
    "value_lcb",
    "twelve_group_diagnostics",
)


def _outcome_row(value: Any) -> dict[str, Any]:
    row = _keys(value, set(OUTCOME_KEYS))
    _enum(row["partition"], ("CERTIFICATION", "FINAL_LOCK"))
    _enum(row["frame_kind"], ("PRIMARY",))
    _hash(row["committed_primary_registry_sha256"], nullable=True)
    _hash(row["evaluation_artifact_sha256"], nullable=True)
    for key in (
        "evaluated_components",
        "activated_components",
        "selected_primary_episodes",
        "selected_unevaluable_primary_episodes",
    ):
        _nullable_integer(row[key], 0, 4049)
    _nullable_number(row["fdp_ucb"], 0.0, 1.0)
    _nullable_number(row["value_lcb"], -3.2, 1.98)
    diag = _keys(row["twelve_group_diagnostics"], set(DIAGNOSTIC_KEYS))
    _nullable_integer(diag["groups_evaluated"], 0, 12)
    _nullable_number(diag["absolute_contribution_share_min"], 0.0, 1.0)
    _nullable_number(diag["absolute_contribution_share_max"], 0.0, 1.0)
    _nullable_number(diag["leave_one_group_out_value_min"], -2.02, 1.98)
    _nullable_number(diag["leave_one_group_out_value_max"], -2.02, 1.98)
    _nullable_bool(diag["zero_absolute_contribution_denominator"])
    _nullable_bool(diag["zero_remaining_episode_component"])
    return row


def _outcome_pristine(row: Mapping[str, Any], expected_partition: str) -> bool:
    return (
        row["partition"] == expected_partition
        and row["frame_kind"] == "PRIMARY"
        and row["committed_primary_registry_sha256"] is None
        and row["evaluation_artifact_sha256"] is None
        and all(
            row[k] is None
            for k in (
                "evaluated_components",
                "activated_components",
                "selected_primary_episodes",
                "selected_unevaluable_primary_episodes",
                "fdp_ucb",
                "value_lcb",
            )
        )
        and all(row["twelve_group_diagnostics"][k] is None for k in DIAGNOSTIC_KEYS)
    )


def _outcome_complete(
    row: Mapping[str, Any],
    support: Mapping[str, Any],
    expected_partition: str,
) -> None:
    if row["partition"] != expected_partition or row["frame_kind"] != "PRIMARY":
        _fail("OUTCOME_PROVENANCE_INVALID")
    if any(
        row[k] is None
        for k in (
            "committed_primary_registry_sha256",
            "evaluation_artifact_sha256",
            "evaluated_components",
            "activated_components",
            "selected_primary_episodes",
            "selected_unevaluable_primary_episodes",
            "fdp_ucb",
            "value_lcb",
        )
    ):
        _fail("OUTCOME_STATE_INVALID")
    diag = row["twelve_group_diagnostics"]
    if (
        diag["groups_evaluated"] is None
        or diag["zero_absolute_contribution_denominator"] is None
        or diag["zero_remaining_episode_component"] is None
    ):
        _fail("OUTCOME_STATE_INVALID")
    if (
        row["committed_primary_registry_sha256"]
        != support["primary_action_registry_sha256"]
    ):
        _fail("OUTCOME_PROVENANCE_INVALID")
    if (
        row["evaluated_components"] != support["primary_components"]
        or row["activated_components"] != support["activated_components"]
        or row["selected_primary_episodes"]
        != support["activated_primary_episodes"]
    ):
        _fail("OUTCOME_STATE_INVALID")
    if (
        row["evaluated_components"] != 21
        or row["activated_components"] > 21
        or row["selected_primary_episodes"] == 0
        or row["selected_primary_episodes"] < row["activated_components"]
    ):
        _fail("OUTCOME_STATE_INVALID")
    if row["selected_unevaluable_primary_episodes"] > row["selected_primary_episodes"]:
        _fail("OUTCOME_STATE_INVALID")
    if row["selected_unevaluable_primary_episodes"] > 0 and row["fdp_ucb"] <= 0:
        _fail("OUTCOME_STATE_INVALID")
    if (
        row["selected_unevaluable_primary_episodes"]
        == row["selected_primary_episodes"]
        and (row["fdp_ucb"] != 1.0 or row["value_lcb"] > 0)
    ):
        _fail("OUTCOME_STATE_INVALID")
    if diag["groups_evaluated"] != 12:
        _fail("OUTCOME_STATE_INVALID")
    absolute_min = diag["absolute_contribution_share_min"]
    absolute_max = diag["absolute_contribution_share_max"]
    zero_denominator = diag["zero_absolute_contribution_denominator"]
    if zero_denominator:
        if absolute_min is not None or absolute_max is not None:
            _fail("OUTCOME_STATE_INVALID")
    elif absolute_min is None or absolute_max is None or absolute_min > absolute_max:
        _fail("OUTCOME_STATE_INVALID")
    leave_one_min = diag["leave_one_group_out_value_min"]
    leave_one_max = diag["leave_one_group_out_value_max"]
    zero_remaining = diag["zero_remaining_episode_component"]
    if zero_remaining:
        if leave_one_min is not None or leave_one_max is not None:
            _fail("OUTCOME_STATE_INVALID")
    elif leave_one_min is None or leave_one_max is None or leave_one_min > leave_one_max:
        _fail("OUTCOME_STATE_INVALID")


def _technical_pass(row: Mapping[str, Any]) -> bool:
    diag = row["twelve_group_diagnostics"]
    if (
        diag["zero_absolute_contribution_denominator"] is True
        or diag["zero_remaining_episode_component"] is True
    ):
        return False
    if (
        diag["absolute_contribution_share_max"] is None
        or diag["leave_one_group_out_value_min"] is None
    ):
        _fail("OUTCOME_STATE_INVALID")
    return bool(
        diag["absolute_contribution_share_max"] <= 0.50
        and diag["leave_one_group_out_value_min"] > 0
    )


def _validate_registry(value: Any) -> dict[str, str]:
    registry = _keys(value, set(METHOD_KEYS))
    ordinary = {
        "PRIMARY",
        "UNGATED_ENB",
        "SHARED_SCORE_NO_JOINT_AUTHORIZATION",
        "HASH_RANDOM_MATCHED_100",
        "X_ERROR_RISK_MATCHED",
        "METADATA_GAIN_MATCHED",
        "X_NORM_NOVELTY_MATCHED",
        "NEVER_Z",
        "ALWAYS_Z",
    }
    for method in ordinary:
        _enum(registry[method], ("NOT_REACHED", "FROZEN"))
    _enum(registry["RISK_ONLY_LTT"], ("NOT_REACHED", "FROZEN", "FALLBACK_NEVER_Z"))
    _enum(
        registry["VALUE_ONLY_SIMULTANEOUS_SAFE_IMPROVEMENT"],
        ("NOT_REACHED", "FROZEN", "FALLBACK_NEVER_Z", "NOT_APPLICABLE"),
    )
    _enum(registry["ORACLE_NET_GAIN_MATCHED"], ("NOT_REACHED", "DESCRIPTIVE_NOT_IMPLEMENTED"))
    for method in ("EDDI_FULL_AFA", "FULL_EVSI", "SPIBB", "CSPI_MT"):
        _enum(registry[method], ("NOT_REACHED", "NOT_APPLICABLE"))
    return registry


def _registry_not_reached(registry: Mapping[str, str]) -> bool:
    return all(value == "NOT_REACHED" for value in registry.values())


def _registry_frozen(registry: Mapping[str, str]) -> bool:
    ordinary = {
        "PRIMARY",
        "UNGATED_ENB",
        "SHARED_SCORE_NO_JOINT_AUTHORIZATION",
        "HASH_RANDOM_MATCHED_100",
        "X_ERROR_RISK_MATCHED",
        "METADATA_GAIN_MATCHED",
        "X_NORM_NOVELTY_MATCHED",
        "NEVER_Z",
        "ALWAYS_Z",
    }
    return bool(
        all(registry[m] == "FROZEN" for m in ordinary)
        and registry["RISK_ONLY_LTT"] in {"FROZEN", "FALLBACK_NEVER_Z"}
        and registry["VALUE_ONLY_SIMULTANEOUS_SAFE_IMPROVEMENT"]
        in {"FROZEN", "FALLBACK_NEVER_Z", "NOT_APPLICABLE"}
        and registry["ORACLE_NET_GAIN_MATCHED"] == "DESCRIPTIVE_NOT_IMPLEMENTED"
        and all(registry[m] == "NOT_APPLICABLE" for m in ("EDDI_FULL_AFA", "FULL_EVSI", "SPIBB", "CSPI_MT"))
    )


def _validate_aggregate_document(value: dict[str, Any]) -> tuple[str, str]:
    obj = _keys(
        value,
        {
            "schema_version",
            "protocol_id",
            "stage",
            "structural",
            "development",
            "support",
            "certification",
            "final",
            "baseline_registry",
            "comparator_interpretation",
        },
    )
    _common_header(obj)
    stage = _enum(obj["stage"], STAGES)
    if obj["comparator_interpretation"] != "DESCRIPTIVE_ONLY_NO_ALGORITHMIC_SUPERIORITY_CERTIFIED":
        _fail("SCHEMA_ENUM_INVALID")
    structural_route = _validate_structural(obj["structural"])
    development_route = _validate_development(obj["development"])
    cert_support, final_support, support_hashes = _validate_support(obj["support"])
    cert_outcome = _outcome_row(obj["certification"])
    final_outcome = _outcome_row(obj["final"])
    registry = _validate_registry(obj["baseline_registry"])

    if stage == "STRUCTURAL":
        if not _development_pristine(obj["development"]) or not _support_pristine(obj["support"]):
            _fail("STAGE_STATE_INVALID")
        if (
            not _outcome_pristine(cert_outcome, "CERTIFICATION")
            or not _outcome_pristine(final_outcome, "FINAL_LOCK")
            or not _registry_not_reached(registry)
        ):
            _fail("STAGE_STATE_INVALID")
        return structural_route

    if structural_route != ("GO_STRUCTURAL_PREFLIGHT", "STRUCTURAL_PREFLIGHT_PASS"):
        _fail("STAGE_STATE_INVALID")
    if development_route is None:
        _fail("DEVELOPMENT_STATE_INVALID")
    if stage == "DEVELOPMENT_RULE_FROZEN_OR_STOP":
        if (
            not _support_pristine(obj["support"])
            or not _outcome_pristine(cert_outcome, "CERTIFICATION")
            or not _outcome_pristine(final_outcome, "FINAL_LOCK")
        ):
            _fail("STAGE_STATE_INVALID")
        if development_route[0] == "GO_DEVELOPMENT_RULE_FROZEN":
            if not _registry_frozen(registry):
                _fail("BASELINE_REGISTRY_INVALID")
        elif not _registry_not_reached(registry):
            _fail("BASELINE_REGISTRY_INVALID")
        return development_route

    if development_route != ("GO_DEVELOPMENT_RULE_FROZEN", "DEVELOPMENT_RULE_FROZEN") or not _registry_frozen(registry):
        _fail("STAGE_STATE_INVALID")
    if any(support_hashes[k] is None for k in SUPPORT_HASH_KEYS):
        _fail("SUPPORT_STATE_INVALID")
    _validate_support_commitments(
        cert_support,
        final_support,
        support_hashes,
        development_rule_sha256=obj["development"]["artifact_hashes"][
            "rule_manifest_sha256"
        ],
    )
    cert_ok = _support_pass(cert_support)
    final_ok = _support_pass(final_support)
    structural_partitions = obj["structural"]["partitions"]
    for name, row in (("CERTIFICATION", cert_support), ("FINAL_LOCK", final_support)):
        if row["primary_episodes"] != structural_partitions[name]["primary_episodes"]:
            _fail("SUPPORT_STATE_INVALID")

    if stage == "SUPPORT_STOP":
        if cert_ok and final_ok:
            _fail("SUPPORT_STATE_INVALID")
        if not _outcome_pristine(
            cert_outcome, "CERTIFICATION"
        ) or not _outcome_pristine(final_outcome, "FINAL_LOCK"):
            _fail("STAGE_STATE_INVALID")
        if not cert_ok and not final_ok:
            return "STOP_PREOUTCOME_SUPPORT", "DUAL_PARTITION_SUPPORT_FAIL"
        if not cert_ok:
            return "STOP_PREOUTCOME_SUPPORT", "CERTIFICATION_SUPPORT_FAIL"
        return "STOP_PREOUTCOME_SUPPORT", "FINAL_LOCK_SUPPORT_FAIL"

    if not cert_ok or not final_ok:
        _fail("STAGE_STATE_INVALID")
    _outcome_complete(cert_outcome, cert_support, "CERTIFICATION")

    if cert_outcome["fdp_ucb"] > 0.35:
        cert_route = ("STOP_CERTIFICATION_FDP", "CERTIFICATION_FDP_UCB_ABOVE_LIMIT")
    elif cert_outcome["value_lcb"] <= 0:
        cert_route = ("STOP_CERTIFICATION_VALUE", "CERTIFICATION_VALUE_LCB_NOT_POSITIVE")
    elif not _technical_pass(cert_outcome):
        cert_route = ("HOLD_CERTIFICATION_TECHNICAL_INFLUENCE", "CERTIFICATION_TECHNICAL_INFLUENCE_FAIL")
    else:
        cert_route = None

    if stage == "CERT_STOP":
        if cert_route is None or not _outcome_pristine(final_outcome, "FINAL_LOCK"):
            _fail("STAGE_STATE_INVALID")
        return cert_route
    if cert_route is not None:
        _fail("STAGE_STATE_INVALID")

    _outcome_complete(final_outcome, final_support, "FINAL_LOCK")
    evaluation_hashes = {
        cert_outcome["evaluation_artifact_sha256"],
        final_outcome["evaluation_artifact_sha256"],
    }
    if len(evaluation_hashes) != 2:
        _fail("OUTCOME_PROVENANCE_INVALID")
    fdp_fail = final_outcome["fdp_ucb"] > 0.35
    value_fail = final_outcome["value_lcb"] <= 0
    if fdp_fail or value_fail:
        if fdp_fail and value_fail:
            detail = "FINAL_FDP_AND_VALUE_GATE_FAIL"
        elif fdp_fail:
            detail = "FINAL_FDP_UCB_ABOVE_LIMIT"
        else:
            detail = "FINAL_VALUE_LCB_NOT_POSITIVE"
        return "FINAL_FAIL_PRIMARY_GATE", detail
    if not _technical_pass(final_outcome):
        return "HOLD_FINAL_TECHNICAL_INFLUENCE", "FINAL_TECHNICAL_INFLUENCE_FAIL"
    return (
        "FINAL_PASS_COMPLETE_CASE_ONLY",
        "FINAL_PRIMARY_COMPLETE_CASE_GATES_PASS",
    )


def _expected_status(stage: str, route: str) -> tuple[bool, str]:
    if stage == "STRUCTURAL":
        return (route == "STOP_STRUCTURAL_CONTRACT", "NOT_ASSESSED")
    if stage == "DEVELOPMENT_RULE_FROZEN_OR_STOP":
        return (route != "GO_DEVELOPMENT_RULE_FROZEN", "NOT_ASSESSED")
    if stage == "SUPPORT_STOP":
        return True, "NOT_ASSESSED"
    if stage == "CERT_STOP":
        return True, "CERTIFICATION_HOLD" if route.startswith("HOLD_") else "CERTIFICATION_FAIL"
    mapping = {
        "FINAL_FAIL_PRIMARY_GATE": "FINAL_FAIL",
        "HOLD_FINAL_TECHNICAL_INFLUENCE": "FINAL_HOLD",
        "FINAL_PASS_COMPLETE_CASE_ONLY": "FINAL_PASS",
    }
    return True, mapping[route]


def _validate_status_document(value: dict[str, Any], expected: ValidatedReturn) -> None:
    obj = _keys(
        value,
        {
            "schema_version",
            "protocol_id",
            "stage",
            "route",
            "route_detail",
            "terminal",
            "scientific_gate",
            "estimand_scope",
            "claim_ceiling",
            "missing_only_generalization",
            "comparator_interpretation",
        },
    )
    _common_header(obj)
    stage = _enum(obj["stage"], STAGES)
    route = _enum(obj["route"], ROUTES_BY_STAGE[stage])
    if stage != expected.stage:
        _fail("STAGE_MISMATCH")
    if route != expected.route:
        _fail("ROUTE_MISMATCH")
    if obj["route_detail"] != expected.route_detail:
        _fail("ROUTE_DETAIL_MISMATCH")
    terminal, scientific_gate = _expected_status(stage, route)
    if _bool(obj["terminal"]) is not terminal:
        _fail("TERMINAL_MISMATCH")
    if obj["scientific_gate"] != scientific_gate:
        _fail("SCIENTIFIC_GATE_MISMATCH")
    if obj["estimand_scope"] != ESTIMAND_SCOPE:
        _fail("SCHEMA_ENUM_INVALID")
    if obj["claim_ceiling"] != CLAIM_CEILING:
        _fail("SCHEMA_ENUM_INVALID")
    if obj["missing_only_generalization"] != MISSING_ONLY_GENERALIZATION:
        _fail("SCHEMA_ENUM_INVALID")
    if obj["comparator_interpretation"] != "DESCRIPTIVE_ONLY_NO_ALGORITHMIC_SUPERIORITY_CERTIFIED":
        _fail("SCHEMA_ENUM_INVALID")


def _validate_custody_document(value: dict[str, Any], expected: ValidatedReturn) -> None:
    obj = _keys(
        value,
        {
            "schema_version",
            "protocol_id",
            "stage",
            "matrix_structural_scan",
            "gr_whole_file_hash_access",
            "gr_identity_metadata_parse",
            "gr_endpoint_access_scope",
            "matrix_outcome_access_scope",
            "development_outcomes_access",
            "certification_outcomes_access",
            "final_outcomes_access",
            "final_atomic_claim",
            "certification_to_final_transition",
            "human_decision_between_certification_and_final",
            "final_rerun_executed",
            "manual_value_preview",
            "scientific_episode_values_returned",
            "private_identifiers_or_rows_returned",
            "source_payload_modified",
            "outward_regular_file_count",
        },
    )
    _common_header(obj)
    if obj["stage"] != expected.stage:
        _fail("STAGE_MISMATCH")
    _enum(obj["matrix_structural_scan"], ("NOT_STARTED", "AUTOMATED_STRUCTURE_INDEX_AND_FINITE_STATUS_ONLY"))
    _enum(obj["gr_whole_file_hash_access"], ("NOT_STARTED", "AUTOMATED_WHOLE_FILE_HASH_COMPLETED"))
    _enum(obj["gr_identity_metadata_parse"], ("NOT_STARTED", "AUTOMATED_ALLOWLISTED_IDENTITY_FIELDS_ONLY"))
    _enum(obj["gr_endpoint_access_scope"], ("UNOPENED", "LEARN_CALIBRATION_ONLY", "THROUGH_CERTIFICATION", "THROUGH_FINAL"))
    _enum(obj["matrix_outcome_access_scope"], ("UNOPENED", "LEARN_CALIBRATION_ONLY", "THROUGH_CERTIFICATION", "THROUGH_FINAL"))
    for key in ("development_outcomes_access", "certification_outcomes_access", "final_outcomes_access"):
        _enum(obj[key], ("UNOPENED", "OPENED_ONCE"))
    _enum(obj["final_atomic_claim"], ("NOT_CLAIMED", "CLAIMED_BEFORE_FIRST_FINAL_READ"))
    _enum(
        obj["certification_to_final_transition"],
        ("NOT_REACHED", "CERT_STOP_FINAL_UNOPENED", "AUTO_CONTINUED_NO_HUMAN_PAUSE"),
    )
    for key in (
        "human_decision_between_certification_and_final",
        "final_rerun_executed",
        "manual_value_preview",
        "scientific_episode_values_returned",
        "private_identifiers_or_rows_returned",
        "source_payload_modified",
    ):
        if _bool(obj[key]) is not False:
            _fail("CUSTODY_STATE_INVALID")
    if _integer(obj["outward_regular_file_count"], 4, 4) != 4:
        _fail("CUSTODY_STATE_INVALID")

    stage = expected.stage
    early_no_development = expected.route in {
        "HOLD_STRUCTURAL_PREFLIGHT",
        "STOP_STRUCTURAL_CONTRACT",
        "GO_STRUCTURAL_PREFLIGHT",
        "STOP_SPLIT_OR_CROSSFIT_LEAKAGE",
        "STOP_NUMERICAL_ENVIRONMENT",
        "STOP_NUMERICAL_CONTRACT",
    }
    expected_development = "UNOPENED" if early_no_development else "OPENED_ONCE"
    if obj["development_outcomes_access"] != expected_development:
        _fail("CUSTODY_STATE_INVALID")
    if stage == "STRUCTURAL":
        if obj["certification_outcomes_access"] != "UNOPENED" or obj["final_outcomes_access"] != "UNOPENED":
            _fail("CUSTODY_STATE_INVALID")
        if obj["final_atomic_claim"] != "NOT_CLAIMED" or obj["certification_to_final_transition"] != "NOT_REACHED":
            _fail("CUSTODY_STATE_INVALID")
    elif stage in ("DEVELOPMENT_RULE_FROZEN_OR_STOP", "SUPPORT_STOP"):
        if obj["certification_outcomes_access"] != "UNOPENED" or obj["final_outcomes_access"] != "UNOPENED":
            _fail("CUSTODY_STATE_INVALID")
        if obj["final_atomic_claim"] != "NOT_CLAIMED" or obj["certification_to_final_transition"] != "NOT_REACHED":
            _fail("CUSTODY_STATE_INVALID")
    elif stage == "CERT_STOP":
        if obj["certification_outcomes_access"] != "OPENED_ONCE" or obj["final_outcomes_access"] != "UNOPENED":
            _fail("CUSTODY_STATE_INVALID")
        if obj["final_atomic_claim"] != "NOT_CLAIMED" or obj["certification_to_final_transition"] != "CERT_STOP_FINAL_UNOPENED":
            _fail("CUSTODY_STATE_INVALID")
    else:
        if obj["certification_outcomes_access"] != "OPENED_ONCE" or obj["final_outcomes_access"] != "OPENED_ONCE":
            _fail("CUSTODY_STATE_INVALID")
        if obj["final_atomic_claim"] != "CLAIMED_BEFORE_FIRST_FINAL_READ":
            _fail("CUSTODY_STATE_INVALID")
        if obj["certification_to_final_transition"] != "AUTO_CONTINUED_NO_HUMAN_PAUSE":
            _fail("CUSTODY_STATE_INVALID")

    if stage != "STRUCTURAL":
        if obj["matrix_structural_scan"] != "AUTOMATED_STRUCTURE_INDEX_AND_FINITE_STATUS_ONLY":
            _fail("CUSTODY_STATE_INVALID")
        if obj["gr_whole_file_hash_access"] != "AUTOMATED_WHOLE_FILE_HASH_COMPLETED":
            _fail("CUSTODY_STATE_INVALID")
        if obj["gr_identity_metadata_parse"] != "AUTOMATED_ALLOWLISTED_IDENTITY_FIELDS_ONLY":
            _fail("CUSTODY_STATE_INVALID")
    scope = (
        "UNOPENED"
        if obj["development_outcomes_access"] == "UNOPENED"
        else "LEARN_CALIBRATION_ONLY"
    )
    if obj["certification_outcomes_access"] == "OPENED_ONCE":
        scope = "THROUGH_CERTIFICATION"
    if obj["final_outcomes_access"] == "OPENED_ONCE":
        scope = "THROUGH_FINAL"
    if obj["gr_endpoint_access_scope"] != scope or obj["matrix_outcome_access_scope"] != scope:
        _fail("CUSTODY_STATE_INVALID")


def _validate_manifest(value: dict[str, Any], documents: Mapping[str, bytes], expected: ValidatedReturn) -> None:
    obj = _keys(
        value,
        {
            "schema_version",
            "protocol_id",
            "stage",
            "route",
            "manifest_scope",
            "packable_member_count",
            "validation_report_packable",
            "files",
        },
    )
    _common_header(obj)
    if obj["stage"] != expected.stage or obj["route"] != expected.route:
        _fail("MANIFEST_MISMATCH")
    if obj["manifest_scope"] != "EXACT_NON_MANIFEST_RETURN_MEMBERS":
        _fail("MANIFEST_MISMATCH")
    if _integer(obj["packable_member_count"], 4, 4) != 4 or _bool(obj["validation_report_packable"]) is not False:
        _fail("MANIFEST_MISMATCH")
    files = _keys(obj["files"], set(MANIFESTED_FILES))
    for name in MANIFESTED_FILES:
        entry = _keys(files[name], {"bytes", "sha256"})
        if _integer(entry["bytes"], 1, MAX_MEMBER_BYTES) != len(documents[name]):
            _fail("MANIFEST_MISMATCH")
        if _hash(entry["sha256"]) != hashlib.sha256(documents[name]).hexdigest():
            _fail("MANIFEST_MISMATCH")


def validate_documents(documents: Mapping[str, bytes]) -> ValidatedReturn:
    if type(documents) is not dict or set(documents) != set(PACKABLE_FILES):
        _fail("RETURN_MEMBER_SET_INVALID")
    parsed = {name: parse_json_bytes(documents[name]) for name in PACKABLE_FILES}
    aggregates = parsed["SAFE_AGGREGATES.json"]
    route, detail = _validate_aggregate_document(aggregates)
    stage = aggregates["stage"]
    expected = ValidatedReturn(stage=stage, route=route, route_detail=detail)
    _validate_status_document(parsed["RETURN_STATUS.json"], expected)
    _validate_custody_document(parsed["CUSTODY_SUMMARY.json"], expected)
    _validate_manifest(parsed["RETURN_MANIFEST.json"], documents, expected)
    return expected


def validate_return_directory(path: str | os.PathLike[str]) -> ValidatedReturn:
    root = Path(path)
    try:
        root_stat = root.lstat()
    except OSError:
        _fail("DIRECTORY_ACCESS_INVALID")
    if not stat.S_ISDIR(root_stat.st_mode) or root.is_symlink():
        _fail("DIRECTORY_ACCESS_INVALID")
    try:
        children = list(root.iterdir())
    except OSError:
        _fail("DIRECTORY_ACCESS_INVALID")
    if {child.name for child in children} != set(PACKABLE_FILES):
        _fail("RETURN_MEMBER_SET_INVALID")
    documents: dict[str, bytes] = {}
    for child in children:
        try:
            info = child.lstat()
        except OSError:
            _fail("RETURN_MEMBER_ACCESS_INVALID")
        if not stat.S_ISREG(info.st_mode) or child.is_symlink() or info.st_nlink != 1:
            _fail("RETURN_MEMBER_NOT_EXACT_REGULAR_FILE")
        if info.st_size > MAX_MEMBER_BYTES:
            _fail("MEMBER_TOO_LARGE")
        try:
            documents[child.name] = child.read_bytes()
        except OSError:
            _fail("RETURN_MEMBER_ACCESS_INVALID")
    return validate_documents(documents)


def build_manifest(documents: Mapping[str, bytes], stage: str, route: str) -> dict[str, Any]:
    if set(documents) != set(MANIFESTED_FILES):
        _fail("RETURN_MEMBER_SET_INVALID")
    _enum(stage, STAGES)
    _enum(route, ROUTES_BY_STAGE[stage])
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "stage": stage,
        "route": route,
        "manifest_scope": "EXACT_NON_MANIFEST_RETURN_MEMBERS",
        "packable_member_count": 4,
        "validation_report_packable": False,
        "files": {
            name: {"bytes": len(documents[name]), "sha256": hashlib.sha256(documents[name]).hexdigest()}
            for name in MANIFESTED_FILES
        },
    }
