"""Canonical value-safe projections from sealed model artifacts.

The functions here are the only model-owned source for development hashes and
the complete SUPPORT/outcome records.  They do not grant state transitions;
the state/backend integration must still consume the corresponding capability.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from .authority import episode_frame_sha256
from .calibration import _screen_summary
from .comparators import risk_only_descriptive_threshold, value_only_descriptive_threshold
from .errors import ModelFailureCode, closed_entry, require
from .features import validate_episode_row_identity
from .private_types import (
    CalibrationNoRuleResult,
    CalibrationResult,
    ComparatorModelBundle,
    OutcomeModelPair,
    PreActionEpisode,
    PreOutcomeActionRegistry,
    PrivateEpisode,
    PrivateEvaluation,
    _ArtifactCapability,
    _capability,
    _freeze_node,
    _validate_preoutcome_registry,
)
from .support import _preoutcome_support


_HASH = re.compile(r"^[0-9a-f]{64}$")
_SUPPORT_PROJECTION_DOMAIN = b"LINCS_LJP_SUPPORT_RETURN_PROJECTION_V2_20260820\x00"
_OUTCOME_PROJECTION_DOMAIN = b"LINCS_LJP_OUTCOME_RETURN_PROJECTION_V2_20260820\x00"
_SUPPORT_PROJECTION_SEAL = object()
_OUTCOME_PROJECTION_SEAL = object()
_SUPPORT_RETURN_FIELDS = frozenset(
    {
        "activated_components",
        "activated_primary_episodes",
        "component_equal_activation_fraction",
        "max_component_equal_action_weight_share",
        "primary_action_registry_sha256",
        "primary_components",
        "primary_episodes",
        "represented_batches",
        "represented_cells",
        "represented_groups",
    }
)
_SUPPORT_PROVENANCE_FIELDS = frozenset(
    {
        "calibration_rule_sha256",
        "method_id",
        "model_pair_sha256",
        "partition",
        "primary_action_result_sha256",
        "primary_frame_kind",
        "primary_frame_sha256",
        "primary_registry_sha256",
    }
)
_OUTCOME_RETURN_FIELDS = frozenset(
    {
        "activated_components",
        "committed_primary_registry_sha256",
        "evaluated_components",
        "evaluation_artifact_sha256",
        "fdp_ucb",
        "frame_kind",
        "partition",
        "selected_primary_episodes",
        "selected_unevaluable_primary_episodes",
        "twelve_group_diagnostics",
        "value_lcb",
    }
)
_OUTCOME_PROVENANCE_FIELDS = frozenset(
    {
        "calibration_rule_sha256",
        "method_id",
        "model_pair_sha256",
        "partition",
        "primary_action_result_sha256",
        "primary_evaluation_artifact_sha256",
        "primary_frame_kind",
        "primary_frame_sha256",
        "primary_prediction_artifact_sha256",
        "primary_registry_sha256",
    }
)
_RETURN_METHODS = (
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


def _canonical_sha(value: Mapping[str, object]) -> str:
    try:
        payload = json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError):
        require(False, ModelFailureCode.STOP_CONTRACT_BINDING)
    return hashlib.sha256(payload).hexdigest()


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if type(value) is tuple:
        return [_plain(item) for item in value]
    return value


def _projection_sha(
    domain: bytes,
    return_row: Mapping[str, object],
    provenance: Mapping[str, object],
) -> str:
    return hashlib.sha256(
        domain
        + json.dumps(
            {"provenance": _plain(provenance), "return_row": _plain(return_row)},
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()


@dataclass(frozen=True, slots=True, repr=False)
class SupportReturnProjection:
    return_row: Mapping[str, object]
    provenance: Mapping[str, object]
    projection_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(
            self._seal is _SUPPORT_PROJECTION_SEAL
            and type(self.return_row) is MappingProxyType
            and type(self.provenance) is MappingProxyType,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        expected = _projection_sha(
            _SUPPORT_PROJECTION_DOMAIN, self.return_row, self.provenance
        )
        require(
            self.projection_sha256 == expected
            and self._capability.domain == _SUPPORT_PROJECTION_DOMAIN
            and self._capability.sha256 == expected,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )


@dataclass(frozen=True, slots=True, repr=False)
class OutcomeReturnProjection:
    return_row: Mapping[str, object]
    provenance: Mapping[str, object]
    projection_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(
            self._seal is _OUTCOME_PROJECTION_SEAL
            and type(self.return_row) is MappingProxyType
            and type(self.provenance) is MappingProxyType,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        expected = _projection_sha(
            _OUTCOME_PROJECTION_DOMAIN, self.return_row, self.provenance
        )
        require(
            self.projection_sha256 == expected
            and self._capability.domain == _OUTCOME_PROJECTION_DOMAIN
            and self._capability.sha256 == expected,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )


def _make_support_projection(
    return_row: Mapping[str, object], provenance: Mapping[str, object]
) -> SupportReturnProjection:
    frozen_row = _freeze_node(dict(return_row))
    frozen_provenance = _freeze_node(dict(provenance))
    digest = _projection_sha(
        _SUPPORT_PROJECTION_DOMAIN, frozen_row, frozen_provenance
    )
    return SupportReturnProjection(
        frozen_row,
        frozen_provenance,
        digest,
        _capability(_SUPPORT_PROJECTION_DOMAIN, digest),
        _SUPPORT_PROJECTION_SEAL,
    )


def _make_outcome_projection(
    return_row: Mapping[str, object], provenance: Mapping[str, object]
) -> OutcomeReturnProjection:
    frozen_row = _freeze_node(dict(return_row))
    frozen_provenance = _freeze_node(dict(provenance))
    digest = _projection_sha(
        _OUTCOME_PROJECTION_DOMAIN, frozen_row, frozen_provenance
    )
    return OutcomeReturnProjection(
        frozen_row,
        frozen_provenance,
        digest,
        _capability(_OUTCOME_PROJECTION_DOMAIN, digest),
        _OUTCOME_PROJECTION_SEAL,
    )


def _sealed_registry_rows(
    rows: Sequence[PrivateEpisode | PreActionEpisode],
    registry: PreOutcomeActionRegistry,
    *,
    frame_kind: str,
) -> None:
    _validate_preoutcome_registry(registry)
    frame = registry.frame_stamp
    episodes = tuple(row.episode_bytes for row in rows)
    require(
        len(episodes) == len(set(episodes))
        and frame.frame_kind == frame_kind
        and frame.record_count == len(episodes),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    for row in rows:
        validate_episode_row_identity(row)
    stamp = frame.partition_stamp
    observed = episode_frame_sha256(
        frame_id=frame.frame_id,
        partition=frame.partition,
        data_contract_sha256=stamp.data_contract_sha256,
        model_contract_sha256=stamp.model_contract_sha256,
        source_manifest_sha256=stamp.source_manifest_sha256,
        plan_sha256=stamp.plan_sha256,
        retained_frame_sha256=stamp.retained_frame_sha256,
        component_set_digest=stamp.component_set_sha256,
        component_count=stamp.component_count,
        episodes=episodes,
    )
    require(observed == frame.frame_sha256, ModelFailureCode.STOP_CONTRACT_BINDING)


def _evaluation_frame_matches(frame: object, episodes: Sequence[bytes]) -> bool:
    try:
        stamp = frame.partition_stamp
        return frame.frame_sha256 == episode_frame_sha256(
            frame_id=frame.frame_id,
            partition=frame.partition,
            data_contract_sha256=stamp.data_contract_sha256,
            model_contract_sha256=stamp.model_contract_sha256,
            source_manifest_sha256=stamp.source_manifest_sha256,
            plan_sha256=stamp.plan_sha256,
            retained_frame_sha256=stamp.retained_frame_sha256,
            component_set_digest=stamp.component_set_sha256,
            component_count=stamp.component_count,
            episodes=episodes,
        )
    except (AttributeError, TypeError, ValueError):
        return False


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def baseline_registry_projection(
    calibration: CalibrationResult | CalibrationNoRuleResult,
    comparator_bundle: ComparatorModelBundle | None,
) -> dict[str, str]:
    """Project only closed method statuses; never upgrades the oracle claim."""
    if type(calibration) is CalibrationNoRuleResult:
        calibration.__post_init__()
        require(comparator_bundle is None, ModelFailureCode.STOP_CONTRACT_BINDING)
        return {method: "NOT_REACHED" for method in _RETURN_METHODS}
    require(type(calibration) is CalibrationResult, ModelFailureCode.STOP_CONTRACT_BINDING)
    calibration.__post_init__()
    require(
        type(comparator_bundle) is ComparatorModelBundle
        and comparator_bundle.calibration_stamp == calibration.calibration_stamp,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    comparator_bundle.__post_init__()
    risk = risk_only_descriptive_threshold(calibration.private_candidate_rows)
    value = value_only_descriptive_threshold(
        calibration.private_candidate_rows,
        complete_counterfactuals=comparator_bundle.complete_calibration_counterfactuals,
    )
    result = {
        "PRIMARY": "FROZEN",
        "UNGATED_ENB": "FROZEN",
        "RISK_ONLY_LTT": "FROZEN" if risk is not None else "FALLBACK_NEVER_Z",
        "VALUE_ONLY_SIMULTANEOUS_SAFE_IMPROVEMENT": (
            "NOT_APPLICABLE"
            if not comparator_bundle.complete_calibration_counterfactuals
            else ("FROZEN" if value is not None else "FALLBACK_NEVER_Z")
        ),
        "SHARED_SCORE_NO_JOINT_AUTHORIZATION": "FROZEN",
        "HASH_RANDOM_MATCHED_100": "FROZEN",
        "X_ERROR_RISK_MATCHED": "FROZEN",
        "METADATA_GAIN_MATCHED": "FROZEN",
        "X_NORM_NOVELTY_MATCHED": "FROZEN",
        "NEVER_Z": "FROZEN",
        "ALWAYS_Z": "FROZEN",
        # Deliberately differs from the current RETURN enum.  Until that enum
        # admits this honest status, production packaging remains fail-closed.
        "ORACLE_NET_GAIN_MATCHED": "DESCRIPTIVE_NOT_IMPLEMENTED",
        "EDDI_FULL_AFA": "NOT_APPLICABLE",
        "FULL_EVSI": "NOT_APPLICABLE",
        "SPIBB": "NOT_APPLICABLE",
        "CSPI_MT": "NOT_APPLICABLE",
    }
    require(tuple(result) == _RETURN_METHODS, ModelFailureCode.STOP_CONTRACT_BINDING)
    return result


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def development_return_projection(
    runtime: object,
    outcome_models: OutcomeModelPair,
    calibration: CalibrationResult | CalibrationNoRuleResult,
    comparator_bundle: ComparatorModelBundle | None,
) -> dict[str, object]:
    """Single canonical source for development summary and all four hashes."""
    environment = getattr(runtime, "environment_sha256", None)
    parity = getattr(runtime, "parity_sha256", None)
    bindings = getattr(runtime, "bindings", None)
    require(
        type(environment) is str
        and _HASH.fullmatch(environment) is not None
        and type(parity) is str
        and _HASH.fullmatch(parity) is not None
        and isinstance(bindings, Mapping)
        and all(type(key) is str and type(value) is str and _HASH.fullmatch(value) for key, value in bindings.items()),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    outcome_models.__post_init__()
    if type(calibration) is CalibrationResult:
        calibration.__post_init__()
        require(
            calibration.outcome_model_pair_sha256 == outcome_models.model_pair_sha256
            and type(comparator_bundle) is ComparatorModelBundle
            and comparator_bundle.calibration_stamp == calibration.calibration_stamp,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        comparator_bundle.__post_init__()
        screen = _screen_summary(calibration.private_candidate_rows)
        require(screen["any_candidate_passed_all_screens"] is True, ModelFailureCode.STOP_CONTRACT_BINDING)
        calibration_artifact = calibration.rule_sha256
        rule_hash: str | None = calibration.rule_sha256
        rule_status = "FROZEN"
    else:
        require(type(calibration) is CalibrationNoRuleResult, ModelFailureCode.STOP_CONTRACT_BINDING)
        calibration.__post_init__()
        require(
            calibration.outcome_model_pair_sha256 == outcome_models.model_pair_sha256
            and calibration.numerical_profile_sha256 == environment
            and comparator_bundle is None,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        screen = dict(calibration.screen_summary)
        calibration_artifact = calibration.no_rule_artifact_sha256
        rule_hash = None
        rule_status = "NO_ELIGIBLE_RULE"
    development_hash = _canonical_sha(
        {
            "calibration_artifact_sha256": calibration_artifact,
            "calibration_frame_sha256": calibration.calibration_frame_stamp.frame_sha256,
            "contract_bindings": {key: bindings[key] for key in sorted(bindings)},
            "manifest_sha256": (
                calibration.acquisition_fit.manifest_sha256
                if type(calibration) is CalibrationResult
                else calibration.manifest_sha256
            ),
            "numerical_parity_sha256": parity,
            "numerical_profile_sha256": environment,
            "outcome_model_pair_sha256": outcome_models.model_pair_sha256,
            "protocol": "LINCS_LJP_GATE1_DEVELOPMENT_ARTIFACT_MANIFEST_V1_20260818",
        }
    )
    baseline_status = baseline_registry_projection(calibration, comparator_bundle)
    baseline_hash = (
        None
        if comparator_bundle is None
        else _canonical_sha(
            {
                "comparator_bundle_sha256": comparator_bundle.bundle_artifact_sha256,
                "method_status": baseline_status,
                "protocol": "LINCS_LJP_GATE1_BASELINE_REGISTRY_MANIFEST_V1_20260818",
                "rule_manifest_sha256": calibration.rule_sha256,
            }
        )
    )
    return {
        "split_and_crossfit_check": "PASS",
        "numerical_environment_check": "PASS",
        "numerical_contract_check": "PASS",
        "development_m_frame_check": "PASS",
        "rule_freeze_status": rule_status,
        "screen_summary": screen,
        "artifact_hashes": {
            "numerical_profile_sha256": environment,
            "development_artifact_manifest_sha256": development_hash,
            "rule_manifest_sha256": rule_hash,
            "baseline_registry_manifest_sha256": baseline_hash,
        },
    }


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def support_return_projection(
    primary_rows: Sequence[PrivateEpisode | PreActionEpisode],
    primary_registry: PreOutcomeActionRegistry,
    *,
    method_id: str = "PRIMARY",
) -> SupportReturnProjection:
    """Build one partition's exact non-null RETURN support row."""
    require(method_id == "PRIMARY", ModelFailureCode.STOP_CONTRACT_BINDING)
    _sealed_registry_rows(primary_rows, primary_registry, frame_kind="PRIMARY")
    require(
        primary_registry.frame_stamp.frame_kind == "PRIMARY"
        and method_id in primary_registry.records,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    primary_action = primary_registry.records[method_id].action
    primary_episodes = {row.episode_bytes for row in primary_rows}
    primary_components = {row.component_bytes for row in primary_rows}
    expected_components = primary_registry.frame_stamp.partition_stamp.component_count
    require(
        len(primary_components) == expected_components
        and set(primary_action.actions) == primary_episodes,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    support = _preoutcome_support(
        primary_rows,
        primary_action.actions,
        expected_components=expected_components,
    )
    require(
        len(
            {
                primary_registry.calibration_rule_sha256,
                primary_registry.model_pair_sha256,
                primary_registry.registry_sha256,
            }
        )
        == 3,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    return_row = {
        "primary_components": expected_components,
        "primary_episodes": len(primary_rows),
        "activated_components": support.activated_components,
        "activated_primary_episodes": sum(primary_action.actions.values()),
        "component_equal_activation_fraction": support.component_equal_activation_fraction,
        "represented_groups": support.covered_groups,
        "represented_batches": support.covered_batches,
        "represented_cells": support.covered_cells,
        "max_component_equal_action_weight_share": support.max_group_action_fraction,
        "primary_action_registry_sha256": primary_registry.registry_sha256,
    }
    provenance = {
        "calibration_rule_sha256": primary_registry.calibration_rule_sha256,
        "method_id": method_id,
        "model_pair_sha256": primary_registry.model_pair_sha256,
        "partition": primary_registry.frame_stamp.partition,
        "primary_action_result_sha256": primary_action.action_result_sha256,
        "primary_frame_kind": primary_registry.frame_stamp.frame_kind,
        "primary_frame_sha256": primary_registry.frame_stamp.frame_sha256,
        "primary_registry_sha256": primary_registry.registry_sha256,
    }
    return _make_support_projection(return_row, provenance)


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def outcome_return_projection(
    primary: PrivateEvaluation,
) -> OutcomeReturnProjection:
    """Build the complete exact RETURN outcome row from the primary record."""
    require(type(primary) is PrivateEvaluation, ModelFailureCode.STOP_CONTRACT_BINDING)
    primary.__post_init__()
    require(
        primary.method_id == "PRIMARY"
        and primary.registry_sha256 is not None
        and primary.frame_stamp.frame_kind == "PRIMARY"
        and primary.technical_assessed is True
        and len(primary.leave_one_group_out) == 12,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    primary_ids = {row.episode_bytes for row in primary.contributions}
    require(
        len(primary.component_episode_counts) == 21
        and primary.frame_stamp.record_count == len(primary_ids),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    require(
        _evaluation_frame_matches(primary.frame_stamp, tuple(primary_ids)),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    require(
        primary.min_abs_contribution_fraction is not None
        and primary.max_abs_contribution_fraction is not None
        and primary.zero_absolute_contribution_denominator is not None
        and primary.zero_remaining_episode_component is not None
        and all(math.isfinite(value) for value in primary.leave_one_group_out.values()),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    selected = tuple(row for row in primary.contributions if row.action)
    require(len(selected) > 0, ModelFailureCode.STOP_CONTRACT_BINDING)
    unevaluable = sum(not row.evaluable for row in selected)
    require(
        len(selected) >= primary.activated_components
        and (unevaluable == 0 or primary.fdp_ucb > 0.0)
        and (
            unevaluable != len(selected)
            or (primary.fdp_ucb == 1.0 and primary.value_lcb <= 0.0)
        )
        and len(
            {
                primary.calibration_rule_sha256,
                primary.model_pair_sha256,
                primary.registry_sha256,
                primary.evaluation_artifact_sha256,
            }
        )
        == 4,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    diagnostics = primary.technical_diagnostics_projection()
    require(diagnostics["groups_evaluated"] == 12, ModelFailureCode.STOP_CONTRACT_BINDING)
    return_row = {
        "partition": primary.frame_stamp.partition,
        "frame_kind": primary.frame_stamp.frame_kind,
        "committed_primary_registry_sha256": primary.registry_sha256,
        "evaluation_artifact_sha256": primary.evaluation_artifact_sha256,
        "evaluated_components": len(primary.component_episode_counts),
        "activated_components": primary.activated_components,
        "selected_primary_episodes": len(selected),
        "selected_unevaluable_primary_episodes": unevaluable,
        "fdp_ucb": primary.fdp_ucb,
        "value_lcb": primary.value_lcb,
        "twelve_group_diagnostics": diagnostics,
    }
    provenance = {
        "calibration_rule_sha256": primary.calibration_rule_sha256,
        "method_id": primary.method_id,
        "model_pair_sha256": primary.model_pair_sha256,
        "partition": primary.frame_stamp.partition,
        "primary_action_result_sha256": primary.action_result_sha256,
        "primary_evaluation_artifact_sha256": primary.evaluation_artifact_sha256,
        "primary_frame_kind": primary.frame_stamp.frame_kind,
        "primary_frame_sha256": primary.frame_stamp.frame_sha256,
        "primary_prediction_artifact_sha256": primary.prediction_artifact_sha256,
        "primary_registry_sha256": primary.registry_sha256,
    }
    return _make_outcome_projection(return_row, provenance)


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def validate_support_return_projection(
    projection: SupportReturnProjection,
    *,
    expected_partition: str,
) -> str:
    """Authenticate one sealed SUPPORT envelope before consuming its row."""
    require(
        type(projection) is SupportReturnProjection
        and expected_partition in {"CERTIFICATION", "FINAL_LOCK"},
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    projection.__post_init__()
    row = projection.return_row
    provenance = projection.provenance
    require(
        set(row) == _SUPPORT_RETURN_FIELDS
        and set(provenance) == _SUPPORT_PROVENANCE_FIELDS
        and provenance["partition"] == expected_partition
        and provenance["method_id"] == "PRIMARY"
        and provenance["primary_frame_kind"] == "PRIMARY"
        and row["primary_components"] == 21
        and row["primary_action_registry_sha256"]
        == provenance["primary_registry_sha256"],
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    for key in (
        "calibration_rule_sha256",
        "model_pair_sha256",
        "primary_action_result_sha256",
        "primary_frame_sha256",
        "primary_registry_sha256",
    ):
        require(
            type(provenance[key]) is str
            and _HASH.fullmatch(provenance[key]) is not None,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
    require(
        len(
            {
                provenance["calibration_rule_sha256"],
                provenance["model_pair_sha256"],
                provenance["primary_registry_sha256"],
            }
        )
        == 3,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    return projection.projection_sha256


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def validate_outcome_return_projection(
    projection: OutcomeReturnProjection,
    *,
    expected_partition: str,
) -> str:
    """Authenticate one sealed outcome envelope before consuming its row."""
    require(
        type(projection) is OutcomeReturnProjection
        and expected_partition in {"CERTIFICATION", "FINAL_LOCK"},
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    projection.__post_init__()
    row = projection.return_row
    provenance = projection.provenance
    require(
        set(row) == _OUTCOME_RETURN_FIELDS
        and set(provenance) == _OUTCOME_PROVENANCE_FIELDS
        and row["partition"] == expected_partition
        == provenance["partition"]
        and row["frame_kind"] == provenance["primary_frame_kind"] == "PRIMARY"
        and provenance["method_id"] == "PRIMARY"
        and row["committed_primary_registry_sha256"]
        == provenance["primary_registry_sha256"]
        and row["evaluation_artifact_sha256"]
        == provenance["primary_evaluation_artifact_sha256"],
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    for key in (
        "calibration_rule_sha256",
        "model_pair_sha256",
        "primary_action_result_sha256",
        "primary_evaluation_artifact_sha256",
        "primary_frame_sha256",
        "primary_prediction_artifact_sha256",
        "primary_registry_sha256",
    ):
        require(
            type(provenance[key]) is str
            and _HASH.fullmatch(provenance[key]) is not None,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
    require(
        len(
            {
                provenance["calibration_rule_sha256"],
                provenance["model_pair_sha256"],
                provenance["primary_registry_sha256"],
                provenance["primary_evaluation_artifact_sha256"],
            }
        )
        == 4,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    return projection.projection_sha256


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def validate_support_outcome_projection_pair(
    support: SupportReturnProjection,
    outcome: OutcomeReturnProjection,
    *,
    expected_partition: str,
) -> str:
    """Bind one support row to the exact later outcome row and registries."""
    validate_support_return_projection(
        support, expected_partition=expected_partition
    )
    validate_outcome_return_projection(
        outcome, expected_partition=expected_partition
    )
    require(
        support.provenance["partition"] == expected_partition
        == outcome.provenance["partition"]
        and support.provenance["primary_registry_sha256"]
        == outcome.provenance["primary_registry_sha256"]
        and support.provenance["primary_action_result_sha256"]
        == outcome.provenance["primary_action_result_sha256"]
        and support.provenance["calibration_rule_sha256"]
        == outcome.provenance["calibration_rule_sha256"]
        and support.provenance["model_pair_sha256"]
        == outcome.provenance["model_pair_sha256"]
        and support.provenance["primary_frame_sha256"]
        == outcome.provenance["primary_frame_sha256"]
        and support.return_row["activated_primary_episodes"]
        == outcome.return_row["selected_primary_episodes"]
        and support.return_row["primary_components"]
        == outcome.return_row["evaluated_components"]
        and support.return_row["activated_components"]
        == outcome.return_row["activated_components"],
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    return _canonical_sha(
        {
            "outcome_projection_sha256": outcome.projection_sha256,
            "partition": expected_partition,
            "protocol": "LINCS_LJP_SUPPORT_OUTCOME_PAIR_V2_20260820",
            "support_projection_sha256": support.projection_sha256,
        }
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def validate_dual_partition_outcome_projections(
    certification: OutcomeReturnProjection,
    final_lock: OutcomeReturnProjection,
) -> str:
    """Bind CERTIFICATION/FINAL primary outcome rows."""
    validate_outcome_return_projection(
        certification, expected_partition="CERTIFICATION"
    )
    validate_outcome_return_projection(final_lock, expected_partition="FINAL_LOCK")
    require(
        certification.provenance["partition"] == "CERTIFICATION"
        and final_lock.provenance["partition"] == "FINAL_LOCK"
        and certification.provenance["calibration_rule_sha256"]
        == final_lock.provenance["calibration_rule_sha256"]
        and certification.provenance["model_pair_sha256"]
        == final_lock.provenance["model_pair_sha256"],
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    evaluations = {
        certification.provenance["primary_evaluation_artifact_sha256"],
        final_lock.provenance["primary_evaluation_artifact_sha256"],
    }
    registries = {
        certification.provenance["primary_registry_sha256"],
        final_lock.provenance["primary_registry_sha256"],
    }
    domain_commitments = {
        certification.provenance["calibration_rule_sha256"],
        certification.provenance["model_pair_sha256"],
        *evaluations,
        *registries,
    }
    require(
        len(evaluations) == 2
        and len(registries) == 2
        and len(domain_commitments) == 6,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    return _canonical_sha(
        {
            "certification_projection_sha256": certification.projection_sha256,
            "final_lock_projection_sha256": final_lock.projection_sha256,
            "protocol": "LINCS_LJP_DUAL_OUTCOME_PROJECTION_V2_20260820",
        }
    )
