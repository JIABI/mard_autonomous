"""Outcome-free support and action-distribution checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Mapping, Sequence

from .authority import (
    EVALUATION_PARTITIONS,
    _verify_synthetic_frame_binding,
    _verify_synthetic_partition_binding,
    verify_official_frame_binding,
    verify_official_partition_binding,
)
from .errors import ModelFailureCode, closed_entry, require
from .features import validate_episode_row_identity
from .policy import _validate_action_result
from .private_types import (
    PreActionEpisode,
    PreOutcomeActionRegistry,
    PrivateActionResult,
    PrivateEpisode,
    _validate_preoutcome_registry,
)


@dataclass(frozen=True, slots=True)
class SupportResult:
    passed: bool
    activated_components: int
    component_equal_activation_fraction: float
    covered_groups: int
    covered_batches: int
    covered_cells: int
    max_group_action_fraction: float | None

    def safe_projection(self) -> dict[str, int | float | bool | None]:
        return {
            "passed": self.passed,
            "activated_components": self.activated_components,
            "component_equal_activation_fraction": self.component_equal_activation_fraction,
            "covered_groups": self.covered_groups,
            "covered_batches": self.covered_batches,
            "covered_cells": self.covered_cells,
            "max_group_action_fraction": self.max_group_action_fraction,
        }


def _frame_components(
    rows: Sequence[PrivateEpisode | PreActionEpisode],
    partition_components: Sequence[bytes],
    *,
    frame_kind: str,
) -> tuple[bytes, ...]:
    require(frame_kind == "PRIMARY", ModelFailureCode.STOP_CONTRACT_BINDING)
    try:
        row_components = tuple(sorted({row.component_bytes for row in rows}))
        components = tuple(sorted(partition_components))
    except Exception:
        require(False, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(
        len(components) == len(set(components))
        and row_components == components,
        ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
    )
    return components


def _committed_action(
    registry: PreOutcomeActionRegistry,
    method_id: str,
    expected_registry_sha256: str,
    expected_action_result_sha256: str,
    frame_stamp: object,
) -> PrivateActionResult:
    _validate_preoutcome_registry(registry)
    require(
        method_id in registry.records
        and registry.registry_sha256 == expected_registry_sha256
        and registry.frame_stamp == frame_stamp
        and registry.records[method_id].action.action_result_sha256
        == expected_action_result_sha256,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    action_result = registry.records[method_id].action
    _validate_action_result(action_result, registry.frame_stamp)
    return action_result


def _preoutcome_support(
    rows: Sequence[PrivateEpisode | PreActionEpisode],
    actions: Mapping[bytes, bool],
    *,
    expected_components: int = 21,
    minimum_activated_components: int = 14,
    minimum_activation_fraction: float = 0.5395375244676814,
    required_groups: int = 8,
    required_batches: int = 2,
    required_cells: int = 6,
) -> SupportResult:
    require(len(rows) > 0 and len({row.episode_bytes for row in rows}) == len(rows), ModelFailureCode.STOP_PREOUTCOME_SUPPORT)
    require(set(actions) == {row.episode_bytes for row in rows}, ModelFailureCode.STOP_PREOUTCOME_SUPPORT)
    require(all(type(value) is bool for value in actions.values()), ModelFailureCode.STOP_PREOUTCOME_SUPPORT)
    for row in rows:
        validate_episode_row_identity(row)
    components = sorted({row.component_bytes for row in rows})
    require(len(components) == expected_components, ModelFailureCode.STOP_PREOUTCOME_SUPPORT)
    by_component: dict[bytes, list[PrivateEpisode | PreActionEpisode]] = {component: [] for component in components}
    for row in rows:
        by_component[row.component_bytes].append(row)
    activated = 0
    fractions: list[float] = []
    group_weight: dict[tuple[bytes, bytes], float] = {}
    for component, component_rows in by_component.items():
        selected = sum(int(actions[row.episode_bytes]) for row in component_rows)
        activated += int(selected > 0)
        fractions.append(selected / len(component_rows))
        for row in component_rows:
            if actions[row.episode_bytes]:
                key = (row.batch, row.cell)
                group_weight[key] = group_weight.get(key, 0.0) + 1.0 / (expected_components * len(component_rows))
    fraction = math.fsum(fractions) / expected_components
    positive = {key: value for key, value in group_weight.items() if value > 0.0}
    total_weight = math.fsum(positive.values())
    max_fraction = None if total_weight == 0.0 else max(positive.values()) / total_weight
    batches = {key[0] for key in positive}
    cells = {key[1] for key in positive}
    passed = (
        activated >= minimum_activated_components
        and fraction > minimum_activation_fraction
        and len(positive) >= required_groups
        and len(batches) == required_batches
        and len(cells) == required_cells
        and max_fraction is not None
        and max_fraction <= 0.50
    )
    return SupportResult(passed, activated, fraction, len(positive), len(batches), len(cells), max_fraction)


@closed_entry(ModelFailureCode.STOP_PREOUTCOME_SUPPORT)
def preoutcome_support(
    rows: Sequence[PrivateEpisode | PreActionEpisode],
    registry: PreOutcomeActionRegistry,
    method_id: str,
    expected_registry_sha256: str,
    expected_action_result_sha256: str,
    partition_binding: object,
    frame_binding: object,
    partition_components: Sequence[bytes],
    *,
    partition: str,
    frame_kind: str,
) -> SupportResult:
    require(partition in EVALUATION_PARTITIONS, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(frame_kind == "PRIMARY", ModelFailureCode.STOP_CONTRACT_BINDING)
    components = _frame_components(
        rows,
        partition_components,
        frame_kind=frame_kind,
    )
    use_scope = f"{partition}_{frame_kind}_PREOUTCOME_SUPPORT"
    stamp = verify_official_partition_binding(
        partition_binding,
        components,
        expected_partition=partition,
        use_scope=use_scope,
    )
    frame_stamp = verify_official_frame_binding(
        frame_binding,
        [row.episode_bytes for row in rows],
        frame_kind=frame_kind,
        partition_stamp=stamp,
        use_scope=use_scope,
    )
    action_result = _committed_action(
        registry,
        method_id,
        expected_registry_sha256,
        expected_action_result_sha256,
        frame_stamp,
    )
    return _preoutcome_support(
        rows,
        action_result.actions,
        expected_components=len(components),
    )


def _preoutcome_support_synthetic(
    rows: Sequence[PrivateEpisode | PreActionEpisode],
    action_result: PrivateActionResult,
    partition_binding: object,
    frame_binding: object,
    *,
    partition: str,
    frame_kind: str,
    minimum_activated_components: int,
    minimum_activation_fraction: float,
    required_groups: int,
    required_batches: int,
    required_cells: int,
) -> SupportResult:
    require(frame_kind == "PRIMARY", ModelFailureCode.STOP_CONTRACT_BINDING)
    components = tuple(sorted({row.component_bytes for row in rows}))
    stamp = _verify_synthetic_partition_binding(
        partition_binding,
        components,
        expected_partition=partition,
        expected_count=len(components),
    )
    frame_stamp = _verify_synthetic_frame_binding(
        frame_binding,
        [row.episode_bytes for row in rows],
        frame_kind=frame_kind,
        partition_stamp=stamp,
    )
    _validate_action_result(action_result, frame_stamp)
    return _preoutcome_support(
        rows,
        action_result.actions,
        expected_components=len(components),
        minimum_activated_components=minimum_activated_components,
        minimum_activation_fraction=minimum_activation_fraction,
        required_groups=required_groups,
        required_batches=required_batches,
        required_cells=required_cells,
    )


def _preoutcome_support_committed_synthetic(
    rows: Sequence[PrivateEpisode | PreActionEpisode],
    registry: PreOutcomeActionRegistry,
    method_id: str,
    expected_registry_sha256: str,
    expected_action_result_sha256: str,
    partition_binding: object,
    frame_binding: object,
    *,
    partition: str,
    frame_kind: str,
    partition_components: Sequence[bytes],
    minimum_activated_components: int,
    minimum_activation_fraction: float,
    required_groups: int,
    required_batches: int,
    required_cells: int,
) -> SupportResult:
    require(frame_kind == "PRIMARY", ModelFailureCode.STOP_CONTRACT_BINDING)
    components = _frame_components(
        rows,
        partition_components,
        frame_kind=frame_kind,
    )
    stamp = _verify_synthetic_partition_binding(
        partition_binding,
        components,
        expected_partition=partition,
        expected_count=len(components),
    )
    frame_stamp = _verify_synthetic_frame_binding(
        frame_binding,
        [row.episode_bytes for row in rows],
        frame_kind=frame_kind,
        partition_stamp=stamp,
    )
    action_result = _committed_action(
        registry,
        method_id,
        expected_registry_sha256,
        expected_action_result_sha256,
        frame_stamp,
    )
    return _preoutcome_support(
        rows,
        action_result.actions,
        expected_components=len(components),
        minimum_activated_components=minimum_activated_components,
        minimum_activation_fraction=minimum_activation_fraction,
        required_groups=required_groups,
        required_batches=required_batches,
        required_cells=required_cells,
    )
