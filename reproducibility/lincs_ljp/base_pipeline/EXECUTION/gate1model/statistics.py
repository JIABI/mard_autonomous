"""Frozen component-equal FDP, value and influence calculations."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from .authority import (
    EVALUATION_PARTITIONS,
    FrameStamp,
    _verify_synthetic_frame_binding,
    _verify_synthetic_partition_binding,
    verify_official_frame_binding,
    verify_official_partition_binding,
)
from .errors import ModelFailureCode, closed_entry, require
from .features import validate_episode_row_identity
from .policy import _validate_action_result
from .private_types import (
    _OUTCOME_PREDICTION_SEAL,
    EpisodeContribution,
    PrivateActionResult,
    PrivateEpisode,
    PrivateEvaluation,
    PrivateOutcomePredictions,
    PreOutcomeActionRegistry,
    _make_private_evaluation,
    _validate_preoutcome_registry,
)


ALPHA = 0.05
FDP_TAU = 0.35
COST = 0.02
VALUE_WIDTH = 4.0


@closed_entry(ModelFailureCode.STOP_NUMERICAL_CONTRACT)
def bernoulli_kl(p: float, q: float) -> float:
    require(0.0 <= p <= 1.0 and 0.0 < q < 1.0, ModelFailureCode.STOP_NUMERICAL_CONTRACT)
    if p == 0.0:
        return -math.log1p(-q)
    if p == 1.0:
        return -math.log(q)
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


@closed_entry(ModelFailureCode.STOP_NUMERICAL_CONTRACT)
def kl_upper_confidence(observed_mean: float, components: int, alpha: float = ALPHA) -> float:
    require(0.0 <= observed_mean <= 1.0 and components >= 1 and 0.0 < alpha < 1.0, ModelFailureCode.STOP_NUMERICAL_CONTRACT)
    if observed_mean == 1.0:
        return 1.0
    target = math.log(1.0 / alpha)
    lo = observed_mean
    hi = 1.0 - 1e-15
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if components * bernoulli_kl(observed_mean, mid) <= target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


@closed_entry(ModelFailureCode.STOP_NUMERICAL_CONTRACT)
def hoeffding_value_lcb(mean: float, components: int, alpha: float = ALPHA) -> float:
    require(math.isfinite(mean) and components >= 1 and 0.0 < alpha < 1.0, ModelFailureCode.STOP_NUMERICAL_CONTRACT)
    half_width = VALUE_WIDTH * math.sqrt(math.log(1.0 / alpha) / (2.0 * components))
    return mean - half_width


def _all_finite_vector(values: object) -> bool:
    try:
        flattened = values.ravel() if hasattr(values, "ravel") else values
        return all(math.isfinite(float(value)) for value in flattened)
    except (TypeError, ValueError, OverflowError):
        return False


def _aggregate(
    contributions: Sequence[EpisodeContribution],
    *,
    expected_components: int,
    technical: bool,
    frame_stamp: FrameStamp,
    registry_sha256: str | None = None,
    method_id: str | None = None,
    action_result_sha256: str | None = None,
    prediction_artifact_sha256: str | None = None,
    calibration_rule_sha256: str | None = None,
    model_pair_sha256: str | None = None,
) -> PrivateEvaluation:
    require(
        len(contributions) == len({row.episode_bytes for row in contributions})
        and frame_stamp.record_count <= len(contributions),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    components = sorted({row.component_bytes for row in contributions})
    require(len(components) == expected_components, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    counts = {component: 0 for component in components}
    selected = {component: 0 for component in components}
    false = {component: 0 for component in components}
    values = {component: 0.0 for component in components}
    activation_fractions: list[float] = []
    for row in contributions:
        counts[row.component_bytes] += 1
        selected[row.component_bytes] += int(row.action)
        false[row.component_bytes] += row.false_indicator
        values[row.component_bytes] += row.net_value
    require(all(count > 0 for count in counts.values()), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    activated_components = sum(int(selected[component] > 0) for component in components)
    activation_fractions = [selected[component] / counts[component] for component in components]
    component_values = {component: values[component] / counts[component] for component in components}
    component_false = {
        component: false[component] / selected[component]
        for component in components
        if selected[component] > 0
    }
    fdp_mean = 1.0 if not component_false else math.fsum(component_false.values()) / len(component_false)
    fdp_ucb = 1.0 if not component_false else kl_upper_confidence(fdp_mean, len(component_false))
    value_mean = math.fsum(component_values.values()) / expected_components
    value_lcb = hoeffding_value_lcb(value_mean, expected_components)

    technical_pass: bool | None = None
    min_fraction: float | None = None
    max_fraction: float | None = None
    zero_denominator: bool | None = None
    zero_remaining_component: bool | None = None
    leave_one_out: dict[tuple[bytes, bytes], float] = {}
    if technical:
        technical_pass = True
        zero_denominator = False
        zero_remaining_component = False
        batches = sorted({row.batch for row in contributions})
        cells = sorted({row.cell for row in contributions})
        groups = [(batch, cell) for batch in batches for cell in cells]
        technical_pass = len(batches) == 2 and len(cells) == 6 and len(groups) == 12
        group_contribution = {group: 0.0 for group in groups}
        for group in groups:
            by_component = {component: 0.0 for component in components}
            for row in contributions:
                if (row.batch, row.cell) == group:
                    by_component[row.component_bytes] += row.net_value
            group_contribution[group] = math.fsum(by_component[component] / counts[component] for component in components) / expected_components
        denominator = math.fsum(abs(value) for value in group_contribution.values())
        if denominator <= 0.0:
            technical_pass = False
            zero_denominator = True
            # Fixed conservative internal representation for route calculation;
            # the outward projector emits null for this undefined diagnostic.
            min_fraction = 1.0
            max_fraction = 1.0
        else:
            fractions = tuple(abs(value) / denominator for value in group_contribution.values())
            min_fraction = min(fractions)
            max_fraction = max(fractions)
            technical_pass = technical_pass and max_fraction <= 0.50
        for group in groups:
            remaining_counts = {component: 0 for component in components}
            remaining_values = {component: 0.0 for component in components}
            for row in contributions:
                if (row.batch, row.cell) != group:
                    remaining_counts[row.component_bytes] += 1
                    remaining_values[row.component_bytes] += row.net_value
            if any(value == 0 for value in remaining_counts.values()):
                technical_pass = False
                zero_remaining_component = True
                # Least-favourable finite value allowed by the frozen outcome
                # range.  The explicit flag remains the controlling diagnosis.
                leave_one_out[group] = -2.02
            else:
                estimate = math.fsum(
                    remaining_values[component] / remaining_counts[component]
                    for component in components
                ) / expected_components
                leave_one_out[group] = estimate
                technical_pass = technical_pass and estimate > 0.0
    return _make_private_evaluation(
        contributions=tuple(contributions),
        component_episode_counts=counts,
        component_selected_counts=selected,
        component_false_ratios=component_false,
        component_values=component_values,
        activated_components=activated_components,
        component_equal_activation_fraction=math.fsum(activation_fractions) / expected_components,
        fdp_mean=fdp_mean,
        fdp_ucb=fdp_ucb,
        value_mean=value_mean,
        value_lcb=value_lcb,
        technical_assessed=technical,
        technical_pass=technical_pass,
        min_abs_contribution_fraction=min_fraction,
        max_abs_contribution_fraction=max_fraction,
        zero_absolute_contribution_denominator=zero_denominator,
        zero_remaining_episode_component=zero_remaining_component,
        frame_stamp=frame_stamp,
        leave_one_group_out=leave_one_out,
        registry_sha256=registry_sha256,
        method_id=method_id,
        action_result_sha256=action_result_sha256,
        prediction_artifact_sha256=prediction_artifact_sha256,
        calibration_rule_sha256=calibration_rule_sha256,
        model_pair_sha256=model_pair_sha256,
    )


def _evaluate_partition_bound(
    rows: Sequence[PrivateEpisode],
    action_result: PrivateActionResult,
    px: Mapping[bytes, float],
    pxz: Mapping[bytes, float],
    *,
    frame_stamp: FrameStamp,
    registry_sha256: str | None = None,
    method_id: str | None = None,
    prediction_artifact_sha256: str | None = None,
    calibration_rule_sha256: str | None = None,
    model_pair_sha256: str | None = None,
) -> PrivateEvaluation:
    _validate_action_result(action_result, frame_stamp)
    actions = action_result.actions
    episodes = {row.episode_bytes for row in rows}
    require(
        len(rows) == len(episodes)
        and set(actions) == episodes
        and set(px) == episodes
        and set(pxz) == episodes,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    components = tuple(sorted({row.component_bytes for row in rows}))
    require(
        len(components) == frame_stamp.partition_stamp.component_count
        and frame_stamp.frame_kind == "PRIMARY"
        and frame_stamp.record_count == len(rows),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    contributions: list[EpisodeContribution] = []
    for row in rows:
        validate_episode_row_identity(row)
        action = actions[row.episode_bytes]
        require(type(action) is bool, ModelFailureCode.STOP_CONTRACT_BINDING)
        if not action:
            contributions.append(EpisodeContribution(row.episode_bytes, row.component_bytes, row.batch, row.cell, False, False, 0, None, 0.0))
            continue
        p_x = px.get(row.episode_bytes)
        p_xz = pxz.get(row.episode_bytes)
        evaluable = (
            row.structurally_evaluable
            and row.z is not None
            and row.m_raw is not None
            and p_x is not None
            and p_xz is not None
            and _all_finite_vector(row.x)
            and _all_finite_vector(row.z)
            and all(math.isfinite(float(value)) for value in (row.m_raw, p_x, p_xz))
        )
        if not evaluable:
            contributions.append(EpisodeContribution(row.episode_bytes, row.component_bytes, row.batch, row.cell, True, False, 1, -2.0, -2.02))
            continue
        m_star = min(1.0, max(-1.0, float(row.m_raw)))
        p_x_value = min(1.0, max(-1.0, float(p_x)))
        p_xz_value = min(1.0, max(-1.0, float(p_xz)))
        gain = abs(m_star - p_x_value) - abs(m_star - p_xz_value)
        require(math.isfinite(gain) and -2.0 <= gain <= 2.0, ModelFailureCode.STOP_NUMERICAL_CONTRACT)
        contributions.append(
            EpisodeContribution(
                row.episode_bytes,
                row.component_bytes,
                row.batch,
                row.cell,
                True,
                True,
                int(gain <= COST),
                gain,
                gain - COST,
            )
        )
    return _aggregate(
        contributions,
        expected_components=frame_stamp.partition_stamp.component_count,
        technical=True,
        frame_stamp=frame_stamp,
        registry_sha256=registry_sha256,
        method_id=method_id,
        action_result_sha256=(action_result.action_result_sha256 if registry_sha256 is not None else None),
        prediction_artifact_sha256=prediction_artifact_sha256,
        calibration_rule_sha256=calibration_rule_sha256,
        model_pair_sha256=model_pair_sha256,
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def evaluate_partition(
    rows: Sequence[PrivateEpisode],
    registry: PreOutcomeActionRegistry,
    method_id: str,
    expected_registry_sha256: str,
    expected_action_result_sha256: str,
    predictions: PrivateOutcomePredictions,
    partition_binding: object,
    frame_binding: object,
    *,
    partition: str,
) -> PrivateEvaluation:
    require(partition in EVALUATION_PARTITIONS, ModelFailureCode.STOP_CONTRACT_BINDING)
    use_scope = f"{partition}_PRIMARY_EVALUATION"
    components = tuple(sorted({row.component_bytes for row in rows}))
    stamp = verify_official_partition_binding(
        partition_binding,
        components,
        expected_partition=partition,
        use_scope=use_scope,
    )
    frame_stamp = verify_official_frame_binding(
        frame_binding,
        [row.episode_bytes for row in rows],
        frame_kind="PRIMARY",
        partition_stamp=stamp,
        use_scope=use_scope,
    )
    _validate_preoutcome_registry(registry)
    require(
        type(predictions) is PrivateOutcomePredictions
        and predictions._seal is _OUTCOME_PREDICTION_SEAL
        and predictions.frame_stamp == frame_stamp
        and predictions.episode_bytes == tuple(sorted(row.episode_bytes for row in rows)),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    predictions.__post_init__()
    require(
        type(method_id) is str
        and method_id in registry.records
        and registry.registry_sha256 == expected_registry_sha256
        and registry.frame_stamp == frame_stamp
        and registry.model_pair_sha256 == predictions.model_pair_sha256
        and registry.records[method_id].action.action_result_sha256 == expected_action_result_sha256,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    action_result = registry.records[method_id].action
    return _evaluate_partition_bound(
        rows,
        action_result,
        predictions.px,
        predictions.pxz,
        frame_stamp=frame_stamp,
        registry_sha256=registry.registry_sha256,
        method_id=method_id,
        prediction_artifact_sha256=predictions.prediction_artifact_sha256,
        calibration_rule_sha256=registry.calibration_rule_sha256,
        model_pair_sha256=registry.model_pair_sha256,
    )


def _evaluate_committed_partition_synthetic(
    rows: Sequence[PrivateEpisode],
    registry: PreOutcomeActionRegistry,
    method_id: str,
    expected_registry_sha256: str,
    expected_action_result_sha256: str,
    predictions: PrivateOutcomePredictions,
    partition_binding: object,
    frame_binding: object,
    *,
    partition: str,
) -> PrivateEvaluation:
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
        frame_kind="PRIMARY",
        partition_stamp=stamp,
    )
    _validate_preoutcome_registry(registry)
    predictions.__post_init__()
    require(
        method_id in registry.records
        and registry.registry_sha256 == expected_registry_sha256
        and registry.frame_stamp == frame_stamp == predictions.frame_stamp
        and registry.model_pair_sha256 == predictions.model_pair_sha256
        and registry.records[method_id].action.action_result_sha256 == expected_action_result_sha256
        and predictions.episode_bytes == tuple(sorted(row.episode_bytes for row in rows)),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    action = registry.records[method_id].action
    return _evaluate_partition_bound(
        rows,
        action,
        predictions.px,
        predictions.pxz,
        frame_stamp=frame_stamp,
        registry_sha256=registry.registry_sha256,
        method_id=method_id,
        prediction_artifact_sha256=predictions.prediction_artifact_sha256,
        calibration_rule_sha256=registry.calibration_rule_sha256,
        model_pair_sha256=registry.model_pair_sha256,
    )


def _evaluate_partition_synthetic(
    rows: Sequence[PrivateEpisode],
    action_result: PrivateActionResult,
    px: Mapping[bytes, float],
    pxz: Mapping[bytes, float],
    partition_binding: object,
    frame_binding: object,
    *,
    partition: str,
) -> PrivateEvaluation:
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
        frame_kind="PRIMARY",
        partition_stamp=stamp,
    )
    return _evaluate_partition_bound(rows, action_result, px, pxz, frame_stamp=frame_stamp)
