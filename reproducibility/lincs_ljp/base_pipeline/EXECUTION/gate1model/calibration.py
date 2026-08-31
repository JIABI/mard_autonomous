"""Nested component-disjoint acquisition calibration and threshold freeze."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from .authority import (
    FrameStamp,
    PartitionStamp,
    _verify_synthetic_frame_binding,
    _verify_synthetic_partition_binding,
    derive_component_subset_stamp,
    verify_official_frame_binding,
    verify_official_partition_binding,
)
from .constants import THRESHOLDS
from .errors import ModelContractError, ModelFailureCode, closed_entry, require
from .features import design_acquisition
from .modeling import (
    _fit_cv,
    _predict_outcomes_bound,
    _predict_raw,
    _row_contract,
    assign_component_folds,
    development_target,
)
from .private_types import (
    BoundRuntime,
    CalibrationNoRuleResult,
    CalibrationResult,
    FeatureManifest,
    OutcomeModelPair,
    PreActionEpisode,
    PrivateEpisode,
    _make_calibration_result,
    _make_calibration_no_rule_result,
    _make_private_fit,
)
from .statistics import COST, kl_upper_confidence
from .support import _preoutcome_support


def _preaction(rows: Sequence[PrivateEpisode], px: Mapping[bytes, float]) -> list[PreActionEpisode]:
    require(set(px) == {row.episode_bytes for row in rows}, ModelFailureCode.STOP_CONTRACT_BINDING)
    return [
        PreActionEpisode(
            row.episode_bytes,
            row.component_bytes,
            row.batch,
            row.cell,
            row.dose_um,
            row.x,
            float(px[row.episode_bytes]),
        )
        for row in rows
    ]


def _gain_target(
    runtime: BoundRuntime,
    rows: Sequence[PrivateEpisode],
    px: Mapping[bytes, float],
    pxz: Mapping[bytes, float],
) -> object:
    m = development_target(runtime, rows)
    values = []
    for index, row in enumerate(rows):
        p_x = float(px[row.episode_bytes])
        p_xz = float(pxz[row.episode_bytes])
        values.append(abs(float(m[index]) - p_x) - abs(float(m[index]) - p_xz) - COST)
    target = runtime.numpy.asarray(values, dtype=runtime.numpy.float64)
    require(runtime.numpy.isfinite(target).all() and (target >= -2.02).all() and (target <= 1.98).all(), ModelFailureCode.STOP_NUMERICAL_CONTRACT)
    return target


def _candidate_metrics(
    rows: Sequence[PrivateEpisode],
    scores: Mapping[bytes, float],
    gain_target: Mapping[bytes, float],
    threshold: float,
    *,
    expected_components: int,
    minimum_activated_components: int,
    minimum_activation_fraction: float,
    required_groups: int,
    required_batches: int,
    required_cells: int,
) -> dict[str, float | int | bool]:
    actions = {episode: score >= threshold for episode, score in scores.items()}
    support = _preoutcome_support(
        rows,
        actions,
        expected_components=expected_components,
        minimum_activated_components=minimum_activated_components,
        minimum_activation_fraction=minimum_activation_fraction,
        required_groups=required_groups,
        required_batches=required_batches,
        required_cells=required_cells,
    )
    components = sorted({row.component_bytes for row in rows})
    grouped = {component: [row for row in rows if row.component_bytes == component] for component in components}
    q_values: list[float] = []
    component_values: list[float] = []
    total = 0
    for component in components:
        selected = [row for row in grouped[component] if actions[row.episode_bytes]]
        total += len(selected)
        if selected:
            q_values.append(sum(int(gain_target[row.episode_bytes] <= 0.0) for row in selected) / len(selected))
        component_values.append(math.fsum(gain_target[row.episode_bytes] for row in selected) / len(grouped[component]))
    fdp_mean = 1.0 if not q_values else math.fsum(q_values) / len(q_values)
    fdp_ucb = 1.0 if not q_values else kl_upper_confidence(fdp_mean, len(q_values))
    value = math.fsum(component_values) / expected_components
    activated_component_pass = support.activated_components >= minimum_activated_components
    activation_fraction_pass = support.component_equal_activation_fraction > minimum_activation_fraction
    distribution_pass = (
        support.covered_groups >= required_groups
        and support.covered_batches == required_batches
        and support.covered_cells == required_cells
        and support.max_group_action_fraction <= 0.50
    )
    fdp_pass = fdp_ucb <= 0.35
    value_pass = value > 0.0
    eligible = (
        activated_component_pass
        and activation_fraction_pass
        and distribution_pass
        and fdp_pass
        and value_pass
    )
    return {
        "threshold": threshold,
        "eligible": eligible,
        "value": value,
        "fdp": fdp_mean,
        "fdp_ucb": fdp_ucb,
        "acquisitions": total,
        "activated_components": support.activated_components,
        "activation_fraction": support.component_equal_activation_fraction,
        "activated_component_pass": activated_component_pass,
        "activation_fraction_pass": activation_fraction_pass,
        "distribution_pass": distribution_pass,
        "fdp_pass": fdp_pass,
        "value_pass": value_pass,
    }


def _screen_summary(
    candidates: Sequence[Mapping[str, float | int | bool]],
) -> dict[str, bool]:
    require(len(candidates) == len(THRESHOLDS), ModelFailureCode.STOP_CONTRACT_BINDING)
    return {
        "candidate_set_evaluated": True,
        "any_candidate_passed_activated_component_screen": any(
            row["activated_component_pass"] is True for row in candidates
        ),
        "any_candidate_passed_activation_fraction_screen": any(
            row["activation_fraction_pass"] is True for row in candidates
        ),
        "any_candidate_passed_fdp_screen": any(
            row["fdp_pass"] is True for row in candidates
        ),
        "any_candidate_passed_value_screen": any(
            row["value_pass"] is True for row in candidates
        ),
        "any_candidate_passed_action_distribution_screen": any(
            row["distribution_pass"] is True for row in candidates
        ),
        "any_candidate_passed_all_screens": any(
            row["eligible"] is True for row in candidates
        ),
    }


def _choose_candidate(candidates: Sequence[Mapping[str, float | int | bool]]) -> tuple[int, Mapping[str, float | int | bool]]:
    eligible = [(index, row) for index, row in enumerate(candidates) if row["eligible"] is True]
    if not eligible:
        raise ModelContractError(ModelFailureCode.STOP_CALIBRATION_NO_RULE) from None
    best_index, best = eligible[0]
    for index, row in eligible[1:]:
        value_delta = float(row["value"]) - float(best["value"])
        if value_delta > 1e-12:
            best_index, best = index, row
            continue
        if abs(value_delta) > 1e-12:
            continue
        fdp_delta = float(row["fdp"]) - float(best["fdp"])
        if fdp_delta < -1e-12:
            best_index, best = index, row
            continue
        if abs(fdp_delta) > 1e-12:
            continue
        if int(row["acquisitions"]) < int(best["acquisitions"]):
            best_index, best = index, row
            continue
        if int(row["acquisitions"]) == int(best["acquisitions"]) and float(row["threshold"]) > float(best["threshold"]):
            best_index, best = index, row
    return best_index, best


def _calibrate_acquisition_bound(
    runtime: BoundRuntime,
    rows: Sequence[PrivateEpisode],
    outcome_models: OutcomeModelPair,
    manifest: FeatureManifest,
    *,
    stamp: PartitionStamp,
    frame_stamp: FrameStamp,
    outer_folds: int,
    inner_folds: int,
    minimum_activated_components: int,
    minimum_activation_fraction: float,
    required_groups: int,
    required_batches: int,
    required_cells: int,
) -> CalibrationResult | CalibrationNoRuleResult:
    components = _row_contract(rows)
    require(
        stamp.partition == "CALIBRATION"
        and len(components) == stamp.component_count
        and frame_stamp.frame_kind == "PRIMARY"
        and frame_stamp.partition_stamp == stamp
        and frame_stamp.record_count == len(rows),
        ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
    )
    require(
        outcome_models.px.training_components == outcome_models.pxz.training_components
        and outcome_models.px.training_stamp == outcome_models.pxz.training_stamp
        and outcome_models.px.training_stamp.universe_sha256 == stamp.universe_sha256
        and not set(components).intersection(outcome_models.px.training_components),
        ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
    )
    development_target(runtime, rows)
    px, pxz = _predict_outcomes_bound(runtime, outcome_models, rows, manifest, stamp)
    preaction = _preaction(rows, px)
    target = _gain_target(runtime, rows, px, pxz)
    target_by_episode = {row.episode_bytes: float(target[index]) for index, row in enumerate(rows)}
    design = design_acquisition(runtime.numpy, preaction, manifest)
    outer = assign_component_folds(components, purpose="ACQUISITION_CAL_OUTER", folds=outer_folds)
    nested_scores: dict[bytes, float] = {}
    for fold in range(outer_folds):
        held_components = {component for component, assigned in outer.items() if assigned == fold}
        train_index = [index for index, row in enumerate(rows) if row.component_bytes not in held_components]
        held_index = [index for index, row in enumerate(rows) if row.component_bytes in held_components]
        require(train_index and held_index, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
        train_rows = [rows[index] for index in train_index]
        held_rows = [rows[index] for index in held_index]
        train_stamp = derive_component_subset_stamp(
            stamp,
            tuple(sorted({row.component_bytes for row in train_rows})),
        )
        fit = _fit_cv(
            runtime,
            train_rows,
            target[train_index],
            design[train_index, :],
            columns=manifest.acquisition_columns,
            numeric_mask=manifest.acquisition_numeric_mask,
            category_blocks=manifest.category_blocks_acquisition,
            purpose="ACQUISITION_CAL_INNER",
            folds=inner_folds,
            model_id=f"ACQUISITION_OUTER_{fold}",
            prediction_clip=(-2.02, 1.98),
            training_stamp=train_stamp,
            training_frame_stamp=frame_stamp,
            outer_fold_index=fold,
        )
        fit = _make_private_fit(
            fit.model_id,
            fit.ridge_lambda,
            fit.fitted,
            manifest.sha256,
            fit.training_components,
            train_stamp,
            frame_stamp,
        )
        held_preaction = [preaction[index] for index in held_index]
        predictions = _predict_raw(
            runtime,
            fit,
            held_rows,
            design_acquisition(runtime.numpy, held_preaction, manifest),
            manifest.acquisition_columns,
            manifest.category_blocks_acquisition,
        )
        require(not set(predictions).intersection(nested_scores), ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
        nested_scores.update(predictions)
    require(set(nested_scores) == {row.episode_bytes for row in rows}, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    candidates = tuple(
        _candidate_metrics(
            rows,
            nested_scores,
            target_by_episode,
            threshold,
            expected_components=stamp.component_count,
            minimum_activated_components=minimum_activated_components,
            minimum_activation_fraction=minimum_activation_fraction,
            required_groups=required_groups,
            required_batches=required_batches,
            required_cells=required_cells,
        )
        for threshold in THRESHOLDS
    )
    summary = _screen_summary(candidates)
    if summary["any_candidate_passed_all_screens"] is False:
        return _make_calibration_no_rule_result(
            nested_scores,
            tuple(candidates),
            summary,
            stamp,
            frame_stamp,
            outcome_models,
            manifest.sha256,
            runtime.environment_sha256,
        )
    selected_index, selected = _choose_candidate(candidates)
    full_fit = _fit_cv(
        runtime,
        rows,
        target,
        design,
        columns=manifest.acquisition_columns,
        numeric_mask=manifest.acquisition_numeric_mask,
        category_blocks=manifest.category_blocks_acquisition,
        purpose="ACQUISITION_CAL_FULL",
        folds=outer_folds,
        model_id="ACQUISITION_FULL",
        prediction_clip=(-2.02, 1.98),
        training_stamp=stamp,
        training_frame_stamp=frame_stamp,
    )
    acquisition = _make_private_fit(
        full_fit.model_id,
        full_fit.ridge_lambda,
        full_fit.fitted,
        manifest.sha256,
        full_fit.training_components,
        stamp,
        frame_stamp,
    )
    return _make_calibration_result(
        acquisition,
        float(selected["threshold"]),
        selected_index,
        nested_scores,
        tuple(candidates),
        stamp,
        frame_stamp,
        outcome_models,
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def calibrate_acquisition(
    runtime: BoundRuntime,
    rows: Sequence[PrivateEpisode],
    outcome_models: OutcomeModelPair,
    manifest: FeatureManifest,
    partition_binding: object,
    frame_binding: object,
) -> CalibrationResult | CalibrationNoRuleResult:
    components = _row_contract(rows)
    stamp = verify_official_partition_binding(
        partition_binding,
        components,
        expected_partition="CALIBRATION",
        use_scope="CALIBRATION_PRIMARY_FIT",
    )
    frame_stamp = verify_official_frame_binding(
        frame_binding,
        [row.episode_bytes for row in rows],
        frame_kind="PRIMARY",
        partition_stamp=stamp,
        use_scope="CALIBRATION_PRIMARY_FIT",
    )
    return _calibrate_acquisition_bound(
        runtime,
        rows,
        outcome_models,
        manifest,
        stamp=stamp,
        frame_stamp=frame_stamp,
        outer_folds=7,
        inner_folds=6,
        minimum_activated_components=14,
        minimum_activation_fraction=0.5395375244676814,
        required_groups=8,
        required_batches=2,
        required_cells=6,
    )


def _calibrate_acquisition_synthetic(
    runtime: BoundRuntime,
    rows: Sequence[PrivateEpisode],
    outcome_models: OutcomeModelPair,
    manifest: FeatureManifest,
    partition_binding: object,
    frame_binding: object,
    *,
    outer_folds: int,
    inner_folds: int,
    minimum_activated_components: int,
    minimum_activation_fraction: float,
    required_groups: int,
    required_batches: int,
    required_cells: int,
) -> CalibrationResult | CalibrationNoRuleResult:
    components = _row_contract(rows)
    stamp = _verify_synthetic_partition_binding(
        partition_binding,
        components,
        expected_partition="CALIBRATION",
        expected_count=len(components),
    )
    frame_stamp = _verify_synthetic_frame_binding(
        frame_binding,
        [row.episode_bytes for row in rows],
        frame_kind="PRIMARY",
        partition_stamp=stamp,
    )
    return _calibrate_acquisition_bound(
        runtime,
        rows,
        outcome_models,
        manifest,
        stamp=stamp,
        frame_stamp=frame_stamp,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        minimum_activated_components=minimum_activated_components,
        minimum_activation_fraction=minimum_activation_fraction,
        required_groups=required_groups,
        required_batches=required_batches,
        required_cells=required_cells,
    )
