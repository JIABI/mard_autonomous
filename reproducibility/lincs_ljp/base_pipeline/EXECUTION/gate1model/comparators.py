"""Complete fixed descriptive comparator training and pre-outcome registry."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .authority import (
    FrameStamp,
    PartitionStamp,
    _verify_synthetic_frame_binding,
    _verify_synthetic_partition_binding,
    component_set_sha256,
    derive_component_subset_stamp,
    verify_official_frame_binding,
    verify_official_partition_binding,
)
from .errors import ModelFailureCode, closed_entry, require
from .features import design_acquisition, validate_episode_row_identity
from .modeling import (
    _fit_cv,
    _predict_outcomes_bound,
    _predict_raw,
    _row_contract,
    assign_component_folds,
    development_target,
)
from .policy import (
    _generate_x_only_action_map_bound,
    _serialize_action_map_bound,
    _threshold_actions,
    _validate_action_result,
)
from .private_types import (
    _ACTION_REGISTRY_SEAL,
    ActionManifest,
    BoundRuntime,
    CalibrationResult,
    ComparatorModelBundle,
    FeatureManifest,
    OutcomeModelPair,
    PreActionEpisode,
    PreOutcomeActionRegistry,
    PrivateActionResult,
    PrivateEpisode,
    PrivateXOnlyPredictions,
    RegisteredAction,
    _make_action_provenance,
    _make_action_result,
    _make_comparator_model_bundle,
    _make_private_fit,
    _validate_preoutcome_registry,
)
from .statistics import COST


@dataclass(frozen=True, slots=True)
class ComparatorDescription:
    method_id: str
    category: str
    inferential_status: str
    authorization: bool
    superiority_claim: bool


COMPARATOR_REGISTRY = (
    ComparatorDescription("UNGATED_ENB", "NATIVE_QUANTITATIVE", "NO_AUTHORIZATION", False, False),
    ComparatorDescription("RISK_ONLY_DESCRIPTIVE_SCAN", "DESCRIPTIVE_LEARNED_COMPARATOR", "NO_ERROR_CONTROL_NO_AUTHORIZATION_NO_SAFETY_CLAIM", False, False),
    ComparatorDescription("VALUE_ONLY_DESCRIPTIVE_SCAN", "DESCRIPTIVE_LEARNED_COMPARATOR", "NO_ERROR_CONTROL_NO_AUTHORIZATION_NO_VALUE_GUARANTEE", False, False),
    ComparatorDescription("SHARED_SCORE_NO_JOINT_AUTHORIZATION", "ROUTE_ONLY_AUTHORIZATION_ABLATION", "SAME_ACTION_AND_PERFORMANCE_AS_PRIMARY", False, False),
    ComparatorDescription("HASH_RANDOM_MATCHED_100", "BUDGET_MATCHED_DIAGNOSTIC", "DESCRIPTIVE_ONLY", False, False),
    ComparatorDescription("X_ERROR_RISK_MATCHED", "BUDGET_MATCHED_DIAGNOSTIC", "DESCRIPTIVE_ONLY", False, False),
    ComparatorDescription("METADATA_GAIN_MATCHED", "BUDGET_MATCHED_DIAGNOSTIC", "DESCRIPTIVE_ONLY", False, False),
    ComparatorDescription("X_NORM_NOVELTY_MATCHED", "BUDGET_MATCHED_DIAGNOSTIC", "DESCRIPTIVE_ONLY", False, False),
    ComparatorDescription("NEVER_Z", "NATIVE_QUANTITATIVE_RESOURCE_ANCHOR", "DESCRIPTIVE_ONLY", False, False),
    ComparatorDescription("ALWAYS_Z", "NATIVE_QUANTITATIVE_RESOURCE_ANCHOR", "DESCRIPTIVE_ONLY", False, False),
    ComparatorDescription("ORACLE_NET_GAIN_MATCHED", "DESCRIPTIVE_ORACLE_NOT_DEPLOYABLE", "DESCRIPTIVE_NOT_IMPLEMENTED", False, False),
    ComparatorDescription("EDDI_FULL_AFA", "STRUCTURAL_NOT_APPLICABLE", "NOT_APPLICABLE", False, False),
    ComparatorDescription("FULL_EVSI", "STRUCTURAL_NOT_APPLICABLE", "NOT_APPLICABLE", False, False),
    ComparatorDescription("SPIBB", "STRUCTURAL_NOT_APPLICABLE", "NOT_APPLICABLE", False, False),
    ComparatorDescription("CSPI_MT", "STRUCTURAL_NOT_APPLICABLE", "NOT_APPLICABLE", False, False),
)

# Identifier translation only.  These RETURN_CONTRACT field names do not
# upgrade the descriptive comparator records into authorization claims.
RETURN_CONTRACT_METHOD_ID_MAP = MappingProxyType(
    {
        "RISK_ONLY_DESCRIPTIVE_SCAN": "RISK_ONLY_LTT",
        "VALUE_ONLY_DESCRIPTIVE_SCAN": "VALUE_ONLY_SIMULTANEOUS_SAFE_IMPROVEMENT",
    }
)

_PRIMARY_REGISTRY_KEYS = (
    "CERTIFICATION/PRIMARY",
    "FINAL_LOCK/PRIMARY",
)

_PREOUTCOME_FIXED_IDS = frozenset(
    {
        "PRIMARY",
        "UNGATED_ENB",
        "RISK_ONLY_DESCRIPTIVE_SCAN",
        "VALUE_ONLY_DESCRIPTIVE_SCAN",
        "SHARED_SCORE_NO_JOINT_AUTHORIZATION",
        "X_ERROR_RISK_MATCHED",
        "METADATA_GAIN_MATCHED",
        "X_NORM_NOVELTY_MATCHED",
        "NEVER_Z",
        "ALWAYS_Z",
    }
)


def _canonical_json(value: Mapping[str, object]) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError):
        require(False, ModelFailureCode.STOP_CONTRACT_BINDING)


def _sha_json(value: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _episode_set_digest(episodes: Sequence[bytes]) -> str:
    ordered = tuple(sorted(episodes))
    require(len(ordered) == len(set(ordered)), ModelFailureCode.STOP_CONTRACT_BINDING)
    payload = bytearray(b"LINCS_LJP_COMPARATOR_OOF_EPISODE_SET_V1\x00")
    payload.extend(struct.pack(">I", len(ordered)))
    for episode in ordered:
        require(len(episode) <= 0xFFFFFFFF, ModelFailureCode.STOP_CONTRACT_BINDING)
        payload.extend(struct.pack(">I", len(episode)))
        payload.extend(episode)
    return hashlib.sha256(bytes(payload)).hexdigest()


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def fixed_action_comparators(
    scores: Mapping[bytes, float],
    primary_actions: Mapping[bytes, bool],
) -> dict[str, dict[bytes, bool]]:
    require(set(scores) == set(primary_actions), ModelFailureCode.STOP_CONTRACT_BINDING)
    require(all(type(value) is bool for value in primary_actions.values()), ModelFailureCode.STOP_CONTRACT_BINDING)
    return {
        "UNGATED_ENB": {episode: float(score) >= 0.0 for episode, score in scores.items()},
        "SHARED_SCORE_NO_JOINT_AUTHORIZATION": dict(primary_actions),
        "NEVER_Z": {episode: False for episode in scores},
        "ALWAYS_Z": {episode: True for episode in scores},
    }


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def risk_only_descriptive_threshold(candidates: Sequence[Mapping[str, float | int | bool]]) -> float | None:
    eligible = [row for row in candidates if row.get("distribution_pass") is True and float(row["fdp"]) <= 0.35]
    return None if not eligible else min(float(row["threshold"]) for row in eligible)


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def value_only_descriptive_threshold(
    candidates: Sequence[Mapping[str, float | int | bool]],
    *,
    complete_counterfactuals: bool,
) -> float | None:
    if not complete_counterfactuals:
        return None
    eligible = [row for row in candidates if row.get("distribution_pass") is True and float(row["value"]) > 0.0]
    if not eligible:
        return None
    best = eligible[0]
    for row in eligible[1:]:
        delta = float(row["value"]) - float(best["value"])
        if delta > 1e-12:
            best = row
        elif abs(delta) <= 1e-12 and int(row["acquisitions"]) < int(best["acquisitions"]):
            best = row
        elif (
            abs(delta) <= 1e-12
            and int(row["acquisitions"]) == int(best["acquisitions"])
            and float(row["threshold"]) > float(best["threshold"])
        ):
            best = row
    return float(best["threshold"])


def _strata(rows: Sequence[PrivateEpisode | PreActionEpisode]) -> dict[tuple[bytes, bytes, bytes], list[PrivateEpisode | PreActionEpisode]]:
    result: dict[tuple[bytes, bytes, bytes], list[PrivateEpisode | PreActionEpisode]] = {}
    seen: set[bytes] = set()
    for row in rows:
        validate_episode_row_identity(row)
        require(row.episode_bytes not in seen, ModelFailureCode.STOP_CONTRACT_BINDING)
        seen.add(row.episode_bytes)
        result.setdefault((row.component_bytes, row.batch, row.cell), []).append(row)
    require(bool(result), ModelFailureCode.STOP_CONTRACT_BINDING)
    return result


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def budget_match_actions(
    rows: Sequence[PrivateEpisode | PreActionEpisode],
    primary_actions: Mapping[bytes, bool],
    ranking_score: Mapping[bytes, float],
    *,
    baseline_id: str,
) -> dict[bytes, bool]:
    strata = _strata(rows)
    episodes = {row.episode_bytes for values in strata.values() for row in values}
    require(set(primary_actions) == episodes == set(ranking_score), ModelFailureCode.STOP_CONTRACT_BINDING)
    require(all(type(value) is bool for value in primary_actions.values()), ModelFailureCode.STOP_CONTRACT_BINDING)
    require(all(math.isfinite(float(value)) for value in ranking_score.values()), ModelFailureCode.STOP_NUMERICAL_CONTRACT)
    require(baseline_id in {"X_ERROR_RISK_MATCHED", "METADATA_GAIN_MATCHED", "X_NORM_NOVELTY_MATCHED"}, ModelFailureCode.STOP_CONTRACT_BINDING)
    key = f"LINCS_LJP_GATE1_BASELINE_TIE_V1_20260818|{baseline_id}".encode("utf-8")
    result = {episode: False for episode in episodes}
    for stratum_rows in strata.values():
        count = sum(int(primary_actions[row.episode_bytes]) for row in stratum_rows)
        ordered = sorted(
            stratum_rows,
            key=lambda row: (
                -float(ranking_score[row.episode_bytes]),
                hmac.new(key, row.episode_bytes, hashlib.sha256).digest(),
                row.episode_bytes,
            ),
        )
        for row in ordered[:count]:
            result[row.episode_bytes] = True
        require(
            sum(result[row.episode_bytes] for row in stratum_rows) == count,
            ModelFailureCode.STOP_NUMERICAL_CONTRACT,
        )
    return result


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def hash_random_matched_actions(
    rows: Sequence[PrivateEpisode | PreActionEpisode],
    primary_actions: Mapping[bytes, bool],
    replicate: int,
) -> dict[bytes, bool]:
    require(type(replicate) is int and 0 <= replicate <= 99, ModelFailureCode.STOP_CONTRACT_BINDING)
    strata = _strata(rows)
    episodes = {row.episode_bytes for values in strata.values() for row in values}
    require(set(primary_actions) == episodes and all(type(value) is bool for value in primary_actions.values()), ModelFailureCode.STOP_CONTRACT_BINDING)
    key = f"LINCS_LJP_GATE1_RANDOM_BASELINE_V1_20260818|{replicate:03d}".encode("utf-8")
    result = {episode: False for episode in episodes}
    for stratum_rows in strata.values():
        count = sum(int(primary_actions[row.episode_bytes]) for row in stratum_rows)
        ordered = sorted(
            stratum_rows,
            key=lambda row: (hmac.new(key, row.episode_bytes, hashlib.sha256).digest(), row.episode_bytes),
        )
        for row in ordered[:count]:
            result[row.episode_bytes] = True
        require(
            sum(result[row.episode_bytes] for row in stratum_rows) == count,
            ModelFailureCode.STOP_NUMERICAL_CONTRACT,
        )
    return result


def _metadata_design(runtime: BoundRuntime, rows: Sequence[PreActionEpisode], manifest: FeatureManifest) -> tuple[Any, tuple[bytes, ...], tuple[bool, ...], Mapping[str, tuple[bytes, ...]]]:
    full = design_acquisition(runtime.numpy, rows, manifest)
    offset = len(manifest.feature_ids)
    design = runtime.numpy.asarray(full[:, offset:], dtype=runtime.numpy.float64, order="C")
    columns = manifest.acquisition_columns[offset:]
    numeric = manifest.acquisition_numeric_mask[offset:]
    return design, columns, numeric, manifest.category_blocks_acquisition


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


def _nested_baseline_oof(
    runtime: BoundRuntime,
    rows: Sequence[PrivateEpisode],
    target: Any,
    design: Any,
    *,
    columns: Sequence[bytes],
    numeric_mask: Sequence[bool],
    category_blocks: Mapping[str, Sequence[bytes]],
    purpose_prefix: str,
    prediction_clip: tuple[float, float],
    stamp: PartitionStamp,
    frame_stamp: FrameStamp,
    outer_folds: int,
    inner_folds: int,
) -> Mapping[bytes, float]:
    components = _row_contract(rows)
    assignment = assign_component_folds(
        components,
        purpose=f"{purpose_prefix}_CAL_OUTER",
        folds=outer_folds,
    )
    result: dict[bytes, float] = {}
    for fold in range(outer_folds):
        held_components = {component for component, value in assignment.items() if value == fold}
        train_index = [index for index, row in enumerate(rows) if row.component_bytes not in held_components]
        held_index = [index for index, row in enumerate(rows) if row.component_bytes in held_components]
        require(train_index and held_index, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
        train_rows = [rows[index] for index in train_index]
        held_rows = [rows[index] for index in held_index]
        # The derived CV stamp binds this fit to the exact outer-training
        # component subset while retaining the authenticated CAL universe.
        fit = _fit_cv(
            runtime,
            train_rows,
            target[train_index],
            design[train_index, :],
            columns=columns,
            numeric_mask=numeric_mask,
            category_blocks=category_blocks,
            purpose=f"{purpose_prefix}_CAL_INNER",
            folds=inner_folds,
            model_id=f"{purpose_prefix}_OUTER_{fold}",
            prediction_clip=prediction_clip,
            training_stamp=derive_component_subset_stamp(
                stamp,
                tuple(sorted({row.component_bytes for row in train_rows})),
            ),
            training_frame_stamp=frame_stamp,
            outer_fold_index=fold,
        )
        require(not set(fit.training_components).intersection(held_components), ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
        predictions = _predict_raw(
            runtime,
            fit,
            held_rows,
            design[held_index, :],
            columns,
            category_blocks,
        )
        require(not set(predictions).intersection(result), ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
        result.update(predictions)
    require(set(result) == {row.episode_bytes for row in rows}, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    return MappingProxyType(result)


def _learn_x_norm(runtime: BoundRuntime, rows: Sequence[PrivateEpisode], manifest: FeatureManifest) -> tuple[Any, Any]:
    components = _row_contract(rows)
    grouped = {component: sorted((row for row in rows if row.component_bytes == component), key=lambda row: row.episode_bytes) for component in components}
    width = len(manifest.feature_ids)
    arrays = {row.episode_bytes: runtime.numpy.asarray(row.x, dtype=runtime.numpy.float64) for row in rows}
    require(all(value.shape == (width,) and runtime.numpy.isfinite(value).all() for value in arrays.values()), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    means = []
    for column in range(width):
        means.append(
            math.fsum(
                math.fsum(float(arrays[row.episode_bytes][column]) for row in grouped[component]) / len(grouped[component])
                for component in components
            )
            / len(components)
        )
    scales = []
    for column, mean in enumerate(means):
        variance = math.fsum(
            math.fsum((float(arrays[row.episode_bytes][column]) - mean) ** 2 for row in grouped[component]) / len(grouped[component])
            for component in components
        ) / len(components)
        require(math.isfinite(variance) and variance >= 0.0, ModelFailureCode.STOP_NUMERICAL_CONTRACT)
        scales.append(1.0 if variance == 0.0 else math.sqrt(variance))
    mean_array = runtime.numpy.asarray(means, dtype=runtime.numpy.float64)
    scale_array = runtime.numpy.asarray(scales, dtype=runtime.numpy.float64)
    mean_array.setflags(write=False)
    scale_array.setflags(write=False)
    return mean_array, scale_array


def _fit_comparator_models_bound(
    runtime: BoundRuntime,
    learn_rows: Sequence[PrivateEpisode],
    calibration_rows: Sequence[PrivateEpisode],
    outcome_models: OutcomeModelPair,
    manifest: FeatureManifest,
    *,
    learn_stamp: PartitionStamp,
    calibration_stamp: PartitionStamp,
    learn_frame_stamp: FrameStamp,
    calibration_frame_stamp: FrameStamp,
    outer_folds: int,
    inner_folds: int,
) -> ComparatorModelBundle:
    learn_components = _row_contract(learn_rows)
    calibration_components = _row_contract(calibration_rows)
    require(
        learn_stamp.partition == "LEARN"
        and calibration_stamp.partition == "CALIBRATION"
        and learn_stamp.universe_sha256 == calibration_stamp.universe_sha256
        and not set(learn_components).intersection(calibration_components)
        and outcome_models.px.training_stamp == learn_stamp == outcome_models.pxz.training_stamp
        and outcome_models.px.training_frame_stamp == learn_frame_stamp == outcome_models.pxz.training_frame_stamp
        and calibration_frame_stamp.partition_stamp == calibration_stamp,
        ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
    )
    px, pxz = _predict_outcomes_bound(runtime, outcome_models, calibration_rows, manifest, calibration_stamp)
    preaction = _preaction(calibration_rows, px)
    m = development_target(runtime, calibration_rows)
    x_error_values = []
    net_gain_values = []
    for index, row in enumerate(calibration_rows):
        x_error_values.append(abs(float(m[index]) - px[row.episode_bytes]))
        net_gain_values.append(abs(float(m[index]) - px[row.episode_bytes]) - abs(float(m[index]) - pxz[row.episode_bytes]) - COST)
    x_error_target = runtime.numpy.asarray(x_error_values, dtype=runtime.numpy.float64)
    gain_target = runtime.numpy.asarray(net_gain_values, dtype=runtime.numpy.float64)
    require(runtime.numpy.isfinite(x_error_target).all() and runtime.numpy.isfinite(gain_target).all(), ModelFailureCode.STOP_NUMERICAL_CONTRACT)
    x_error_design = design_acquisition(runtime.numpy, preaction, manifest)
    metadata_design, metadata_columns, metadata_numeric, metadata_categories = _metadata_design(runtime, preaction, manifest)
    x_error_oof = _nested_baseline_oof(
        runtime,
        calibration_rows,
        x_error_target,
        x_error_design,
        columns=manifest.acquisition_columns,
        numeric_mask=manifest.acquisition_numeric_mask,
        category_blocks=manifest.category_blocks_acquisition,
        purpose_prefix="BASELINE_X_ERROR",
        prediction_clip=(0.0, 2.0),
        stamp=calibration_stamp,
        frame_stamp=calibration_frame_stamp,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
    )
    metadata_oof = _nested_baseline_oof(
        runtime,
        calibration_rows,
        gain_target,
        metadata_design,
        columns=metadata_columns,
        numeric_mask=metadata_numeric,
        category_blocks=metadata_categories,
        purpose_prefix="BASELINE_METADATA_GAIN",
        prediction_clip=(-2.02, 1.98),
        stamp=calibration_stamp,
        frame_stamp=calibration_frame_stamp,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
    )
    x_error_fit = _fit_cv(
        runtime,
        calibration_rows,
        x_error_target,
        x_error_design,
        columns=manifest.acquisition_columns,
        numeric_mask=manifest.acquisition_numeric_mask,
        category_blocks=manifest.category_blocks_acquisition,
        purpose="BASELINE_X_ERROR_CAL_FULL",
        folds=outer_folds,
        model_id="BASELINE_X_ERROR_FULL",
        prediction_clip=(0.0, 2.0),
        training_stamp=calibration_stamp,
        training_frame_stamp=calibration_frame_stamp,
    )
    metadata_fit = _fit_cv(
        runtime,
        calibration_rows,
        gain_target,
        metadata_design,
        columns=metadata_columns,
        numeric_mask=metadata_numeric,
        category_blocks=metadata_categories,
        purpose="BASELINE_METADATA_GAIN_CAL_FULL",
        folds=outer_folds,
        model_id="BASELINE_METADATA_GAIN_FULL",
        prediction_clip=(-2.02, 1.98),
        training_stamp=calibration_stamp,
        training_frame_stamp=calibration_frame_stamp,
    )
    x_error_fit = _make_private_fit(
        x_error_fit.model_id,
        x_error_fit.ridge_lambda,
        x_error_fit.fitted,
        manifest.sha256,
        x_error_fit.training_components,
        calibration_stamp,
        calibration_frame_stamp,
    )
    metadata_fit = _make_private_fit(
        metadata_fit.model_id,
        metadata_fit.ridge_lambda,
        metadata_fit.fitted,
        manifest.sha256,
        metadata_fit.training_components,
        calibration_stamp,
        calibration_frame_stamp,
    )
    mean, scale = _learn_x_norm(runtime, learn_rows, manifest)
    rule_digest = _sha_json(
        {
            "complete_calibration_counterfactuals": True,
            "metadata_gain_artifact_sha256": metadata_fit.fit_artifact_sha256,
            "metadata_gain_oof_episode_set_sha256": _episode_set_digest(tuple(metadata_oof)),
            "calibration_frame_sha256": calibration_frame_stamp.frame_sha256,
            "learn_frame_sha256": learn_frame_stamp.frame_sha256,
            "protocol": "LINCS_LJP_GATE1_COMPARATOR_MODEL_BUNDLE_V1_20260818",
            "x_error_artifact_sha256": x_error_fit.fit_artifact_sha256,
            "x_error_oof_episode_set_sha256": _episode_set_digest(tuple(x_error_oof)),
            "x_norm_training_component_set_sha256": learn_stamp.component_set_sha256,
        }
    )
    return _make_comparator_model_bundle(
        x_error_fit,
        metadata_fit,
        x_error_oof,
        metadata_oof,
        mean,
        scale,
        learn_stamp,
        calibration_stamp,
        True,
        rule_digest,
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def fit_comparator_models(
    runtime: BoundRuntime,
    learn_rows: Sequence[PrivateEpisode],
    calibration_rows: Sequence[PrivateEpisode],
    outcome_models: OutcomeModelPair,
    manifest: FeatureManifest,
    learn_partition_binding: object,
    calibration_partition_binding: object,
    learn_frame_binding: object,
    calibration_frame_binding: object,
) -> ComparatorModelBundle:
    learn_stamp = verify_official_partition_binding(
        learn_partition_binding,
        _row_contract(learn_rows),
        expected_partition="LEARN",
        use_scope="COMPARATOR_LEARN_PRIMARY_FIT",
    )
    calibration_stamp = verify_official_partition_binding(
        calibration_partition_binding,
        _row_contract(calibration_rows),
        expected_partition="CALIBRATION",
        use_scope="COMPARATOR_CALIBRATION_PRIMARY_FIT",
    )
    learn_frame_stamp = verify_official_frame_binding(
        learn_frame_binding,
        [row.episode_bytes for row in learn_rows],
        frame_kind="PRIMARY",
        partition_stamp=learn_stamp,
        use_scope="COMPARATOR_LEARN_PRIMARY_FIT",
    )
    calibration_frame_stamp = verify_official_frame_binding(
        calibration_frame_binding,
        [row.episode_bytes for row in calibration_rows],
        frame_kind="PRIMARY",
        partition_stamp=calibration_stamp,
        use_scope="COMPARATOR_CALIBRATION_PRIMARY_FIT",
    )
    return _fit_comparator_models_bound(
        runtime,
        learn_rows,
        calibration_rows,
        outcome_models,
        manifest,
        learn_stamp=learn_stamp,
        calibration_stamp=calibration_stamp,
        learn_frame_stamp=learn_frame_stamp,
        calibration_frame_stamp=calibration_frame_stamp,
        outer_folds=7,
        inner_folds=6,
    )


def _fit_comparator_models_synthetic(
    runtime: BoundRuntime,
    learn_rows: Sequence[PrivateEpisode],
    calibration_rows: Sequence[PrivateEpisode],
    outcome_models: OutcomeModelPair,
    manifest: FeatureManifest,
    learn_partition_binding: object,
    calibration_partition_binding: object,
    learn_frame_binding: object,
    calibration_frame_binding: object,
    *,
    outer_folds: int,
    inner_folds: int,
) -> ComparatorModelBundle:
    learn_components = _row_contract(learn_rows)
    calibration_components = _row_contract(calibration_rows)
    learn_stamp = _verify_synthetic_partition_binding(
        learn_partition_binding,
        learn_components,
        expected_partition="LEARN",
        expected_count=len(learn_components),
    )
    calibration_stamp = _verify_synthetic_partition_binding(
        calibration_partition_binding,
        calibration_components,
        expected_partition="CALIBRATION",
        expected_count=len(calibration_components),
    )
    learn_frame_stamp = _verify_synthetic_frame_binding(
        learn_frame_binding,
        [row.episode_bytes for row in learn_rows],
        frame_kind="PRIMARY",
        partition_stamp=learn_stamp,
    )
    calibration_frame_stamp = _verify_synthetic_frame_binding(
        calibration_frame_binding,
        [row.episode_bytes for row in calibration_rows],
        frame_kind="PRIMARY",
        partition_stamp=calibration_stamp,
    )
    return _fit_comparator_models_bound(
        runtime,
        learn_rows,
        calibration_rows,
        outcome_models,
        manifest,
        learn_stamp=learn_stamp,
        calibration_stamp=calibration_stamp,
        learn_frame_stamp=learn_frame_stamp,
        calibration_frame_stamp=calibration_frame_stamp,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
    )


def _score_rankings(
    runtime: BoundRuntime,
    bundle: ComparatorModelBundle,
    rows: Sequence[PreActionEpisode],
    manifest: FeatureManifest,
    target_stamp: PartitionStamp,
) -> dict[str, Mapping[bytes, float]]:
    require(
        bundle.calibration_stamp.universe_sha256 == target_stamp.universe_sha256
        and target_stamp.partition in {"CERTIFICATION", "FINAL_LOCK"}
        and bundle.calibration_stamp.component_set_sha256 != target_stamp.component_set_sha256,
        ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
    )
    x_error = _predict_raw(
        runtime,
        bundle.x_error_fit,
        rows,  # type: ignore[arg-type]
        design_acquisition(runtime.numpy, rows, manifest),
        manifest.acquisition_columns,
        manifest.category_blocks_acquisition,
    )
    metadata_design, metadata_columns, _numeric, metadata_categories = _metadata_design(runtime, rows, manifest)
    metadata = _predict_raw(
        runtime,
        bundle.metadata_gain_fit,
        rows,  # type: ignore[arg-type]
        metadata_design,
        metadata_columns,
        metadata_categories,
    )
    x_norm: dict[bytes, float] = {}
    for row in rows:
        x = runtime.numpy.asarray(row.x, dtype=runtime.numpy.float64)
        require(x.shape == bundle.x_norm_mean.shape and runtime.numpy.isfinite(x).all(), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
        score = float(runtime.numpy.sum(((x - bundle.x_norm_mean) / bundle.x_norm_scale) ** 2))
        require(math.isfinite(score), ModelFailureCode.STOP_NUMERICAL_CONTRACT)
        x_norm[row.episode_bytes] = score
    return {
        "X_ERROR_RISK_MATCHED": MappingProxyType(x_error),
        "METADATA_GAIN_MATCHED": MappingProxyType(metadata),
        "X_NORM_NOVELTY_MATCHED": MappingProxyType(x_norm),
    }


def _rule_manifest(method_id: str, applicability: str, details: Mapping[str, object]) -> str:
    require(method_id in _PREOUTCOME_FIXED_IDS or method_id.startswith("HASH_RANDOM_MATCHED_100_REPLICATE_"), ModelFailureCode.STOP_CONTRACT_BINDING)
    return _sha_json(
        {
            "applicability": applicability,
            "authorization": "NONE",
            "details": dict(details),
            "method_id": method_id,
            "protocol": "LINCS_LJP_GATE1_PREOUTCOME_RULE_MANIFEST_V1_20260818",
            "superiority_inference": "FORBIDDEN",
        }
    )


def _registered_action(
    *,
    method_id: str,
    applicability: str,
    scores: Mapping[bytes, float],
    actions: Mapping[bytes, bool],
    frame_stamp: Any,
    rule_sha256: str,
    predictions: PrivateXOnlyPredictions,
    manifest_sha256: str,
    existing_primary: PrivateActionResult | None = None,
) -> RegisteredAction:
    require(set(scores) == set(actions), ModelFailureCode.STOP_CONTRACT_BINDING)
    artifact = _serialize_action_map_bound(frame_stamp, actions)
    if existing_primary is not None:
        _validate_action_result(existing_primary, frame_stamp)
        require(
            existing_primary.scores == scores
            and existing_primary.actions == actions
            and existing_primary.artifact == artifact
            and existing_primary.provenance.source_kind == "SEALED_CALIBRATION_X_ONLY",
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        action = existing_primary
    else:
        provenance = _make_action_provenance(
            source_kind="COMPARATOR_PREOUTCOME",
            rule_sha256=rule_sha256,
            prediction_artifact_sha256=predictions.prediction_artifact_sha256,
            fit_artifact_sha256=rule_sha256,
            manifest_sha256=manifest_sha256,
            threshold_index=-1,
            threshold_value=None,
            frame_sha256=frame_stamp.frame_sha256,
        )
        action = _make_action_result(scores, actions, artifact, frame_stamp, provenance)
    payload = {
        "action_map_sha256": artifact.sha256,
        "action_result_sha256": action.action_result_sha256,
        "applicability": applicability,
        "frame_id_hex": frame_stamp.frame_id.hex(),
        "method_id": method_id,
        "partition": frame_stamp.partition,
        "rule_manifest_sha256": rule_sha256,
    }
    manifest = ActionManifest(
        method_id,
        applicability,
        rule_sha256,
        artifact.sha256,
        action.action_result_sha256,
        _sha_json(payload),
    )
    return RegisteredAction(method_id, applicability, action, manifest)


def _build_preoutcome_action_registry_bound(
    runtime: BoundRuntime,
    bundle: ComparatorModelBundle,
    calibration: CalibrationResult,
    predictions: PrivateXOnlyPredictions,
    manifest: FeatureManifest,
    primary: PrivateActionResult,
    *,
    expected_provenance: str,
) -> PreOutcomeActionRegistry:
    predictions.__post_init__()
    rows = predictions.rows
    components = tuple(sorted({row.component_bytes for row in rows}))
    stamp = primary.frame_stamp.partition_stamp
    component_rule = (
        primary.frame_stamp.frame_kind == "PRIMARY"
        and bool(rows)
        and len(components) == stamp.component_count
        and component_set_sha256(components) == stamp.component_set_sha256
    )
    require(
        stamp.partition in {"CERTIFICATION", "FINAL_LOCK"}
        and stamp.provenance == expected_provenance
        and component_rule
        and calibration.calibration_stamp == bundle.calibration_stamp
        and calibration.outcome_model_pair_sha256 == predictions.model_pair_sha256
        and predictions.manifest_sha256 == manifest.sha256
        and predictions.frame_stamp == primary.frame_stamp
        and primary.frame_stamp.record_count == len(rows)
        and set(primary.actions) == {row.episode_bytes for row in rows}
        and set(primary.scores) == set(primary.actions)
        and bundle.calibration_stamp.universe_sha256 == stamp.universe_sha256,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    require(
        _serialize_action_map_bound(primary.frame_stamp, primary.actions).sha256
        == primary.artifact.sha256,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    recomputed_primary = _generate_x_only_action_map_bound(
        runtime,
        calibration,
        predictions,
        manifest,
    )
    require(
        recomputed_primary.action_result_sha256 == primary.action_result_sha256
        and recomputed_primary.artifact == primary.artifact
        and recomputed_primary.scores == primary.scores
        and recomputed_primary.actions == primary.actions
        and recomputed_primary.provenance == primary.provenance,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    ranking = (
        _score_rankings(runtime, bundle, rows, manifest, stamp)
        if rows
        else {
            "X_ERROR_RISK_MATCHED": MappingProxyType({}),
            "METADATA_GAIN_MATCHED": MappingProxyType({}),
            "X_NORM_NOVELTY_MATCHED": MappingProxyType({}),
        }
    )
    records: dict[str, RegisteredAction] = {}

    primary_rule = _rule_manifest(
        "PRIMARY",
        "APPLICABLE",
        {
            "calibration_rule_sha256": calibration.rule_sha256,
            "threshold_decimal": format(calibration.threshold, ".17g"),
            "threshold_index": calibration.threshold_index,
            "rule": "SCORE_GE_FROZEN_THRESHOLD",
        },
    )
    records["PRIMARY"] = _registered_action(
        method_id="PRIMARY",
        applicability="APPLICABLE",
        scores=primary.scores,
        actions=primary.actions,
        frame_stamp=primary.frame_stamp,
        rule_sha256=primary_rule,
        predictions=predictions,
        manifest_sha256=manifest.sha256,
        existing_primary=primary,
    )

    fixed = fixed_action_comparators(primary.scores, primary.actions)
    for method_id in ("UNGATED_ENB", "SHARED_SCORE_NO_JOINT_AUTHORIZATION", "NEVER_Z", "ALWAYS_Z"):
        rule = _rule_manifest(
            method_id,
            "APPLICABLE",
            {"rule": {
                "UNGATED_ENB": "PRIMARY_SCORE_GE_0",
                "SHARED_SCORE_NO_JOINT_AUTHORIZATION": "EXACT_PRIMARY_ACTION_MAP_ROUTE_LABEL_ONLY",
                "NEVER_Z": "ALL_FALSE",
                "ALWAYS_Z": "ALL_TRUE",
            }[method_id]},
        )
        records[method_id] = _registered_action(
            method_id=method_id,
            applicability="APPLICABLE",
            scores=primary.scores,
            actions=fixed[method_id],
            frame_stamp=primary.frame_stamp,
            rule_sha256=rule,
            predictions=predictions,
            manifest_sha256=manifest.sha256,
        )

    risk_threshold = risk_only_descriptive_threshold(calibration.private_candidate_rows)
    risk_applicability = "APPLICABLE_SELECTED" if risk_threshold is not None else "APPLICABLE_FALLBACK_NEVER_Z"
    risk_actions = {episode: False for episode in primary.scores} if risk_threshold is None else _threshold_actions(primary.scores, risk_threshold)
    risk_rule = _rule_manifest(
        "RISK_ONLY_DESCRIPTIVE_SCAN",
        risk_applicability,
        {"fallback": "NEVER_Z", "selected_threshold_decimal": "NONE" if risk_threshold is None else format(risk_threshold, ".17g")},
    )
    records["RISK_ONLY_DESCRIPTIVE_SCAN"] = _registered_action(
        method_id="RISK_ONLY_DESCRIPTIVE_SCAN",
        applicability=risk_applicability,
        scores=primary.scores,
        actions=risk_actions,
        frame_stamp=primary.frame_stamp,
        rule_sha256=risk_rule,
        predictions=predictions,
        manifest_sha256=manifest.sha256,
    )

    value_threshold = value_only_descriptive_threshold(
        calibration.private_candidate_rows,
        complete_counterfactuals=bundle.complete_calibration_counterfactuals,
    )
    if not bundle.complete_calibration_counterfactuals:
        value_applicability = "NOT_APPLICABLE_FALLBACK_NEVER_Z"
    else:
        value_applicability = "APPLICABLE_SELECTED" if value_threshold is not None else "APPLICABLE_FALLBACK_NEVER_Z"
    value_actions = {episode: False for episode in primary.scores} if value_threshold is None else _threshold_actions(primary.scores, value_threshold)
    value_rule = _rule_manifest(
        "VALUE_ONLY_DESCRIPTIVE_SCAN",
        value_applicability,
        {"fallback": "NEVER_Z", "selected_threshold_decimal": "NONE" if value_threshold is None else format(value_threshold, ".17g")},
    )
    records["VALUE_ONLY_DESCRIPTIVE_SCAN"] = _registered_action(
        method_id="VALUE_ONLY_DESCRIPTIVE_SCAN",
        applicability=value_applicability,
        scores=primary.scores,
        actions=value_actions,
        frame_stamp=primary.frame_stamp,
        rule_sha256=value_rule,
        predictions=predictions,
        manifest_sha256=manifest.sha256,
    )

    for baseline_id, scores in ranking.items():
        actions = (
            budget_match_actions(
                rows,
                primary.actions,
                scores,
                baseline_id=baseline_id,
            )
            if rows
            else {}
        )
        rule = _rule_manifest(
            baseline_id,
            "APPLICABLE",
            {"budget": "EXACT_PRIMARY_COUNT_WITHIN_COMPONENT_BATCH_CELL", "model_bundle_sha256": bundle.rule_manifest_sha256},
        )
        records[baseline_id] = _registered_action(
            method_id=baseline_id,
            applicability="APPLICABLE",
            scores=scores,
            actions=actions,
            frame_stamp=primary.frame_stamp,
            rule_sha256=rule,
            predictions=predictions,
            manifest_sha256=manifest.sha256,
        )

    zero_scores = MappingProxyType({episode: 0.0 for episode in primary.actions})
    for replicate in range(100):
        key = f"HASH_RANDOM_MATCHED_100/{replicate:03d}"
        method_id = f"HASH_RANDOM_MATCHED_100_REPLICATE_{replicate:03d}"
        actions = (
            hash_random_matched_actions(rows, primary.actions, replicate)
            if rows
            else {}
        )
        rule = _rule_manifest(
            method_id,
            "APPLICABLE",
            {"budget": "EXACT_PRIMARY_COUNT_WITHIN_COMPONENT_BATCH_CELL", "replicate": replicate},
        )
        records[key] = _registered_action(
            method_id=method_id,
            applicability="APPLICABLE",
            scores=zero_scores,
            actions=actions,
            frame_stamp=primary.frame_stamp,
            rule_sha256=rule,
            predictions=predictions,
            manifest_sha256=manifest.sha256,
        )

    expected = set(_PREOUTCOME_FIXED_IDS) | {f"HASH_RANDOM_MATCHED_100/{index:03d}" for index in range(100)}
    require(set(records) == expected and len(records) == 110, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(
        "ORACLE_NET_GAIN_MATCHED" not in records
        and all(not key.startswith(("EDDI", "FULL_EVSI", "SPIBB", "CSPI")) for key in records),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    registry_sha = _sha_json(
        {
            "frame_sha256": primary.frame_stamp.frame_sha256,
            "calibration_rule_sha256": calibration.rule_sha256,
            "manifests": {key: records[key].manifest.manifest_sha256 for key in sorted(records)},
            "model_pair_sha256": predictions.model_pair_sha256,
            "oracle_status": "DESCRIPTIVE_NOT_IMPLEMENTED",
            "partition": primary.frame_stamp.partition,
            "prediction_artifact_sha256": predictions.prediction_artifact_sha256,
            "protocol": "LINCS_LJP_GATE1_PREOUTCOME_ACTION_REGISTRY_V1_20260818",
        }
    )
    return PreOutcomeActionRegistry(
        MappingProxyType(records),
        registry_sha,
        primary.frame_stamp,
        calibration.rule_sha256,
        predictions.model_pair_sha256,
        predictions.prediction_artifact_sha256,
        "DESCRIPTIVE_NOT_IMPLEMENTED",
        _ACTION_REGISTRY_SEAL,
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def build_preoutcome_action_registry(
    runtime: BoundRuntime,
    bundle: ComparatorModelBundle,
    calibration: CalibrationResult,
    predictions: PrivateXOnlyPredictions,
    manifest: FeatureManifest,
    primary: PrivateActionResult,
) -> PreOutcomeActionRegistry:
    require(
        predictions.partition_stamp.provenance == "OFFICIAL"
        and calibration.calibration_stamp.provenance == "OFFICIAL",
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    return _build_preoutcome_action_registry_bound(
        runtime,
        bundle,
        calibration,
        predictions,
        manifest,
        primary,
        expected_provenance="OFFICIAL",
    )


def _build_preoutcome_action_registry_synthetic(
    runtime: BoundRuntime,
    bundle: ComparatorModelBundle,
    calibration: CalibrationResult,
    predictions: PrivateXOnlyPredictions,
    manifest: FeatureManifest,
    primary: PrivateActionResult,
) -> PreOutcomeActionRegistry:
    require(predictions.partition_stamp.provenance == "SYNTHETIC_TEST_ONLY", ModelFailureCode.STOP_CONTRACT_BINDING)
    return _build_preoutcome_action_registry_bound(
        runtime,
        bundle,
        calibration,
        predictions,
        manifest,
        primary,
        expected_provenance="SYNTHETIC_TEST_ONLY",
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def primary_registry_aggregate_commitment(
    registries: Mapping[str, PreOutcomeActionRegistry],
) -> str:
    """Commit CERTIFICATION and FINAL_LOCK primary registries pre-outcome."""
    require(
        type(registries) in {dict, MappingProxyType}
        and tuple(sorted(registries)) == tuple(sorted(_PRIMARY_REGISTRY_KEYS)),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    rules: set[str] = set()
    models: set[str] = set()
    registry_commitments: set[str] = set()
    for key in _PRIMARY_REGISTRY_KEYS:
        registry = registries[key]
        _validate_preoutcome_registry(registry)
        expected_partition, expected_kind = key.split("/", maxsplit=1)
        require(
            registry.frame_stamp.partition == expected_partition
            and expected_kind == registry.frame_stamp.frame_kind == "PRIMARY"
            and len(registry.records) == 110,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        rules.add(registry.calibration_rule_sha256)
        models.add(registry.model_pair_sha256)
        registry_commitments.add(registry.registry_sha256)
    require(
        len(rules) == 1
        and len(models) == 1
        and len(registry_commitments) == 2
        and len({*rules, *models, *registry_commitments}) == 4,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    return _sha_json(
        {
            "calibration_rule_sha256": next(iter(rules)),
            "model_pair_sha256": next(iter(models)),
            "protocol": "LINCS_LJP_GATE1_PRIMARY_REGISTRY_AGGREGATE_V1_20260820",
            "registries": {
                key: registries[key].registry_sha256 for key in _PRIMARY_REGISTRY_KEYS
            },
        }
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def return_contract_registry_hashes(
    registries: Mapping[str, PreOutcomeActionRegistry],
) -> Mapping[str, str]:
    """Map the two primary registries to frozen RETURN hash fields."""
    all_methods = primary_registry_aggregate_commitment(registries)
    first = registries["CERTIFICATION/PRIMARY"]

    pair = _sha_json(
        {
            "frame_kind": "PRIMARY",
            "protocol": "LINCS_LJP_GATE1_RETURN_PRIMARY_REGISTRY_PAIR_V2_20260820",
            "registries": {
                key: registries[key].registry_sha256
                for key in _PRIMARY_REGISTRY_KEYS
            },
        }
    )

    return MappingProxyType(
        {
            "primary_action_registry_manifest_sha256": pair,
            "all_methods_action_registry_manifest_sha256": all_methods,
            "calibration_rule_sha256": first.calibration_rule_sha256,
            "model_pair_sha256": first.model_pair_sha256,
        }
    )
