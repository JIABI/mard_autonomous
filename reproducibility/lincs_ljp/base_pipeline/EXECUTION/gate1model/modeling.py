"""Component-disjoint deterministic outcome-model fitting and prediction."""

from __future__ import annotations

import hashlib
import hmac
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .authority import (
    EVALUATION_PARTITIONS,
    FrameStamp,
    PartitionStamp,
    _verify_synthetic_frame_binding,
    _verify_synthetic_partition_binding,
    component_set_sha256,
    verify_official_frame_binding,
    verify_official_partition_binding,
)
from .errors import ModelContractError, ModelFailureCode, closed_entry, require
from .features import (
    COMPONENT_DOMAIN,
    EPISODE_DOMAIN,
    design_x,
    design_xz,
    decode_component_members,
    validate_episode_row_identity,
)
from .private_types import (
    BoundRuntime,
    FeatureManifest,
    OutcomeModelPair,
    PreActionEpisode,
    PrivateEpisode,
    PrivateFit,
    PrivateOutcomePredictions,
    PrivateXOnlyPredictions,
    _make_outcome_model_pair,
    _make_outcome_predictions,
    _make_private_fit,
    _make_x_only_predictions,
    _reference_fitted,
)


LAMBDA_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
ALLOWED_PURPOSES = frozenset(
    {
        "OUTCOME_PX_LEARN_CV",
        "OUTCOME_PXZ_LEARN_CV",
        "ACQUISITION_CAL_OUTER",
        "ACQUISITION_CAL_INNER",
        "ACQUISITION_CAL_FULL",
        "BASELINE_X_ERROR_CAL_OUTER",
        "BASELINE_X_ERROR_CAL_INNER",
        "BASELINE_X_ERROR_CAL_FULL",
        "BASELINE_METADATA_GAIN_CAL_OUTER",
        "BASELINE_METADATA_GAIN_CAL_INNER",
        "BASELINE_METADATA_GAIN_CAL_FULL",
    }
)


def _row_contract(rows: Sequence[PrivateEpisode]) -> tuple[bytes, ...]:
    require(len(rows) > 0, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    episodes = tuple(row.episode_bytes for row in rows)
    components = tuple(row.component_bytes for row in rows)
    require(len(set(episodes)) == len(episodes), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(all(value.startswith(EPISODE_DOMAIN) for value in episodes), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(all(value.startswith(COMPONENT_DOMAIN) for value in components), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    for row in rows:
        validate_episode_row_identity(row)
        require(len(decode_component_members(row.component_bytes)) == 1, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return tuple(sorted(set(components)))


@closed_entry(ModelFailureCode.STOP_DEVELOPMENT_M_FRAME_DRIFT)
def development_target(runtime: BoundRuntime, rows: Sequence[PrivateEpisode]) -> Any:
    values: list[float] = []
    for row in rows:
        if row.m_raw is None:
            raise ModelContractError(ModelFailureCode.STOP_DEVELOPMENT_M_FRAME_DRIFT) from None
        value = float(row.m_raw)
        if not math.isfinite(value):
            raise ModelContractError(ModelFailureCode.STOP_DEVELOPMENT_M_FRAME_DRIFT) from None
        values.append(min(1.0, max(-1.0, value)))
    return runtime.numpy.asarray(values, dtype=runtime.numpy.float64)


@closed_entry(ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
def assign_component_folds(
    components: Sequence[bytes],
    *,
    purpose: str,
    folds: int,
    outer_fold_index: int | None = None,
) -> dict[bytes, int]:
    require(purpose in ALLOWED_PURPOSES and type(folds) is int and folds >= 2, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    unique = tuple(sorted(set(components)))
    require(len(unique) == len(components) and len(unique) >= folds, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    suffix = "NA" if outer_fold_index is None else str(outer_fold_index)
    key = f"LINCS_LJP_GATE1_INTERNAL_FOLD_V1_20260818|{purpose}|{suffix}".encode("utf-8")
    ordered = sorted(unique, key=lambda value: (hmac.new(key, value, hashlib.sha256).digest(), value))
    return {component: rank % folds for rank, component in enumerate(ordered)}


def _component_equal_mae(
    rows: Sequence[PrivateEpisode],
    prediction_by_episode: Mapping[bytes, float],
    target_by_episode: Mapping[bytes, float],
) -> float:
    grouped: dict[bytes, list[float]] = {}
    for row in rows:
        require(row.episode_bytes in prediction_by_episode and row.episode_bytes in target_by_episode, ModelFailureCode.STOP_NUMERICAL_CONTRACT)
        grouped.setdefault(row.component_bytes, []).append(abs(target_by_episode[row.episode_bytes] - prediction_by_episode[row.episode_bytes]))
    require(all(values for values in grouped.values()), ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    return math.fsum(math.fsum(values) / len(values) for values in grouped.values()) / len(grouped)


def _predict_raw(
    runtime: BoundRuntime,
    fitted: Mapping[str, Any] | PrivateFit,
    rows: Sequence[PrivateEpisode],
    design: Any,
    columns: Sequence[bytes],
    category_blocks: Mapping[str, Sequence[bytes]],
) -> dict[bytes, float]:
    reference_fitted = _reference_fitted(fitted) if type(fitted) is PrivateFit else fitted
    try:
        result = runtime.reference.transform_and_predict(
            reference_fitted,
            expected_artifact_sha256=reference_fitted["artifact_sha256"],
            row_episode_bytes=[row.episode_bytes for row in rows],
            design=design,
            column_names=columns,
            categorical_blocks=category_blocks,
        )
    except Exception:
        raise ModelContractError(ModelFailureCode.STOP_NUMERICAL_CONTRACT) from None
    return {
        episode: float(value)
        for episode, value in zip(result["row_episode_bytes_sorted"], result["predictions_sorted"], strict=True)
    }


def _fit_cv(
    runtime: BoundRuntime,
    rows: Sequence[PrivateEpisode],
    target: Any,
    design: Any,
    *,
    columns: Sequence[bytes],
    numeric_mask: Sequence[bool],
    category_blocks: Mapping[str, Sequence[bytes]],
    purpose: str,
    folds: int,
    model_id: str,
    prediction_clip: tuple[float, float],
    training_stamp: PartitionStamp,
    training_frame_stamp: FrameStamp,
    outer_fold_index: int | None = None,
) -> PrivateFit:
    components = _row_contract(rows)
    require(
        components == tuple(sorted(components))
        and len(components) == training_stamp.component_count
        and training_stamp.component_set_sha256 == component_set_sha256(components),
        ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
    )
    assignment = assign_component_folds(
        components,
        purpose=purpose,
        folds=folds,
        outer_fold_index=outer_fold_index,
    )
    target_by_episode = {row.episode_bytes: float(target[index]) for index, row in enumerate(rows)}
    fold_metrics = {value: [] for value in LAMBDA_GRID}
    all_indices = tuple(range(len(rows)))
    for fold in range(folds):
        held_components = {component for component, assigned in assignment.items() if assigned == fold}
        train_index = [index for index in all_indices if rows[index].component_bytes not in held_components]
        held_index = [index for index in all_indices if rows[index].component_bytes in held_components]
        require(train_index and held_index, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
        require(
            not {rows[index].component_bytes for index in train_index}.intersection(held_components),
            ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
        )
        train_rows = [rows[index] for index in train_index]
        held_rows = [rows[index] for index in held_index]
        try:
            fits = runtime.reference.fit_weighted_ridge_grid(
                [row.episode_bytes for row in train_rows],
                [row.component_bytes for row in train_rows],
                design[train_index, :],
                target[train_index],
                numeric_mask,
                LAMBDA_GRID,
                column_names=columns,
                categorical_blocks=category_blocks,
                model_id=model_id,
                prediction_clip=prediction_clip,
            )
        except Exception:
            raise ModelContractError(ModelFailureCode.STOP_NUMERICAL_CONTRACT) from None
        for ridge_lambda in LAMBDA_GRID:
            predictions = _predict_raw(runtime, fits[ridge_lambda], held_rows, design[held_index, :], columns, category_blocks)
            fold_metrics[ridge_lambda].append(_component_equal_mae(held_rows, predictions, target_by_episode))
    metrics = {value: math.fsum(rows_) / folds for value, rows_ in fold_metrics.items()}
    try:
        selected = float(runtime.reference.choose_lambda(metrics, tolerance=1e-12))
        fitted = runtime.reference.fit_weighted_ridge(
            [row.episode_bytes for row in rows],
            [row.component_bytes for row in rows],
            design,
            target,
            numeric_mask,
            selected,
            column_names=columns,
            categorical_blocks=category_blocks,
            model_id=model_id,
            prediction_clip=prediction_clip,
        )
    except Exception:
        raise ModelContractError(ModelFailureCode.STOP_NUMERICAL_CONTRACT) from None
    return _make_private_fit(
        model_id,
        selected,
        fitted,
        "",
        components,
        training_stamp,
        training_frame_stamp,
    )


def _fit_outcome_models_bound(
    runtime: BoundRuntime,
    rows: Sequence[PrivateEpisode],
    manifest: FeatureManifest,
    *,
    stamp: PartitionStamp,
    frame_stamp: FrameStamp,
    folds: int,
) -> OutcomeModelPair:
    components = _row_contract(rows)
    require(
        stamp.partition == "LEARN"
        and len(components) == stamp.component_count
        and frame_stamp.frame_kind == "PRIMARY"
        and frame_stamp.partition_stamp == stamp
        and frame_stamp.record_count == len(rows),
        ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
    )
    target = development_target(runtime, rows)
    x = design_x(runtime.numpy, rows, manifest)
    xz = design_xz(runtime.numpy, rows, manifest)
    px = _fit_cv(
        runtime,
        rows,
        target,
        x,
        columns=manifest.x_columns,
        numeric_mask=manifest.x_numeric_mask,
        category_blocks=manifest.category_blocks_x,
        purpose="OUTCOME_PX_LEARN_CV",
        folds=folds,
        model_id="OUTCOME_PX",
        prediction_clip=(-1.0, 1.0),
        training_stamp=stamp,
        training_frame_stamp=frame_stamp,
    )
    pxz = _fit_cv(
        runtime,
        rows,
        target,
        xz,
        columns=manifest.xz_columns,
        numeric_mask=manifest.xz_numeric_mask,
        category_blocks=manifest.category_blocks_xz,
        purpose="OUTCOME_PXZ_LEARN_CV",
        folds=folds,
        model_id="OUTCOME_PXZ",
        prediction_clip=(-1.0, 1.0),
        training_stamp=stamp,
        training_frame_stamp=frame_stamp,
    )
    return _make_outcome_model_pair(
        _make_private_fit(
            px.model_id,
            px.ridge_lambda,
            px.fitted,
            manifest.sha256,
            px.training_components,
            stamp,
            frame_stamp,
        ),
        _make_private_fit(
            pxz.model_id,
            pxz.ridge_lambda,
            pxz.fitted,
            manifest.sha256,
            pxz.training_components,
            stamp,
            frame_stamp,
        ),
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def fit_outcome_models(
    runtime: BoundRuntime,
    rows: Sequence[PrivateEpisode],
    manifest: FeatureManifest,
    partition_binding: object,
    frame_binding: object,
) -> OutcomeModelPair:
    components = _row_contract(rows)
    stamp = verify_official_partition_binding(
        partition_binding,
        components,
        expected_partition="LEARN",
        use_scope="LEARN_PRIMARY_FIT",
    )
    frame_stamp = verify_official_frame_binding(
        frame_binding,
        [row.episode_bytes for row in rows],
        frame_kind="PRIMARY",
        partition_stamp=stamp,
        use_scope="LEARN_PRIMARY_FIT",
    )
    return _fit_outcome_models_bound(
        runtime,
        rows,
        manifest,
        stamp=stamp,
        frame_stamp=frame_stamp,
        folds=6,
    )


def _fit_outcome_models_synthetic(
    runtime: BoundRuntime,
    rows: Sequence[PrivateEpisode],
    manifest: FeatureManifest,
    partition_binding: object,
    frame_binding: object,
    *,
    folds: int,
) -> OutcomeModelPair:
    components = _row_contract(rows)
    stamp = _verify_synthetic_partition_binding(
        partition_binding,
        components,
        expected_partition="LEARN",
        expected_count=len(components),
    )
    frame_stamp = _verify_synthetic_frame_binding(
        frame_binding,
        [row.episode_bytes for row in rows],
        frame_kind="PRIMARY",
        partition_stamp=stamp,
    )
    return _fit_outcome_models_bound(
        runtime,
        rows,
        manifest,
        stamp=stamp,
        frame_stamp=frame_stamp,
        folds=folds,
    )


def _validate_prediction_stamp(
    models: OutcomeModelPair,
    stamp: PartitionStamp,
    *,
    allow_learn: bool = False,
) -> None:
    models.__post_init__()
    require(models.px.training_stamp == models.pxz.training_stamp, ModelFailureCode.STOP_CONTRACT_BINDING)
    training = models.px.training_stamp
    require(training.partition == "LEARN" and training.universe_sha256 == stamp.universe_sha256, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    if not allow_learn:
        require(stamp.partition != "LEARN" and training.component_set_sha256 != stamp.component_set_sha256, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)


def _predict_outcomes_bound(
    runtime: BoundRuntime,
    models: OutcomeModelPair,
    rows: Sequence[PrivateEpisode],
    manifest: FeatureManifest,
    stamp: PartitionStamp,
) -> tuple[dict[bytes, float], dict[bytes, float]]:
    require(models.px.manifest_sha256 == manifest.sha256 == models.pxz.manifest_sha256, ModelFailureCode.STOP_CONTRACT_BINDING)
    components = _row_contract(rows)
    require(len(components) == stamp.component_count, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    _validate_prediction_stamp(models, stamp)
    px = _predict_raw(runtime, models.px, rows, design_x(runtime.numpy, rows, manifest), manifest.x_columns, manifest.category_blocks_x)
    pxz = _predict_raw(runtime, models.pxz, rows, design_xz(runtime.numpy, rows, manifest), manifest.xz_columns, manifest.category_blocks_xz)
    return px, pxz


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def predict_outcomes(
    runtime: BoundRuntime,
    models: OutcomeModelPair,
    rows: Sequence[PrivateEpisode],
    manifest: FeatureManifest,
    partition_binding: object,
    frame_binding: object,
    *,
    partition: str,
) -> PrivateOutcomePredictions:
    require(partition in EVALUATION_PARTITIONS, ModelFailureCode.STOP_CONTRACT_BINDING)
    components = _row_contract(rows)
    use_scope = f"{partition}_PRIMARY_OUTCOME_PREDICTION"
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
    px, pxz = _predict_outcomes_bound(runtime, models, rows, manifest, stamp)
    return _make_outcome_predictions(px, pxz, frame_stamp, manifest.sha256, models)


def _predict_outcomes_synthetic(
    runtime: BoundRuntime,
    models: OutcomeModelPair,
    rows: Sequence[PrivateEpisode],
    manifest: FeatureManifest,
    partition_binding: object,
    frame_binding: object,
    *,
    partition: str,
) -> PrivateOutcomePredictions:
    components = _row_contract(rows)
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
    px, pxz = _predict_outcomes_bound(runtime, models, rows, manifest, stamp)
    return _make_outcome_predictions(px, pxz, frame_stamp, manifest.sha256, models)


def _predict_x_only_bound(
    runtime: BoundRuntime,
    models: OutcomeModelPair,
    rows: Sequence[PrivateEpisode],
    manifest: FeatureManifest,
    stamp: PartitionStamp,
    *,
    allowed_components: Sequence[bytes] | None = None,
) -> dict[bytes, float]:
    """Predict from X and pre-action covariates without reading Z or M."""
    require(models.px.manifest_sha256 == manifest.sha256, ModelFailureCode.STOP_CONTRACT_BINDING)
    if not rows:
        require(
            allowed_components is not None
            and len(allowed_components) == stamp.component_count
            and component_set_sha256(tuple(sorted(allowed_components)))
            == stamp.component_set_sha256,
            ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
        )
        _validate_prediction_stamp(models, stamp)
        return {}
    components = _row_contract(rows)
    if allowed_components is None:
        require(len(components) == stamp.component_count, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    else:
        allowed = tuple(sorted(allowed_components))
        require(
            len(allowed) == stamp.component_count
            and component_set_sha256(allowed) == stamp.component_set_sha256
            and set(components).issubset(allowed),
            ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
        )
    _validate_prediction_stamp(models, stamp)
    return _predict_raw(
        runtime,
        models.px,
        rows,
        design_x(runtime.numpy, rows, manifest),
        manifest.x_columns,
        manifest.category_blocks_x,
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def predict_x_only(
    runtime: BoundRuntime,
    models: OutcomeModelPair,
    rows: Sequence[PrivateEpisode],
    manifest: FeatureManifest,
    partition_binding: object,
    frame_binding: object,
    partition_components: Sequence[bytes],
    *,
    partition: str,
    frame_kind: str,
) -> PrivateXOnlyPredictions:
    require(partition in EVALUATION_PARTITIONS, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(frame_kind == "PRIMARY" and bool(rows), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    row_components = _row_contract(rows)
    components = tuple(sorted(partition_components))
    require(
        row_components == components,
        ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
    )
    use_scope = f"{partition}_{frame_kind}_X_PREDICTION"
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
    preaction = tuple(
        _make_preaction_rows_bound(
            runtime,
            models,
            rows,
            manifest,
            stamp,
        )
    )
    return _make_x_only_predictions(preaction, frame_stamp, manifest.sha256, models)


def _predict_x_only_synthetic(
    runtime: BoundRuntime,
    models: OutcomeModelPair,
    rows: Sequence[PrivateEpisode],
    manifest: FeatureManifest,
    partition_binding: object,
    frame_binding: object,
    *,
    partition: str,
    frame_kind: str,
    partition_components: Sequence[bytes] | None = None,
) -> PrivateXOnlyPredictions:
    require(frame_kind == "PRIMARY" and bool(rows), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    row_components = _row_contract(rows)
    components = tuple(sorted(partition_components)) if partition_components is not None else row_components
    require(
        row_components == components,
        ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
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
    preaction = tuple(
        _make_preaction_rows_bound(
            runtime,
            models,
            rows,
            manifest,
            stamp,
        )
    )
    return _make_x_only_predictions(preaction, frame_stamp, manifest.sha256, models)


def _make_preaction_rows_bound(
    runtime: BoundRuntime,
    models: OutcomeModelPair,
    rows: Sequence[PrivateEpisode],
    manifest: FeatureManifest,
    stamp: PartitionStamp,
    *,
    allowed_components: Sequence[bytes] | None = None,
) -> list[PreActionEpisode]:
    px = _predict_x_only_bound(
        runtime,
        models,
        rows,
        manifest,
        stamp,
        allowed_components=allowed_components,
    )
    return [
        PreActionEpisode(
            row.episode_bytes,
            row.component_bytes,
            row.batch,
            row.cell,
            row.dose_um,
            row.x,
            px[row.episode_bytes],
        )
        for row in rows
    ]


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def make_preaction_rows(
    runtime: BoundRuntime,
    models: OutcomeModelPair,
    rows: Sequence[PrivateEpisode],
    manifest: FeatureManifest,
    partition_binding: object,
    frame_binding: object,
    *,
    partition: str,
) -> PrivateXOnlyPredictions:
    require(partition in EVALUATION_PARTITIONS, ModelFailureCode.STOP_CONTRACT_BINDING)
    components = _row_contract(rows)
    use_scope = f"{partition}_PRIMARY_X_PREDICTION"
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
    preaction = tuple(_make_preaction_rows_bound(runtime, models, rows, manifest, stamp))
    return _make_x_only_predictions(preaction, frame_stamp, manifest.sha256, models)


def _partition_stamp_synthetic(
    binding: object,
    rows: Sequence[PrivateEpisode],
    *,
    partition: str,
) -> PartitionStamp:
    components = _row_contract(rows)
    return _verify_synthetic_partition_binding(
        binding,
        components,
        expected_partition=partition,
        expected_count=len(components),
    )
