"""X-only action generation, exact frame binding and ACTION_MAP_V2."""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Mapping, Sequence
from types import MappingProxyType

from .authority import (
    FrameStamp,
    _verify_synthetic_frame_binding,
    _verify_synthetic_partition_binding,
    component_set_sha256,
)
from .constants import THRESHOLDS
from .errors import ModelContractError, ModelFailureCode, closed_entry, require
from .features import (
    COMPONENT_DOMAIN,
    EPISODE_DOMAIN,
    decode_component_members,
    design_acquisition,
    validate_episode_row_identity,
)
from .private_types import (
    ActionMapArtifact,
    BoundRuntime,
    CalibrationResult,
    FeatureManifest,
    PreActionEpisode,
    PrivateActionResult,
    PrivateEpisode,
    PrivateFit,
    PrivateXOnlyPredictions,
    _make_action_provenance,
    _make_action_result,
    _reference_fitted,
)


ACTION_DOMAIN = b"LINCS_LJP_ACTION_MAP_V2\x00"


def _u32(value: int) -> bytes:
    require(type(value) is int and 0 <= value <= 0xFFFFFFFF, ModelFailureCode.STOP_CONTRACT_BINDING)
    return struct.pack(">I", value)


def _preaction_components(rows: Sequence[PreActionEpisode]) -> tuple[bytes, ...]:
    require(len(rows) > 0, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    episodes = tuple(row.episode_bytes for row in rows)
    require(len(episodes) == len(set(episodes)) and all(value.startswith(EPISODE_DOMAIN) for value in episodes), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    components = tuple(sorted({row.component_bytes for row in rows}))
    require(all(value.startswith(COMPONENT_DOMAIN) for value in components), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    for row in rows:
        validate_episode_row_identity(row)
        require(len(decode_component_members(row.component_bytes)) == 1, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return components


def _serialize_action_map_bound(stamp: FrameStamp, actions: Mapping[bytes, bool]) -> ActionMapArtifact:
    require(len(actions) == stamp.record_count, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(all(type(value) is bool for value in actions.values()), ModelFailureCode.STOP_CONTRACT_BINDING)
    output = bytearray(ACTION_DOMAIN)
    for label in (stamp.frame_id, stamp.partition.encode("ascii")):
        output.extend(_u32(len(label)))
        output.extend(label)
    output.extend(bytes.fromhex(stamp.frame_sha256))
    output.extend(_u32(stamp.record_count))
    selected = 0
    for episode in sorted(actions):
        require(episode.startswith(EPISODE_DOMAIN), ModelFailureCode.STOP_CONTRACT_BINDING)
        action = actions[episode]
        output.extend(_u32(len(episode)))
        output.extend(episode)
        output.extend(b"\x01" if action else b"\x00")
        selected += int(action)
    serialized = bytes(output)
    return ActionMapArtifact(serialized, hashlib.sha256(serialized).hexdigest(), len(actions), selected)


def _validate_action_result(
    result: PrivateActionResult,
    frame_stamp: FrameStamp,
) -> None:
    require(
        type(result) is PrivateActionResult
        and result.frame_stamp == frame_stamp
        and set(result.scores) == set(result.actions),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    result.__post_init__()
    recomputed = _serialize_action_map_bound(frame_stamp, result.actions)
    require(
        recomputed == result.artifact,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )


def _score_preaction_rows(
    runtime: BoundRuntime,
    fit: PrivateFit,
    rows: Sequence[PreActionEpisode],
    manifest: FeatureManifest,
) -> dict[bytes, float]:
    require(fit.manifest_sha256 == manifest.sha256, ModelFailureCode.STOP_CONTRACT_BINDING)
    components = _preaction_components(rows)
    require(
        fit.training_stamp.partition == "CALIBRATION"
        and fit.training_stamp.component_set_sha256 != ""
        and not set(components).intersection(fit.training_components),
        ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
    )
    episodes = [row.episode_bytes for row in rows]
    require(len(episodes) > 0 and len(episodes) == len(set(episodes)), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    try:
        reference_fitted = _reference_fitted(fit)
        result = runtime.reference.transform_and_predict(
            reference_fitted,
            expected_artifact_sha256=reference_fitted["artifact_sha256"],
            row_episode_bytes=episodes,
            design=design_acquisition(runtime.numpy, rows, manifest),
            column_names=manifest.acquisition_columns,
            categorical_blocks=manifest.category_blocks_acquisition,
        )
    except Exception:
        raise ModelContractError(ModelFailureCode.STOP_NUMERICAL_CONTRACT) from None
    scores = {
        episode: float(value)
        for episode, value in zip(result["row_episode_bytes_sorted"], result["predictions_sorted"], strict=True)
    }
    require(all(math.isfinite(value) and -2.02 <= value <= 1.98 for value in scores.values()), ModelFailureCode.STOP_NUMERICAL_CONTRACT)
    return scores


def _threshold_actions(scores: Mapping[bytes, float], threshold: float) -> dict[bytes, bool]:
    threshold = float(threshold)
    require(threshold in THRESHOLDS, ModelFailureCode.STOP_CONTRACT_BINDING)
    return {episode: score >= threshold for episode, score in scores.items()}


def _generate_x_only_action_map_bound(
    runtime: BoundRuntime,
    calibration: CalibrationResult,
    predictions: PrivateXOnlyPredictions,
    manifest: FeatureManifest,
) -> PrivateActionResult:
    calibration.__post_init__()
    predictions.__post_init__()
    fit = calibration.acquisition_fit
    rows = predictions.rows
    threshold = calibration.threshold
    partition_stamp = predictions.partition_stamp
    frame_stamp = predictions.frame_stamp
    require(
        bool(rows) and frame_stamp.frame_kind == "PRIMARY",
        ModelFailureCode.STOP_STRUCTURAL_CONTRACT,
    )
    components = _preaction_components(rows)
    component_rule = (
        len(components) == partition_stamp.component_count
        and component_set_sha256(components) == partition_stamp.component_set_sha256
    )
    require(
        component_rule
        and frame_stamp.partition_stamp == partition_stamp
        and frame_stamp.record_count == len(rows)
        and fit.training_stamp.universe_sha256 == partition_stamp.universe_sha256
        and calibration.outcome_model_pair_sha256 == predictions.model_pair_sha256
        and calibration.acquisition_fit.manifest_sha256 == manifest.sha256 == predictions.manifest_sha256
        and calibration.threshold == THRESHOLDS[calibration.threshold_index],
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    scores = _score_preaction_rows(runtime, fit, rows, manifest)
    actions = _threshold_actions(scores, threshold)
    artifact = _serialize_action_map_bound(frame_stamp, actions)
    provenance = _make_action_provenance(
        source_kind="SEALED_CALIBRATION_X_ONLY",
        rule_sha256=calibration.rule_sha256,
        prediction_artifact_sha256=predictions.prediction_artifact_sha256,
        fit_artifact_sha256=fit.fit_artifact_sha256,
        manifest_sha256=manifest.sha256,
        threshold_index=calibration.threshold_index,
        threshold_value=calibration.threshold,
        frame_sha256=frame_stamp.frame_sha256,
    )
    result = _make_action_result(scores, actions, artifact, frame_stamp, provenance)
    _validate_action_result(result, frame_stamp)
    return result


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def generate_x_only_action_map(
    runtime: BoundRuntime,
    calibration: CalibrationResult,
    predictions: PrivateXOnlyPredictions,
    manifest: FeatureManifest,
) -> PrivateActionResult:
    require(
        predictions.partition_stamp.provenance == "OFFICIAL"
        and calibration.calibration_stamp.provenance == "OFFICIAL",
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    return _generate_x_only_action_map_bound(runtime, calibration, predictions, manifest)


def _generate_x_only_action_map_synthetic(
    runtime: BoundRuntime,
    calibration: CalibrationResult,
    predictions: PrivateXOnlyPredictions,
    manifest: FeatureManifest,
) -> PrivateActionResult:
    require(
        predictions.partition_stamp.provenance == "SYNTHETIC_TEST_ONLY"
        and calibration.calibration_stamp.provenance == "SYNTHETIC_TEST_ONLY",
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    return _generate_x_only_action_map_bound(runtime, calibration, predictions, manifest)


def _seal_synthetic_action_result(
    rows: Sequence[PreActionEpisode | PrivateEpisode],
    actions: Mapping[bytes, bool],
    partition_binding: object,
    frame_binding: object,
    *,
    partition: str,
    frame_kind: str,
    partition_components: Sequence[bytes] | None = None,
) -> PrivateActionResult:
    """Test-only action seal without scientific scoring."""
    require(frame_kind == "PRIMARY", ModelFailureCode.STOP_CONTRACT_BINDING)
    try:
        row_components = tuple(sorted({row.component_bytes for row in rows}))
        episodes = tuple(row.episode_bytes for row in rows)
    except Exception:
        raise ModelContractError(ModelFailureCode.STOP_CONTRACT_BINDING) from None
    components = (
        tuple(sorted(partition_components))
        if partition_components is not None
        else row_components
    )
    require(row_components == components, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    stamp = _verify_synthetic_partition_binding(
        partition_binding,
        components,
        expected_partition=partition,
        expected_count=len(components),
    )
    frame_stamp = _verify_synthetic_frame_binding(
        frame_binding,
        episodes,
        frame_kind=frame_kind,
        partition_stamp=stamp,
    )
    require(set(actions) == set(episodes), ModelFailureCode.STOP_CONTRACT_BINDING)
    scores = MappingProxyType({episode: 0.0 for episode in episodes})
    artifact = _serialize_action_map_bound(frame_stamp, actions)
    synthetic_sha = hashlib.sha256(b"LINCS_LJP_SYNTHETIC_ACTION_ONLY").hexdigest()
    provenance = _make_action_provenance(
        source_kind="SYNTHETIC_TEST_ONLY",
        rule_sha256=synthetic_sha,
        prediction_artifact_sha256=synthetic_sha,
        fit_artifact_sha256=synthetic_sha,
        manifest_sha256=synthetic_sha,
        threshold_index=-1,
        threshold_value=None,
        frame_sha256=frame_stamp.frame_sha256,
    )
    result = _make_action_result(scores, actions, artifact, frame_stamp, provenance)
    _validate_action_result(result, frame_stamp)
    return result
