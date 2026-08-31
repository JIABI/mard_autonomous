"""Opaque, in-memory-only records for Gate 1 computation.

These objects deliberately expose no JSON or repr-based serialization method.
The state-machine layer owns encrypted/private persistence and outward schemas.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from .authority import FrameStamp, PartitionStamp, episode_frame_sha256
from .errors import ModelFailureCode, require


_FEATURE_MANIFEST_SEAL = object()
_PRIVATE_FIT_SEAL = object()
_CALIBRATION_RESULT_SEAL = object()
_CALIBRATION_NO_RULE_SEAL = object()
_ACTION_RESULT_SEAL = object()
_COMPARATOR_BUNDLE_SEAL = object()
_EVALUATION_SEAL = object()
_ACTION_REGISTRY_SEAL = object()
_OUTCOME_PREDICTION_SEAL = object()
_X_ONLY_PREDICTION_SEAL = object()
_MODEL_PAIR_SEAL = object()
_ACTION_PROVENANCE_SEAL = object()
_ARTIFACT_CAPABILITY_SEAL = object()

_FIT_DOMAIN = b"LINCS_LJP_PRIVATE_FIT_ARTIFACT_V2\x00"
_PREDICTION_DOMAIN = b"LINCS_LJP_PRIVATE_PREDICTION_ARTIFACT_V2\x00"
_ACTION_PROVENANCE_DOMAIN = b"LINCS_LJP_ACTION_PROVENANCE_V2\x00"
_ACTION_RESULT_DOMAIN = b"LINCS_LJP_PRIVATE_ACTION_RESULT_V2\x00"
_CALIBRATION_RULE_DOMAIN = b"LINCS_LJP_CALIBRATION_RULE_V2\x00"
_CALIBRATION_NO_RULE_DOMAIN = b"LINCS_LJP_CALIBRATION_NO_RULE_V1\x00"
_MODEL_PAIR_DOMAIN = b"LINCS_LJP_OUTCOME_MODEL_PAIR_V2\x00"
_EVALUATION_DOMAIN = b"LINCS_LJP_PRIVATE_EVALUATION_V1\x00"
_COMPARATOR_BUNDLE_DOMAIN = b"LINCS_LJP_COMPARATOR_MODEL_BUNDLE_OUTER_V1\x00"


def _u32(value: int) -> bytes:
    require(type(value) is int and 0 <= value <= 0xFFFFFFFF, ModelFailureCode.STOP_CONTRACT_BINDING)
    return struct.pack(">I", value)


def _lp(value: bytes) -> bytes:
    require(type(value) is bytes and len(value) <= 0xFFFFFFFF, ModelFailureCode.STOP_CONTRACT_BINDING)
    return _u32(len(value)) + value


def _sha(value: str) -> str:
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None, ModelFailureCode.STOP_CONTRACT_BINDING)
    return value


def _stamp_bytes(stamp: PartitionStamp) -> bytes:
    values = (
        stamp.partition,
        str(stamp.component_count),
        stamp.component_set_sha256,
        stamp.data_contract_sha256,
        stamp.model_contract_sha256,
        stamp.source_manifest_sha256,
        stamp.plan_sha256,
        stamp.retained_frame_sha256,
        stamp.universe_sha256,
        stamp.provenance,
    )
    return b"".join(_lp(value.encode("ascii")) for value in values)


def _frame_bytes(stamp: FrameStamp) -> bytes:
    return b"".join(
        (
            _lp(stamp.frame_kind.encode("ascii")),
            _lp(stamp.frame_id),
            _lp(stamp.partition.encode("ascii")),
            _u32(stamp.record_count),
            bytes.fromhex(_sha(stamp.frame_sha256)),
            _stamp_bytes(stamp.partition_stamp),
        )
    )


def _is_array(value: Any) -> bool:
    return all(hasattr(value, name) for name in ("copy", "dtype", "flags", "setflags", "shape", "tobytes"))


def _freeze_node(value: Any) -> Any:
    """Deep-copy numerical artifacts and recursively remove mutation seams."""
    if isinstance(value, Mapping):
        require(all(type(key) is str for key in value), ModelFailureCode.STOP_CONTRACT_BINDING)
        return MappingProxyType({key: _freeze_node(value[key]) for key in sorted(value)})
    if type(value) in {list, tuple}:
        return tuple(_freeze_node(item) for item in value)
    if _is_array(value):
        try:
            copied = value.copy(order="C")
            copied.setflags(write=False)
        except Exception:
            require(False, ModelFailureCode.STOP_CONTRACT_BINDING)
        return copied
    require(type(value) in {str, bytes, bool, int, float, type(None)}, ModelFailureCode.STOP_CONTRACT_BINDING)
    if type(value) is float:
        require(math.isfinite(value), ModelFailureCode.STOP_CONTRACT_BINDING)
    return value


def _require_frozen_node(value: Any) -> None:
    if isinstance(value, Mapping):
        require(type(value) is MappingProxyType, ModelFailureCode.STOP_CONTRACT_BINDING)
        for item in value.values():
            _require_frozen_node(item)
        return
    if type(value) is tuple:
        for item in value:
            _require_frozen_node(item)
        return
    if _is_array(value):
        require(value.flags.writeable is False, ModelFailureCode.STOP_CONTRACT_BINDING)
        return
    require(type(value) in {str, bytes, bool, int, float, type(None)}, ModelFailureCode.STOP_CONTRACT_BINDING)


def _thaw_header(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_header(item) for key, item in value.items()}
    if type(value) is tuple:
        return [_thaw_header(item) for item in value]
    return value


def _node_bytes(value: Any) -> bytes:
    if isinstance(value, Mapping):
        output = bytearray(b"M" + _u32(len(value)))
        for key in sorted(value):
            require(type(key) is str, ModelFailureCode.STOP_CONTRACT_BINDING)
            output.extend(_lp(key.encode("utf-8")))
            output.extend(_lp(_node_bytes(value[key])))
        return bytes(output)
    if type(value) is tuple:
        return b"T" + _u32(len(value)) + b"".join(_lp(_node_bytes(item)) for item in value)
    if _is_array(value):
        try:
            dtype = str(value.dtype.str).encode("ascii")
            shape = tuple(int(item) for item in value.shape)
            data = value.tobytes(order="C")
        except Exception:
            require(False, ModelFailureCode.STOP_CONTRACT_BINDING)
        return b"A" + _lp(dtype) + _u32(len(shape)) + b"".join(_u32(item) for item in shape) + _lp(data)
    if type(value) is bytes:
        return b"B" + _lp(value)
    if type(value) is str:
        return b"S" + _lp(value.encode("utf-8"))
    if type(value) is bool:
        return b"Q\x01" if value else b"Q\x00"
    if type(value) is int:
        return b"I" + _lp(str(value).encode("ascii"))
    if type(value) is float:
        require(math.isfinite(value), ModelFailureCode.STOP_CONTRACT_BINDING)
        return b"F" + struct.pack(">d", value)
    if value is None:
        return b"N"
    require(False, ModelFailureCode.STOP_CONTRACT_BINDING)


def _float_map_bytes(values: Mapping[bytes, float]) -> bytes:
    output = bytearray(_u32(len(values)))
    for episode in sorted(values):
        value = values[episode]
        require(type(episode) is bytes and type(value) is float and math.isfinite(value), ModelFailureCode.STOP_CONTRACT_BINDING)
        output.extend(_lp(episode))
        output.extend(struct.pack(">d", value))
    return bytes(output)


class _ArtifactCapability:
    """Opaque immutable commitment token; deliberately not a dataclass."""

    __slots__ = ("__domain", "__sha256", "__locked")

    def __init__(self, domain: bytes, sha256: str, seal: object) -> None:
        require(seal is _ARTIFACT_CAPABILITY_SEAL, ModelFailureCode.STOP_CONTRACT_BINDING)
        object.__setattr__(self, "_ArtifactCapability__domain", domain)
        object.__setattr__(self, "_ArtifactCapability__sha256", _sha(sha256))
        object.__setattr__(self, "_ArtifactCapability__locked", True)

    @property
    def domain(self) -> bytes:
        return self.__domain

    @property
    def sha256(self) -> str:
        return self.__sha256

    def __setattr__(self, _name: str, _value: object) -> None:
        raise AttributeError("artifact capability is immutable")

    def __copy__(self) -> _ArtifactCapability:
        return self

    def __deepcopy__(self, _memo: object) -> _ArtifactCapability:
        return self


def _capability(domain: bytes, digest: str) -> _ArtifactCapability:
    return _ArtifactCapability(domain, _sha(digest), _ARTIFACT_CAPABILITY_SEAL)


def _deep_mapping(value: Mapping[str, tuple[bytes, ...]]) -> Mapping[str, tuple[bytes, ...]]:
    require(type(value) in {dict, MappingProxyType}, ModelFailureCode.STOP_CONTRACT_BINDING)
    frozen: dict[str, tuple[bytes, ...]] = {}
    for key, rows in value.items():
        require(type(key) is str and type(rows) is tuple, ModelFailureCode.STOP_CONTRACT_BINDING)
        require(all(isinstance(row, bytes) for row in rows), ModelFailureCode.STOP_CONTRACT_BINDING)
        frozen[key] = tuple(rows)
    return MappingProxyType(frozen)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateEpisode:
    episode_bytes: bytes
    component_bytes: bytes
    batch: bytes
    cell: bytes
    dose_um: float
    x: Any
    z: Any | None = None
    m_raw: float | None = None
    structurally_evaluable: bool = True


@dataclass(frozen=True, slots=True, repr=False)
class PreActionEpisode:
    episode_bytes: bytes
    component_bytes: bytes
    batch: bytes
    cell: bytes
    dose_um: float
    x: Any
    px: float


@dataclass(frozen=True, slots=True, repr=False)
class FeatureManifest:
    feature_ids: tuple[bytes, ...]
    cells: tuple[bytes, ...]
    batches: tuple[bytes, ...]
    x_columns: tuple[bytes, ...]
    xz_columns: tuple[bytes, ...]
    acquisition_columns: tuple[bytes, ...]
    x_numeric_mask: tuple[bool, ...]
    xz_numeric_mask: tuple[bool, ...]
    acquisition_numeric_mask: tuple[bool, ...]
    category_blocks_x: Mapping[str, tuple[bytes, ...]]
    category_blocks_xz: Mapping[str, tuple[bytes, ...]]
    category_blocks_acquisition: Mapping[str, tuple[bytes, ...]]
    canonical_bytes: bytes = field(repr=False)
    sha256: str

    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(self._seal is _FEATURE_MANIFEST_SEAL, ModelFailureCode.STOP_CONTRACT_BINDING)
        for name in (
            "feature_ids",
            "cells",
            "batches",
            "x_columns",
            "xz_columns",
            "acquisition_columns",
            "x_numeric_mask",
            "xz_numeric_mask",
            "acquisition_numeric_mask",
        ):
            require(type(getattr(self, name)) is tuple, ModelFailureCode.STOP_CONTRACT_BINDING)
        for name in (
            "feature_ids",
            "cells",
            "batches",
            "x_columns",
            "xz_columns",
            "acquisition_columns",
        ):
            require(
                all(isinstance(value, bytes) for value in getattr(self, name)),
                ModelFailureCode.STOP_CONTRACT_BINDING,
            )
        for name in (
            "x_numeric_mask",
            "xz_numeric_mask",
            "acquisition_numeric_mask",
        ):
            require(
                all(type(value) is bool for value in getattr(self, name)),
                ModelFailureCode.STOP_CONTRACT_BINDING,
            )
        require(isinstance(self.canonical_bytes, bytes), ModelFailureCode.STOP_CONTRACT_BINDING)
        require(hashlib.sha256(self.canonical_bytes).hexdigest() == self.sha256, ModelFailureCode.STOP_CONTRACT_BINDING)
        x_blocks = _deep_mapping(self.category_blocks_x)
        xz_blocks = _deep_mapping(self.category_blocks_xz)
        acquisition_blocks = _deep_mapping(self.category_blocks_acquisition)
        try:
            payload = json.loads(self.canonical_bytes.decode("ascii"))
        except (UnicodeError, json.JSONDecodeError):
            require(False, ModelFailureCode.STOP_CONTRACT_BINDING)
        expected = {
            "acquisition_columns_hex": [value.hex() for value in self.acquisition_columns],
            "acquisition_numeric_mask": list(self.acquisition_numeric_mask),
            "batches_hex": [value.hex() for value in self.batches],
            "category_blocks_acquisition": {key: [value.hex() for value in acquisition_blocks[key]] for key in sorted(acquisition_blocks)},
            "category_blocks_x": {key: [value.hex() for value in x_blocks[key]] for key in sorted(x_blocks)},
            "category_blocks_xz": {key: [value.hex() for value in xz_blocks[key]] for key in sorted(xz_blocks)},
            "cells_hex": [value.hex() for value in self.cells],
            "feature_ids_hex": [value.hex() for value in self.feature_ids],
            "protocol": "LINCS_LJP_GATE1_FEATURE_MANIFEST_V1_20260818",
            "x_columns_hex": [value.hex() for value in self.x_columns],
            "x_numeric_mask": list(self.x_numeric_mask),
            "xz_columns_hex": [value.hex() for value in self.xz_columns],
            "xz_numeric_mask": list(self.xz_numeric_mask),
        }
        require(type(payload) is dict and payload == expected, ModelFailureCode.STOP_CONTRACT_BINDING)
        object.__setattr__(self, "category_blocks_x", x_blocks)
        object.__setattr__(self, "category_blocks_xz", xz_blocks)
        object.__setattr__(self, "category_blocks_acquisition", acquisition_blocks)


@dataclass(frozen=True, slots=True, repr=False)
class BoundRuntime:
    reference: Any
    numpy: Any
    scipy: Any
    bindings: Mapping[str, str]
    environment_sha256: str
    parity_sha256: str


@dataclass(frozen=True, slots=True, repr=False)
class PrivateFit:
    model_id: str
    ridge_lambda: float
    fitted: Mapping[str, Any]
    manifest_sha256: str
    training_components: tuple[bytes, ...]
    training_stamp: PartitionStamp
    training_frame_stamp: FrameStamp
    fit_artifact_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(self._seal is _PRIVATE_FIT_SEAL, ModelFailureCode.STOP_CONTRACT_BINDING)
        _require_frozen_node(self.fitted)
        require(
            type(self.model_id) is str
            and self.model_id != ""
            and type(self.ridge_lambda) is float
            and math.isfinite(self.ridge_lambda)
            and type(self.training_components) is tuple
            and self.training_components == tuple(sorted(self.training_components))
            and len(self.training_components) == len(set(self.training_components))
            and self.training_frame_stamp.partition == self.training_stamp.partition
            and self.training_frame_stamp.partition_stamp.universe_sha256 == self.training_stamp.universe_sha256,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        if self.manifest_sha256 != "":
            _sha(self.manifest_sha256)
        expected = _private_fit_digest(
            self.model_id,
            self.ridge_lambda,
            self.fitted,
            self.manifest_sha256,
            self.training_components,
            self.training_stamp,
            self.training_frame_stamp,
        )
        require(
            self.fit_artifact_sha256 == expected
            and self._capability.domain == _FIT_DOMAIN
            and self._capability.sha256 == expected,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )


def _private_fit_digest(
    model_id: str,
    ridge_lambda: float,
    fitted: Mapping[str, Any],
    manifest_sha256: str,
    training_components: tuple[bytes, ...],
    training_stamp: PartitionStamp,
    training_frame_stamp: FrameStamp,
) -> str:
    payload = bytearray(_FIT_DOMAIN)
    payload.extend(_lp(model_id.encode("utf-8")))
    payload.extend(struct.pack(">d", ridge_lambda))
    payload.extend(_lp(manifest_sha256.encode("ascii")))
    payload.extend(_u32(len(training_components)))
    for component in training_components:
        payload.extend(_lp(component))
    payload.extend(_lp(_stamp_bytes(training_stamp)))
    payload.extend(_lp(_frame_bytes(training_frame_stamp)))
    payload.extend(_lp(_node_bytes(fitted)))
    return hashlib.sha256(bytes(payload)).hexdigest()


def _make_private_fit(
    model_id: str,
    ridge_lambda: float,
    fitted: Mapping[str, Any],
    manifest_sha256: str,
    training_components: tuple[bytes, ...],
    training_stamp: PartitionStamp,
    training_frame_stamp: FrameStamp,
) -> PrivateFit:
    require(type(fitted) in {dict, MappingProxyType}, ModelFailureCode.STOP_CONTRACT_BINDING)
    frozen = _freeze_node(fitted)
    require(type(frozen) is MappingProxyType, ModelFailureCode.STOP_CONTRACT_BINDING)
    required = {
        "arrays",
        "artifact_bytes",
        "artifact_sha256",
        "header",
        "row_episode_bytes_sorted",
        "training_predictions_sorted",
    }
    require(set(frozen) == required, ModelFailureCode.STOP_CONTRACT_BINDING)
    internal_bytes = frozen["artifact_bytes"]
    internal_sha = frozen["artifact_sha256"]
    require(
        type(internal_bytes) is bytes
        and type(internal_sha) is str
        and hashlib.sha256(internal_bytes).hexdigest() == internal_sha,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    training_episodes = frozen["row_episode_bytes_sorted"]
    require(
        type(training_episodes) is tuple
        and training_episodes == tuple(sorted(training_episodes))
        and len(training_episodes) == len(set(training_episodes)),
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    if "DERIVED_CV" not in training_stamp.provenance:
        require(
            training_frame_stamp.frame_kind == "PRIMARY"
            and training_frame_stamp.partition_stamp == training_stamp
            and training_frame_stamp.record_count == len(training_episodes),
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        recomputed = episode_frame_sha256(
            frame_id=training_frame_stamp.frame_id,
            partition=training_stamp.partition,
            data_contract_sha256=training_stamp.data_contract_sha256,
            model_contract_sha256=training_stamp.model_contract_sha256,
            source_manifest_sha256=training_stamp.source_manifest_sha256,
            plan_sha256=training_stamp.plan_sha256,
            retained_frame_sha256=training_stamp.retained_frame_sha256,
            component_set_digest=training_stamp.component_set_sha256,
            component_count=training_stamp.component_count,
            episodes=training_episodes,
        )
        require(recomputed == training_frame_stamp.frame_sha256, ModelFailureCode.STOP_CONTRACT_BINDING)
    digest = _private_fit_digest(
        model_id,
        float(ridge_lambda),
        frozen,
        manifest_sha256,
        training_components,
        training_stamp,
        training_frame_stamp,
    )
    return PrivateFit(
        model_id,
        float(ridge_lambda),
        frozen,
        manifest_sha256,
        training_components,
        training_stamp,
        training_frame_stamp,
        digest,
        _capability(_FIT_DOMAIN, digest),
        _PRIVATE_FIT_SEAL,
    )


def _reference_fitted(fit: PrivateFit) -> dict[str, Any]:
    require(type(fit) is PrivateFit and fit._seal is _PRIVATE_FIT_SEAL, ModelFailureCode.STOP_CONTRACT_BINDING)
    fit.__post_init__()
    result = dict(fit.fitted)
    result["header"] = _thaw_header(fit.fitted["header"])
    return result


@dataclass(frozen=True, slots=True, repr=False)
class OutcomeModelPair:
    px: PrivateFit
    pxz: PrivateFit
    model_pair_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(
            self._seal is _MODEL_PAIR_SEAL
            and self.px.model_id == "OUTCOME_PX"
            and self.pxz.model_id == "OUTCOME_PXZ"
            and self.px.training_stamp == self.pxz.training_stamp
            and self.px.training_frame_stamp == self.pxz.training_frame_stamp
            and self.px.manifest_sha256 == self.pxz.manifest_sha256,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        digest = hashlib.sha256(
            _MODEL_PAIR_DOMAIN
            + bytes.fromhex(self.px.fit_artifact_sha256)
            + bytes.fromhex(self.pxz.fit_artifact_sha256)
        ).hexdigest()
        require(
            self.model_pair_sha256 == digest
            and self._capability.domain == _MODEL_PAIR_DOMAIN
            and self._capability.sha256 == digest,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )


def _make_outcome_model_pair(px: PrivateFit, pxz: PrivateFit) -> OutcomeModelPair:
    digest = hashlib.sha256(
        _MODEL_PAIR_DOMAIN
        + bytes.fromhex(px.fit_artifact_sha256)
        + bytes.fromhex(pxz.fit_artifact_sha256)
    ).hexdigest()
    return OutcomeModelPair(px, pxz, digest, _capability(_MODEL_PAIR_DOMAIN, digest), _MODEL_PAIR_SEAL)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateOutcomePredictions:
    px: Mapping[bytes, float]
    pxz: Mapping[bytes, float]
    episode_bytes: tuple[bytes, ...]
    frame_stamp: FrameStamp
    manifest_sha256: str
    model_pair_sha256: str
    px_fit_artifact_sha256: str
    pxz_fit_artifact_sha256: str
    prediction_artifact_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(self._seal is _OUTCOME_PREDICTION_SEAL, ModelFailureCode.STOP_CONTRACT_BINDING)
        episodes = tuple(sorted(self.episode_bytes))
        require(
            episodes == self.episode_bytes
            and len(episodes) == len(set(episodes))
            and set(self.px) == set(episodes) == set(self.pxz),
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        require(type(self.px) is MappingProxyType and type(self.pxz) is MappingProxyType, ModelFailureCode.STOP_CONTRACT_BINDING)
        expected = _outcome_prediction_digest(
            self.px,
            self.pxz,
            self.episode_bytes,
            self.frame_stamp,
            self.manifest_sha256,
            self.model_pair_sha256,
            self.px_fit_artifact_sha256,
            self.pxz_fit_artifact_sha256,
        )
        require(
            self.prediction_artifact_sha256 == expected
            and self._capability.domain == _PREDICTION_DOMAIN
            and self._capability.sha256 == expected,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )

    @property
    def partition_stamp(self) -> PartitionStamp:
        return self.frame_stamp.partition_stamp


def _outcome_prediction_digest(
    px: Mapping[bytes, float],
    pxz: Mapping[bytes, float],
    episodes: tuple[bytes, ...],
    frame_stamp: FrameStamp,
    manifest_sha256: str,
    model_pair_sha256: str,
    px_fit_artifact_sha256: str,
    pxz_fit_artifact_sha256: str,
) -> str:
    require(set(px) == set(episodes) == set(pxz), ModelFailureCode.STOP_CONTRACT_BINDING)
    payload = bytearray(_PREDICTION_DOMAIN + b"OUTCOME\x00")
    payload.extend(_lp(_frame_bytes(frame_stamp)))
    for digest in (manifest_sha256, model_pair_sha256, px_fit_artifact_sha256, pxz_fit_artifact_sha256):
        payload.extend(bytes.fromhex(_sha(digest)))
    payload.extend(_lp(_float_map_bytes(px)))
    payload.extend(_lp(_float_map_bytes(pxz)))
    return hashlib.sha256(bytes(payload)).hexdigest()


def _make_outcome_predictions(
    px: Mapping[bytes, float],
    pxz: Mapping[bytes, float],
    frame_stamp: FrameStamp,
    manifest_sha256: str,
    models: OutcomeModelPair,
) -> PrivateOutcomePredictions:
    frozen_px = MappingProxyType({key: float(px[key]) for key in sorted(px)})
    frozen_pxz = MappingProxyType({key: float(pxz[key]) for key in sorted(pxz)})
    episodes = tuple(sorted(frozen_px))
    digest = _outcome_prediction_digest(
        frozen_px,
        frozen_pxz,
        episodes,
        frame_stamp,
        manifest_sha256,
        models.model_pair_sha256,
        models.px.fit_artifact_sha256,
        models.pxz.fit_artifact_sha256,
    )
    return PrivateOutcomePredictions(
        frozen_px,
        frozen_pxz,
        episodes,
        frame_stamp,
        manifest_sha256,
        models.model_pair_sha256,
        models.px.fit_artifact_sha256,
        models.pxz.fit_artifact_sha256,
        digest,
        _capability(_PREDICTION_DOMAIN, digest),
        _OUTCOME_PREDICTION_SEAL,
    )


@dataclass(frozen=True, slots=True, repr=False)
class PrivateXOnlyPredictions:
    rows: tuple[PreActionEpisode, ...]
    px: Mapping[bytes, float]
    episode_bytes: tuple[bytes, ...]
    frame_stamp: FrameStamp
    manifest_sha256: str
    model_pair_sha256: str
    px_fit_artifact_sha256: str
    prediction_artifact_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(
            self._seal is _X_ONLY_PREDICTION_SEAL
            and type(self.rows) is tuple
            and type(self.px) is MappingProxyType
            and self.episode_bytes == tuple(sorted(self.episode_bytes))
            and len(self.episode_bytes) == len(set(self.episode_bytes))
            and set(self.px) == set(self.episode_bytes)
            and {row.episode_bytes for row in self.rows} == set(self.episode_bytes)
            and self.frame_stamp.record_count == len(self.rows),
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        for row in self.rows:
            _require_frozen_node(row.x)
            require(type(row.px) is float and self.px[row.episode_bytes] == row.px, ModelFailureCode.STOP_CONTRACT_BINDING)
        expected = _x_prediction_digest(
            self.rows,
            self.px,
            self.frame_stamp,
            self.manifest_sha256,
            self.model_pair_sha256,
            self.px_fit_artifact_sha256,
        )
        require(
            self.prediction_artifact_sha256 == expected
            and self._capability.domain == _PREDICTION_DOMAIN
            and self._capability.sha256 == expected,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )

    @property
    def partition_stamp(self) -> PartitionStamp:
        return self.frame_stamp.partition_stamp


def _x_prediction_digest(
    rows: tuple[PreActionEpisode, ...],
    px: Mapping[bytes, float],
    frame_stamp: FrameStamp,
    manifest_sha256: str,
    model_pair_sha256: str,
    px_fit_artifact_sha256: str,
) -> str:
    payload = bytearray(_PREDICTION_DOMAIN + b"X_ONLY\x00")
    payload.extend(_lp(_frame_bytes(frame_stamp)))
    for digest in (manifest_sha256, model_pair_sha256, px_fit_artifact_sha256):
        payload.extend(bytes.fromhex(_sha(digest)))
    payload.extend(_lp(_float_map_bytes(px)))
    payload.extend(_u32(len(rows)))
    for row in sorted(rows, key=lambda item: item.episode_bytes):
        payload.extend(_lp(row.episode_bytes))
        payload.extend(_lp(row.component_bytes))
        payload.extend(_lp(row.batch))
        payload.extend(_lp(row.cell))
        payload.extend(struct.pack(">d", row.dose_um))
        payload.extend(_lp(_node_bytes(row.x)))
    return hashlib.sha256(bytes(payload)).hexdigest()


def _make_x_only_predictions(
    rows: tuple[PreActionEpisode, ...],
    frame_stamp: FrameStamp,
    manifest_sha256: str,
    models: OutcomeModelPair,
) -> PrivateXOnlyPredictions:
    frozen_rows = tuple(
        PreActionEpisode(
            row.episode_bytes,
            row.component_bytes,
            row.batch,
            row.cell,
            float(row.dose_um),
            _freeze_node(row.x),
            float(row.px),
        )
        for row in rows
    )
    px = MappingProxyType({row.episode_bytes: row.px for row in sorted(frozen_rows, key=lambda item: item.episode_bytes)})
    episodes = tuple(sorted(px))
    digest = _x_prediction_digest(
        frozen_rows,
        px,
        frame_stamp,
        manifest_sha256,
        models.model_pair_sha256,
        models.px.fit_artifact_sha256,
    )
    return PrivateXOnlyPredictions(
        frozen_rows,
        px,
        episodes,
        frame_stamp,
        manifest_sha256,
        models.model_pair_sha256,
        models.px.fit_artifact_sha256,
        digest,
        _capability(_PREDICTION_DOMAIN, digest),
        _X_ONLY_PREDICTION_SEAL,
    )


@dataclass(frozen=True, slots=True, repr=False)
class CalibrationResult:
    acquisition_fit: PrivateFit
    threshold: float
    threshold_index: int
    nested_oof_scores: Mapping[bytes, float]
    private_candidate_rows: tuple[Mapping[str, Any], ...]
    calibration_stamp: PartitionStamp
    calibration_frame_stamp: FrameStamp
    outcome_model_pair_sha256: str
    rule_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        from .constants import THRESHOLDS

        require(
            self._seal is _CALIBRATION_RESULT_SEAL
            and type(self.threshold) is float
            and type(self.threshold_index) is int
            and 0 <= self.threshold_index < len(THRESHOLDS)
            and self.threshold == THRESHOLDS[self.threshold_index]
            and type(self.nested_oof_scores) is MappingProxyType
            and type(self.private_candidate_rows) is tuple
            and all(type(row) is MappingProxyType for row in self.private_candidate_rows)
            and self.acquisition_fit.training_stamp == self.calibration_stamp
            and self.acquisition_fit.training_frame_stamp == self.calibration_frame_stamp
            and self.acquisition_fit.manifest_sha256 != ""
            and self.calibration_frame_stamp.frame_kind == "PRIMARY"
            and self.calibration_frame_stamp.partition == "CALIBRATION",
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        expected = _calibration_rule_digest(
            self.acquisition_fit,
            self.threshold,
            self.threshold_index,
            self.nested_oof_scores,
            self.private_candidate_rows,
            self.calibration_stamp,
            self.calibration_frame_stamp,
            self.outcome_model_pair_sha256,
        )
        require(
            self.rule_sha256 == expected
            and self._capability.domain == _CALIBRATION_RULE_DOMAIN
            and self._capability.sha256 == expected,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )


@dataclass(frozen=True, slots=True, repr=False)
class CalibrationNoRuleResult:
    """Sealed development outcome retained when all 29 rules are ineligible."""

    nested_oof_scores: Mapping[bytes, float]
    private_candidate_rows: tuple[Mapping[str, Any], ...]
    screen_summary: Mapping[str, bool]
    calibration_stamp: PartitionStamp
    calibration_frame_stamp: FrameStamp
    outcome_model_pair_sha256: str
    manifest_sha256: str
    numerical_profile_sha256: str
    no_rule_artifact_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        expected_keys = {
            "candidate_set_evaluated",
            "any_candidate_passed_activated_component_screen",
            "any_candidate_passed_activation_fraction_screen",
            "any_candidate_passed_fdp_screen",
            "any_candidate_passed_value_screen",
            "any_candidate_passed_action_distribution_screen",
            "any_candidate_passed_all_screens",
        }
        require(
            self._seal is _CALIBRATION_NO_RULE_SEAL
            and type(self.nested_oof_scores) is MappingProxyType
            and type(self.private_candidate_rows) is tuple
            and len(self.private_candidate_rows) == 29
            and all(type(row) is MappingProxyType for row in self.private_candidate_rows)
            and type(self.screen_summary) is MappingProxyType
            and set(self.screen_summary) == expected_keys
            and all(type(value) is bool for value in self.screen_summary.values())
            and self.screen_summary["candidate_set_evaluated"] is True
            and self.screen_summary["any_candidate_passed_all_screens"] is False
            and all(row.get("eligible") is False for row in self.private_candidate_rows)
            and self.calibration_frame_stamp.frame_kind == "PRIMARY"
            and self.calibration_frame_stamp.partition == "CALIBRATION"
            and self.calibration_frame_stamp.partition_stamp == self.calibration_stamp,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        for digest in (
            self.outcome_model_pair_sha256,
            self.manifest_sha256,
            self.numerical_profile_sha256,
        ):
            _sha(digest)
        expected = _calibration_no_rule_digest(
            self.nested_oof_scores,
            self.private_candidate_rows,
            self.screen_summary,
            self.calibration_stamp,
            self.calibration_frame_stamp,
            self.outcome_model_pair_sha256,
            self.manifest_sha256,
            self.numerical_profile_sha256,
        )
        require(
            self.no_rule_artifact_sha256 == expected
            and self._capability.domain == _CALIBRATION_NO_RULE_DOMAIN
            and self._capability.sha256 == expected,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )


def _calibration_no_rule_digest(
    nested_oof_scores: Mapping[bytes, float],
    candidate_rows: tuple[Mapping[str, Any], ...],
    screen_summary: Mapping[str, bool],
    calibration_stamp: PartitionStamp,
    calibration_frame_stamp: FrameStamp,
    outcome_model_pair_sha256: str,
    manifest_sha256: str,
    numerical_profile_sha256: str,
) -> str:
    payload = bytearray(_CALIBRATION_NO_RULE_DOMAIN)
    payload.extend(bytes.fromhex(_sha(outcome_model_pair_sha256)))
    payload.extend(bytes.fromhex(_sha(manifest_sha256)))
    payload.extend(bytes.fromhex(_sha(numerical_profile_sha256)))
    payload.extend(_lp(_stamp_bytes(calibration_stamp)))
    payload.extend(_lp(_frame_bytes(calibration_frame_stamp)))
    payload.extend(_lp(_float_map_bytes(nested_oof_scores)))
    payload.extend(_lp(_node_bytes(candidate_rows)))
    payload.extend(_lp(_node_bytes(screen_summary)))
    return hashlib.sha256(bytes(payload)).hexdigest()


def _make_calibration_no_rule_result(
    nested_oof_scores: Mapping[bytes, float],
    private_candidate_rows: tuple[Mapping[str, Any], ...],
    screen_summary: Mapping[str, bool],
    calibration_stamp: PartitionStamp,
    calibration_frame_stamp: FrameStamp,
    outcome_models: OutcomeModelPair,
    manifest_sha256: str,
    numerical_profile_sha256: str,
) -> CalibrationNoRuleResult:
    frozen_scores = MappingProxyType(
        {key: float(nested_oof_scores[key]) for key in sorted(nested_oof_scores)}
    )
    frozen_candidates = tuple(_freeze_node(dict(row)) for row in private_candidate_rows)
    frozen_summary = _freeze_node(dict(screen_summary))
    require(
        all(type(row) is MappingProxyType for row in frozen_candidates)
        and type(frozen_summary) is MappingProxyType,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    digest = _calibration_no_rule_digest(
        frozen_scores,
        frozen_candidates,
        frozen_summary,
        calibration_stamp,
        calibration_frame_stamp,
        outcome_models.model_pair_sha256,
        manifest_sha256,
        numerical_profile_sha256,
    )
    return CalibrationNoRuleResult(
        frozen_scores,
        frozen_candidates,
        frozen_summary,
        calibration_stamp,
        calibration_frame_stamp,
        outcome_models.model_pair_sha256,
        manifest_sha256,
        numerical_profile_sha256,
        digest,
        _capability(_CALIBRATION_NO_RULE_DOMAIN, digest),
        _CALIBRATION_NO_RULE_SEAL,
    )


def _calibration_rule_digest(
    acquisition_fit: PrivateFit,
    threshold: float,
    threshold_index: int,
    nested_oof_scores: Mapping[bytes, float],
    candidate_rows: tuple[Mapping[str, Any], ...],
    calibration_stamp: PartitionStamp,
    calibration_frame_stamp: FrameStamp,
    outcome_model_pair_sha256: str,
) -> str:
    from .constants import THRESHOLDS

    payload = bytearray(_CALIBRATION_RULE_DOMAIN)
    payload.extend(bytes.fromhex(acquisition_fit.fit_artifact_sha256))
    payload.extend(bytes.fromhex(_sha(outcome_model_pair_sha256)))
    payload.extend(bytes.fromhex(_sha(acquisition_fit.manifest_sha256)))
    payload.extend(_u32(threshold_index))
    payload.extend(struct.pack(">d", threshold))
    payload.extend(hashlib.sha256(b"".join(struct.pack(">d", value) for value in THRESHOLDS)).digest())
    payload.extend(_lp(_stamp_bytes(calibration_stamp)))
    payload.extend(_lp(_frame_bytes(calibration_frame_stamp)))
    payload.extend(_lp(_float_map_bytes(nested_oof_scores)))
    payload.extend(_lp(_node_bytes(candidate_rows)))
    return hashlib.sha256(bytes(payload)).hexdigest()


def _make_calibration_result(
    acquisition_fit: PrivateFit,
    threshold: float,
    threshold_index: int,
    nested_oof_scores: Mapping[bytes, float],
    private_candidate_rows: tuple[Mapping[str, Any], ...],
    calibration_stamp: PartitionStamp,
    calibration_frame_stamp: FrameStamp,
    outcome_models: OutcomeModelPair,
) -> CalibrationResult:
    frozen_scores = MappingProxyType({key: float(nested_oof_scores[key]) for key in sorted(nested_oof_scores)})
    frozen_candidates = tuple(_freeze_node(dict(row)) for row in private_candidate_rows)
    require(all(type(row) is MappingProxyType for row in frozen_candidates), ModelFailureCode.STOP_CONTRACT_BINDING)
    digest = _calibration_rule_digest(
        acquisition_fit,
        float(threshold),
        threshold_index,
        frozen_scores,
        frozen_candidates,
        calibration_stamp,
        calibration_frame_stamp,
        outcome_models.model_pair_sha256,
    )
    return CalibrationResult(
        acquisition_fit,
        float(threshold),
        threshold_index,
        frozen_scores,
        frozen_candidates,
        calibration_stamp,
        calibration_frame_stamp,
        outcome_models.model_pair_sha256,
        digest,
        _capability(_CALIBRATION_RULE_DOMAIN, digest),
        _CALIBRATION_RESULT_SEAL,
    )


@dataclass(frozen=True, slots=True, repr=False)
class ActionMapArtifact:
    serialized: bytes
    sha256: str
    record_count: int
    selected_count: int


@dataclass(frozen=True, slots=True, repr=False)
class ActionProvenance:
    source_kind: str
    rule_sha256: str
    prediction_artifact_sha256: str
    fit_artifact_sha256: str
    manifest_sha256: str
    threshold_index: int
    threshold_value: float | None
    frame_sha256: str
    provenance_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(
            self._seal is _ACTION_PROVENANCE_SEAL
            and self.source_kind in {
                "SEALED_CALIBRATION_X_ONLY",
                "COMPARATOR_PREOUTCOME",
                "SYNTHETIC_TEST_ONLY",
            }
            and type(self.threshold_index) is int
            and (self.threshold_value is None or (type(self.threshold_value) is float and math.isfinite(self.threshold_value))),
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        expected = _action_provenance_digest(
            self.source_kind,
            self.rule_sha256,
            self.prediction_artifact_sha256,
            self.fit_artifact_sha256,
            self.manifest_sha256,
            self.threshold_index,
            self.threshold_value,
            self.frame_sha256,
        )
        require(
            self.provenance_sha256 == expected
            and self._capability.domain == _ACTION_PROVENANCE_DOMAIN
            and self._capability.sha256 == expected,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )


def _action_provenance_digest(
    source_kind: str,
    rule_sha256: str,
    prediction_artifact_sha256: str,
    fit_artifact_sha256: str,
    manifest_sha256: str,
    threshold_index: int,
    threshold_value: float | None,
    frame_sha256: str,
) -> str:
    payload = bytearray(_ACTION_PROVENANCE_DOMAIN)
    payload.extend(_lp(source_kind.encode("ascii")))
    for digest in (rule_sha256, prediction_artifact_sha256, fit_artifact_sha256, manifest_sha256, frame_sha256):
        payload.extend(bytes.fromhex(_sha(digest)))
    payload.extend(_lp(str(threshold_index).encode("ascii")))
    payload.extend(b"NONE" if threshold_value is None else struct.pack(">d", threshold_value))
    return hashlib.sha256(bytes(payload)).hexdigest()


def _make_action_provenance(
    *,
    source_kind: str,
    rule_sha256: str,
    prediction_artifact_sha256: str,
    fit_artifact_sha256: str,
    manifest_sha256: str,
    threshold_index: int,
    threshold_value: float | None,
    frame_sha256: str,
) -> ActionProvenance:
    digest = _action_provenance_digest(
        source_kind,
        rule_sha256,
        prediction_artifact_sha256,
        fit_artifact_sha256,
        manifest_sha256,
        threshold_index,
        threshold_value,
        frame_sha256,
    )
    return ActionProvenance(
        source_kind,
        rule_sha256,
        prediction_artifact_sha256,
        fit_artifact_sha256,
        manifest_sha256,
        threshold_index,
        threshold_value,
        frame_sha256,
        digest,
        _capability(_ACTION_PROVENANCE_DOMAIN, digest),
        _ACTION_PROVENANCE_SEAL,
    )


@dataclass(frozen=True, slots=True, repr=False)
class PrivateActionResult:
    scores: Mapping[bytes, float]
    actions: Mapping[bytes, bool]
    artifact: ActionMapArtifact
    frame_stamp: FrameStamp
    provenance: ActionProvenance
    score_map_sha256: str
    action_result_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(
            self._seal is _ACTION_RESULT_SEAL
            and type(self.scores) is MappingProxyType
            and type(self.actions) is MappingProxyType
            and set(self.scores) == set(self.actions)
            and all(type(value) is bool for value in self.actions.values())
            and self.provenance.frame_sha256 == self.frame_stamp.frame_sha256,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        expected_scores = hashlib.sha256(_float_map_bytes(self.scores)).hexdigest()
        expected = hashlib.sha256(
            _ACTION_RESULT_DOMAIN
            + bytes.fromhex(self.artifact.sha256)
            + bytes.fromhex(expected_scores)
            + bytes.fromhex(self.provenance.provenance_sha256)
            + _frame_bytes(self.frame_stamp)
        ).hexdigest()
        require(
            self.score_map_sha256 == expected_scores
            and self.action_result_sha256 == expected
            and self._capability.domain == _ACTION_RESULT_DOMAIN
            and self._capability.sha256 == expected,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )


def _make_action_result(
    scores: Mapping[bytes, float],
    actions: Mapping[bytes, bool],
    artifact: ActionMapArtifact,
    frame_stamp: FrameStamp,
    provenance: ActionProvenance,
) -> PrivateActionResult:
    frozen_scores = MappingProxyType({key: float(scores[key]) for key in sorted(scores)})
    frozen_actions = MappingProxyType({key: actions[key] for key in sorted(actions)})
    score_sha = hashlib.sha256(_float_map_bytes(frozen_scores)).hexdigest()
    digest = hashlib.sha256(
        _ACTION_RESULT_DOMAIN
        + bytes.fromhex(artifact.sha256)
        + bytes.fromhex(score_sha)
        + bytes.fromhex(provenance.provenance_sha256)
        + _frame_bytes(frame_stamp)
    ).hexdigest()
    return PrivateActionResult(
        frozen_scores,
        frozen_actions,
        artifact,
        frame_stamp,
        provenance,
        score_sha,
        digest,
        _capability(_ACTION_RESULT_DOMAIN, digest),
        _ACTION_RESULT_SEAL,
    )


@dataclass(frozen=True, slots=True, repr=False)
class ComparatorModelBundle:
    x_error_fit: PrivateFit
    metadata_gain_fit: PrivateFit
    x_error_oof_scores: Mapping[bytes, float]
    metadata_gain_oof_scores: Mapping[bytes, float]
    x_norm_mean: Any
    x_norm_scale: Any
    learn_stamp: PartitionStamp
    calibration_stamp: PartitionStamp
    complete_calibration_counterfactuals: bool
    rule_manifest_sha256: str
    bundle_artifact_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(
            self._seal is _COMPARATOR_BUNDLE_SEAL
            and type(self.x_error_oof_scores) is MappingProxyType
            and type(self.metadata_gain_oof_scores) is MappingProxyType
            and _is_array(self.x_norm_mean)
            and _is_array(self.x_norm_scale)
            and self.x_norm_mean.flags.writeable is False
            and self.x_norm_scale.flags.writeable is False
            and type(self.complete_calibration_counterfactuals) is bool,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        _sha(self.rule_manifest_sha256)
        expected = _comparator_bundle_digest(
            self.x_error_fit,
            self.metadata_gain_fit,
            self.x_error_oof_scores,
            self.metadata_gain_oof_scores,
            self.x_norm_mean,
            self.x_norm_scale,
            self.learn_stamp,
            self.calibration_stamp,
            self.complete_calibration_counterfactuals,
            self.rule_manifest_sha256,
        )
        require(
            self.bundle_artifact_sha256 == expected
            and self._capability.domain == _COMPARATOR_BUNDLE_DOMAIN
            and self._capability.sha256 == expected,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )


def _comparator_bundle_digest(
    x_error_fit: PrivateFit,
    metadata_gain_fit: PrivateFit,
    x_error_oof_scores: Mapping[bytes, float],
    metadata_gain_oof_scores: Mapping[bytes, float],
    x_norm_mean: Any,
    x_norm_scale: Any,
    learn_stamp: PartitionStamp,
    calibration_stamp: PartitionStamp,
    complete_calibration_counterfactuals: bool,
    rule_manifest_sha256: str,
) -> str:
    payload = bytearray(_COMPARATOR_BUNDLE_DOMAIN)
    payload.extend(bytes.fromhex(x_error_fit.fit_artifact_sha256))
    payload.extend(bytes.fromhex(metadata_gain_fit.fit_artifact_sha256))
    payload.extend(_lp(_float_map_bytes(x_error_oof_scores)))
    payload.extend(_lp(_float_map_bytes(metadata_gain_oof_scores)))
    payload.extend(_lp(_node_bytes(x_norm_mean)))
    payload.extend(_lp(_node_bytes(x_norm_scale)))
    payload.extend(_lp(_stamp_bytes(learn_stamp)))
    payload.extend(_lp(_stamp_bytes(calibration_stamp)))
    payload.extend(b"\x01" if complete_calibration_counterfactuals else b"\x00")
    payload.extend(bytes.fromhex(_sha(rule_manifest_sha256)))
    return hashlib.sha256(bytes(payload)).hexdigest()


def _make_comparator_model_bundle(
    x_error_fit: PrivateFit,
    metadata_gain_fit: PrivateFit,
    x_error_oof_scores: Mapping[bytes, float],
    metadata_gain_oof_scores: Mapping[bytes, float],
    x_norm_mean: Any,
    x_norm_scale: Any,
    learn_stamp: PartitionStamp,
    calibration_stamp: PartitionStamp,
    complete_calibration_counterfactuals: bool,
    rule_manifest_sha256: str,
) -> ComparatorModelBundle:
    x_error_oof = MappingProxyType(
        {key: float(x_error_oof_scores[key]) for key in sorted(x_error_oof_scores)}
    )
    metadata_oof = MappingProxyType(
        {
            key: float(metadata_gain_oof_scores[key])
            for key in sorted(metadata_gain_oof_scores)
        }
    )
    frozen_mean = _freeze_node(x_norm_mean)
    frozen_scale = _freeze_node(x_norm_scale)
    digest = _comparator_bundle_digest(
        x_error_fit,
        metadata_gain_fit,
        x_error_oof,
        metadata_oof,
        frozen_mean,
        frozen_scale,
        learn_stamp,
        calibration_stamp,
        complete_calibration_counterfactuals,
        rule_manifest_sha256,
    )
    return ComparatorModelBundle(
        x_error_fit,
        metadata_gain_fit,
        x_error_oof,
        metadata_oof,
        frozen_mean,
        frozen_scale,
        learn_stamp,
        calibration_stamp,
        complete_calibration_counterfactuals,
        rule_manifest_sha256,
        digest,
        _capability(_COMPARATOR_BUNDLE_DOMAIN, digest),
        _COMPARATOR_BUNDLE_SEAL,
    )


@dataclass(frozen=True, slots=True, repr=False)
class ActionManifest:
    method_id: str
    applicability: str
    rule_manifest_sha256: str
    action_map_sha256: str
    action_result_sha256: str
    manifest_sha256: str


@dataclass(frozen=True, slots=True, repr=False)
class RegisteredAction:
    method_id: str
    applicability: str
    action: PrivateActionResult
    manifest: ActionManifest


@dataclass(frozen=True, slots=True, repr=False)
class PreOutcomeActionRegistry:
    records: Mapping[str, RegisteredAction]
    registry_sha256: str
    frame_stamp: FrameStamp
    calibration_rule_sha256: str
    model_pair_sha256: str
    prediction_artifact_sha256: str
    oracle_status: str
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(self._seal is _ACTION_REGISTRY_SEAL, ModelFailureCode.STOP_CONTRACT_BINDING)
        require(type(self.records) in {dict, MappingProxyType}, ModelFailureCode.STOP_CONTRACT_BINDING)
        require(
            self.oracle_status == "DESCRIPTIVE_NOT_IMPLEMENTED"
            and "PRIMARY" in self.records
            and self.records["PRIMARY"].action.provenance.rule_sha256 == self.calibration_rule_sha256
            and self.records["PRIMARY"].action.provenance.prediction_artifact_sha256 == self.prediction_artifact_sha256,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        for digest in (
            self.registry_sha256,
            self.calibration_rule_sha256,
            self.model_pair_sha256,
            self.prediction_artifact_sha256,
        ):
            _sha(digest)
        object.__setattr__(self, "records", MappingProxyType(dict(self.records)))


def _json_sha(value: Mapping[str, object]) -> str:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError):
        require(False, ModelFailureCode.STOP_CONTRACT_BINDING)
    return hashlib.sha256(encoded).hexdigest()


def _validate_preoutcome_registry(registry: PreOutcomeActionRegistry) -> None:
    require(
        type(registry) is PreOutcomeActionRegistry
        and registry._seal is _ACTION_REGISTRY_SEAL
        and len(registry.records) == 110,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    registry.__post_init__()
    for key, record in registry.records.items():
        require(
            type(key) is str
            and type(record) is RegisteredAction
            and record.method_id == record.manifest.method_id
            and record.applicability == record.manifest.applicability
            and record.action.frame_stamp == registry.frame_stamp
            and record.action.artifact.sha256 == record.manifest.action_map_sha256
            and record.action.action_result_sha256 == record.manifest.action_result_sha256,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        record.action.__post_init__()
        expected_manifest = _json_sha(
            {
                "action_map_sha256": record.manifest.action_map_sha256,
                "action_result_sha256": record.manifest.action_result_sha256,
                "applicability": record.manifest.applicability,
                "frame_id_hex": registry.frame_stamp.frame_id.hex(),
                "method_id": record.manifest.method_id,
                "partition": registry.frame_stamp.partition,
                "rule_manifest_sha256": record.manifest.rule_manifest_sha256,
            }
        )
        require(expected_manifest == record.manifest.manifest_sha256, ModelFailureCode.STOP_CONTRACT_BINDING)
    expected_registry = _json_sha(
        {
            "calibration_rule_sha256": registry.calibration_rule_sha256,
            "frame_sha256": registry.frame_stamp.frame_sha256,
            "manifests": {
                key: registry.records[key].manifest.manifest_sha256
                for key in sorted(registry.records)
            },
            "model_pair_sha256": registry.model_pair_sha256,
            "oracle_status": registry.oracle_status,
            "partition": registry.frame_stamp.partition,
            "prediction_artifact_sha256": registry.prediction_artifact_sha256,
            "protocol": "LINCS_LJP_GATE1_PREOUTCOME_ACTION_REGISTRY_V1_20260818",
        }
    )
    require(expected_registry == registry.registry_sha256, ModelFailureCode.STOP_CONTRACT_BINDING)


@dataclass(frozen=True, slots=True, repr=False)
class EpisodeContribution:
    episode_bytes: bytes
    component_bytes: bytes
    batch: bytes
    cell: bytes
    action: bool
    evaluable: bool
    false_indicator: int
    gross_gain: float | None
    net_value: float


@dataclass(frozen=True, slots=True, repr=False)
class PrivateEvaluation:
    contributions: tuple[EpisodeContribution, ...]
    component_episode_counts: Mapping[bytes, int]
    component_selected_counts: Mapping[bytes, int]
    component_false_ratios: Mapping[bytes, float]
    component_values: Mapping[bytes, float]
    activated_components: int
    component_equal_activation_fraction: float
    fdp_mean: float
    fdp_ucb: float
    value_mean: float
    value_lcb: float
    technical_assessed: bool
    technical_pass: bool | None
    min_abs_contribution_fraction: float | None
    max_abs_contribution_fraction: float | None
    zero_absolute_contribution_denominator: bool | None
    zero_remaining_episode_component: bool | None
    frame_stamp: FrameStamp
    evaluation_artifact_sha256: str
    _capability: _ArtifactCapability = field(repr=False, compare=False)
    leave_one_group_out: Mapping[tuple[bytes, bytes], float] = field(default_factory=dict)
    registry_sha256: str | None = None
    method_id: str | None = None
    action_result_sha256: str | None = None
    prediction_artifact_sha256: str | None = None
    calibration_rule_sha256: str | None = None
    model_pair_sha256: str | None = None
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(self._seal is _EVALUATION_SEAL, ModelFailureCode.STOP_CONTRACT_BINDING)
        require(
            type(self.contributions) is tuple
            and len(self.contributions)
            == len({row.episode_bytes for row in self.contributions})
            and all(type(row) is EpisodeContribution for row in self.contributions)
            and all(
                type(value) is MappingProxyType
                for value in (
                    self.component_episode_counts,
                    self.component_selected_counts,
                    self.component_false_ratios,
                    self.component_values,
                    self.leave_one_group_out,
                )
            ),
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        commitments = (
            self.registry_sha256,
            self.method_id,
            self.action_result_sha256,
            self.prediction_artifact_sha256,
            self.calibration_rule_sha256,
            self.model_pair_sha256,
        )
        require(
            all(value is None for value in commitments)
            or all(value is not None for value in commitments),
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        if all(value is not None for value in commitments):
            require(type(self.method_id) is str and self.method_id != "", ModelFailureCode.STOP_CONTRACT_BINDING)
            for digest in (
                self.registry_sha256,
                self.action_result_sha256,
                self.prediction_artifact_sha256,
                self.calibration_rule_sha256,
                self.model_pair_sha256,
            ):
                _sha(digest)  # type: ignore[arg-type]
        diagnostics = (
            self.min_abs_contribution_fraction,
            self.max_abs_contribution_fraction,
            self.zero_absolute_contribution_denominator,
            self.zero_remaining_episode_component,
        )
        require(
            (
                not self.technical_assessed
                and self.technical_pass is None
                and all(value is None for value in diagnostics)
            )
            or (
                self.technical_assessed
                and type(self.technical_pass) is bool
                and type(self.min_abs_contribution_fraction) is float
                and type(self.max_abs_contribution_fraction) is float
                and 0.0 <= self.min_abs_contribution_fraction <= self.max_abs_contribution_fraction <= 1.0
                and type(self.zero_absolute_contribution_denominator) is bool
                and type(self.zero_remaining_episode_component) is bool
                and all(math.isfinite(value) for value in self.leave_one_group_out.values())
            ),
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )
        expected = _evaluation_digest(
            self.contributions,
            self.component_episode_counts,
            self.component_selected_counts,
            self.component_false_ratios,
            self.component_values,
            self.activated_components,
            self.component_equal_activation_fraction,
            self.fdp_mean,
            self.fdp_ucb,
            self.value_mean,
            self.value_lcb,
            self.technical_assessed,
            self.technical_pass,
            self.min_abs_contribution_fraction,
            self.max_abs_contribution_fraction,
            self.zero_absolute_contribution_denominator,
            self.zero_remaining_episode_component,
            self.frame_stamp,
            self.leave_one_group_out,
            self.registry_sha256,
            self.method_id,
            self.action_result_sha256,
            self.prediction_artifact_sha256,
            self.calibration_rule_sha256,
            self.model_pair_sha256,
        )
        require(
            self.evaluation_artifact_sha256 == expected
            and self._capability.domain == _EVALUATION_DOMAIN
            and self._capability.sha256 == expected,
            ModelFailureCode.STOP_CONTRACT_BINDING,
        )

    def safe_projection(self) -> dict[str, int | float | bool | None]:
        """Return only the aggregate fields permitted by the frozen contract."""
        zero_denominator = self.zero_absolute_contribution_denominator is True
        return {
            "activated_components": self.activated_components,
            "component_equal_activation_fraction": self.component_equal_activation_fraction,
            "fdp_mean": self.fdp_mean,
            "fdp_ucb": self.fdp_ucb,
            "value_mean": self.value_mean,
            "value_lcb": self.value_lcb,
            "technical_assessed": self.technical_assessed,
            "technical_pass": self.technical_pass,
            "min_abs_contribution_fraction": (
                None if zero_denominator else self.min_abs_contribution_fraction
            ),
            "max_abs_contribution_fraction": (
                None if zero_denominator else self.max_abs_contribution_fraction
            ),
            "zero_absolute_contribution_denominator": self.zero_absolute_contribution_denominator,
            "zero_remaining_episode_component": self.zero_remaining_episode_component,
        }

    def technical_diagnostics_projection(self) -> dict[str, int | float | bool | None]:
        """Project nullable diagnostics exactly as required by RETURN."""
        require(self.technical_assessed, ModelFailureCode.STOP_CONTRACT_BINDING)
        leave = tuple(self.leave_one_group_out.values())
        require(leave and all(math.isfinite(value) for value in leave), ModelFailureCode.STOP_CONTRACT_BINDING)
        zero_denominator = self.zero_absolute_contribution_denominator is True
        zero_remaining = self.zero_remaining_episode_component is True
        return {
            "groups_evaluated": len(leave),
            "absolute_contribution_share_min": (
                None if zero_denominator else self.min_abs_contribution_fraction
            ),
            "absolute_contribution_share_max": (
                None if zero_denominator else self.max_abs_contribution_fraction
            ),
            "leave_one_group_out_value_min": None if zero_remaining else min(leave),
            "leave_one_group_out_value_max": None if zero_remaining else max(leave),
            "zero_absolute_contribution_denominator": zero_denominator,
            "zero_remaining_episode_component": zero_remaining,
        }


def _evaluation_digest(
    contributions: tuple[EpisodeContribution, ...],
    component_episode_counts: Mapping[bytes, int],
    component_selected_counts: Mapping[bytes, int],
    component_false_ratios: Mapping[bytes, float],
    component_values: Mapping[bytes, float],
    activated_components: int,
    component_equal_activation_fraction: float,
    fdp_mean: float,
    fdp_ucb: float,
    value_mean: float,
    value_lcb: float,
    technical_assessed: bool,
    technical_pass: bool | None,
    min_abs_contribution_fraction: float | None,
    max_abs_contribution_fraction: float | None,
    zero_absolute_contribution_denominator: bool | None,
    zero_remaining_episode_component: bool | None,
    frame_stamp: FrameStamp,
    leave_one_group_out: Mapping[tuple[bytes, bytes], float],
    registry_sha256: str | None,
    method_id: str | None,
    action_result_sha256: str | None,
    prediction_artifact_sha256: str | None,
    calibration_rule_sha256: str | None,
    model_pair_sha256: str | None,
) -> str:
    contribution_rows = tuple(
        (
            row.episode_bytes,
            row.component_bytes,
            row.batch,
            row.cell,
            row.action,
            row.evaluable,
            row.false_indicator,
            row.gross_gain,
            row.net_value,
        )
        for row in sorted(contributions, key=lambda item: item.episode_bytes)
    )
    payload = {
        "action_result_sha256": action_result_sha256,
        "activated_components": activated_components,
        "calibration_rule_sha256": calibration_rule_sha256,
        "component_equal_activation_fraction": component_equal_activation_fraction,
        "component_episode_counts": {
            key.hex(): component_episode_counts[key]
            for key in sorted(component_episode_counts)
        },
        "component_false_ratios": {
            key.hex(): component_false_ratios[key]
            for key in sorted(component_false_ratios)
        },
        "component_selected_counts": {
            key.hex(): component_selected_counts[key]
            for key in sorted(component_selected_counts)
        },
        "component_values": {
            key.hex(): component_values[key] for key in sorted(component_values)
        },
        "contributions": contribution_rows,
        "fdp_mean": fdp_mean,
        "fdp_ucb": fdp_ucb,
        "leave_one_group_out": {
            f"{batch.hex()}:{cell.hex()}": leave_one_group_out[(batch, cell)]
            for batch, cell in sorted(leave_one_group_out)
        },
        "max_abs_contribution_fraction": max_abs_contribution_fraction,
        "method_id": method_id,
        "model_pair_sha256": model_pair_sha256,
        "min_abs_contribution_fraction": min_abs_contribution_fraction,
        "prediction_artifact_sha256": prediction_artifact_sha256,
        "registry_sha256": registry_sha256,
        "technical_assessed": technical_assessed,
        "technical_pass": technical_pass,
        "value_lcb": value_lcb,
        "value_mean": value_mean,
        "zero_absolute_contribution_denominator": zero_absolute_contribution_denominator,
        "zero_remaining_episode_component": zero_remaining_episode_component,
    }
    return hashlib.sha256(
        _EVALUATION_DOMAIN
        + _lp(_frame_bytes(frame_stamp))
        + _lp(_node_bytes(payload))
    ).hexdigest()


def _make_private_evaluation(
    *,
    contributions: tuple[EpisodeContribution, ...],
    component_episode_counts: Mapping[bytes, int],
    component_selected_counts: Mapping[bytes, int],
    component_false_ratios: Mapping[bytes, float],
    component_values: Mapping[bytes, float],
    activated_components: int,
    component_equal_activation_fraction: float,
    fdp_mean: float,
    fdp_ucb: float,
    value_mean: float,
    value_lcb: float,
    technical_assessed: bool,
    technical_pass: bool | None,
    min_abs_contribution_fraction: float | None,
    max_abs_contribution_fraction: float | None,
    zero_absolute_contribution_denominator: bool | None,
    zero_remaining_episode_component: bool | None,
    frame_stamp: FrameStamp,
    leave_one_group_out: Mapping[tuple[bytes, bytes], float],
    registry_sha256: str | None,
    method_id: str | None,
    action_result_sha256: str | None,
    prediction_artifact_sha256: str | None,
    calibration_rule_sha256: str | None,
    model_pair_sha256: str | None,
) -> PrivateEvaluation:
    counts = MappingProxyType(dict(component_episode_counts))
    selected = MappingProxyType(dict(component_selected_counts))
    ratios = MappingProxyType(dict(component_false_ratios))
    values = MappingProxyType(dict(component_values))
    leave = MappingProxyType(dict(leave_one_group_out))
    digest = _evaluation_digest(
        contributions,
        counts,
        selected,
        ratios,
        values,
        activated_components,
        component_equal_activation_fraction,
        fdp_mean,
        fdp_ucb,
        value_mean,
        value_lcb,
        technical_assessed,
        technical_pass,
        min_abs_contribution_fraction,
        max_abs_contribution_fraction,
        zero_absolute_contribution_denominator,
        zero_remaining_episode_component,
        frame_stamp,
        leave,
        registry_sha256,
        method_id,
        action_result_sha256,
        prediction_artifact_sha256,
        calibration_rule_sha256,
        model_pair_sha256,
    )
    return PrivateEvaluation(
        contributions,
        counts,
        selected,
        ratios,
        values,
        activated_components,
        component_equal_activation_fraction,
        fdp_mean,
        fdp_ucb,
        value_mean,
        value_lcb,
        technical_assessed,
        technical_pass,
        min_abs_contribution_fraction,
        max_abs_contribution_fraction,
        zero_absolute_contribution_denominator,
        zero_remaining_episode_component,
        frame_stamp,
        digest,
        _capability(_EVALUATION_DOMAIN, digest),
        leave,
        registry_sha256,
        method_id,
        action_result_sha256,
        prediction_artifact_sha256,
        calibration_rule_sha256,
        model_pair_sha256,
        _EVALUATION_SEAL,
    )
