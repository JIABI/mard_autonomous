"""Authenticated one-use adapter from the state/frame layer to the model layer.

The adapter accepts no caller-authored claim mapping.  A binding is an opaque
token registered against one live production stage lease and one sealed
official retained frame.  The exact frame commitments are recomputed both when
the token is minted and when it is consumed by ``gate1model``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from EXECUTION import state_machine as state_module
from gate1lib import frame_builder as frame_module
from gate1lib.gctx_reader import (
    RetainedFramePlanBinding,
    _RETAINED_FRAME_PLAN_SEAL,
)
from gate1model import authority as model_authority


_BINDING_TOKEN_SEAL = object()
_BINDING_PAIR_SEAL = object()


@dataclass(frozen=True, slots=True)
class _ScopePolicy:
    stage: str
    partition: str
    frame_kind: str
    required_labels: frozenset[tuple[str, str]]
    phase_class: str
    registry_required: bool


def _labels(partition: str, *timepoints: str) -> frozenset[tuple[str, str]]:
    return frozenset((partition, timepoint) for timepoint in timepoints)


_SCOPE_POLICIES: Mapping[str, _ScopePolicy] = MappingProxyType(
    {
        "LEARN_PRIMARY_FIT": _ScopePolicy(
            "DEVELOPMENT",
            "LEARN",
            "PRIMARY",
            _labels("LEARN", "X_3H_OUTCOME", "Z_24H_OUTCOME", "M_72H_OUTCOME"),
            "DEVELOPMENT_FIT",
            False,
        ),
        "CALIBRATION_PRIMARY_FIT": _ScopePolicy(
            "DEVELOPMENT",
            "CALIBRATION",
            "PRIMARY",
            _labels("CALIBRATION", "X_3H_OUTCOME", "Z_24H_OUTCOME", "M_72H_OUTCOME"),
            "DEVELOPMENT_FIT",
            False,
        ),
        "COMPARATOR_LEARN_PRIMARY_FIT": _ScopePolicy(
            "DEVELOPMENT",
            "LEARN",
            "PRIMARY",
            _labels("LEARN", "X_3H_OUTCOME", "Z_24H_OUTCOME", "M_72H_OUTCOME"),
            "DEVELOPMENT_FIT",
            False,
        ),
        "COMPARATOR_CALIBRATION_PRIMARY_FIT": _ScopePolicy(
            "DEVELOPMENT",
            "CALIBRATION",
            "PRIMARY",
            _labels("CALIBRATION", "X_3H_OUTCOME", "Z_24H_OUTCOME", "M_72H_OUTCOME"),
            "DEVELOPMENT_FIT",
            False,
        ),
        "CALIBRATION_PRIMARY_OUTCOME_PREDICTION": _ScopePolicy(
            "DEVELOPMENT",
            "CALIBRATION",
            "PRIMARY",
            _labels("CALIBRATION", "X_3H_OUTCOME", "Z_24H_OUTCOME", "M_72H_OUTCOME"),
            "DEVELOPMENT_FIT",
            False,
        ),
        "CERTIFICATION_PRIMARY_X_PREDICTION": _ScopePolicy(
            "SUPPORT",
            "CERTIFICATION",
            "PRIMARY",
            _labels("CERTIFICATION", "X_3H_DECISION", "DECISION_METADATA"),
            "PREOUTCOME_ACTION_GENERATION",
            False,
        ),
        "FINAL_LOCK_PRIMARY_X_PREDICTION": _ScopePolicy(
            "SUPPORT",
            "FINAL_LOCK",
            "PRIMARY",
            _labels("FINAL_LOCK", "X_3H_DECISION", "DECISION_METADATA"),
            "PREOUTCOME_ACTION_GENERATION",
            False,
        ),
        "CERTIFICATION_PRIMARY_PREOUTCOME_SUPPORT": _ScopePolicy(
            "SUPPORT",
            "CERTIFICATION",
            "PRIMARY",
            _labels("CERTIFICATION", "X_3H_DECISION", "DECISION_METADATA"),
            "PREOUTCOME_SUPPORT",
            True,
        ),
        "FINAL_LOCK_PRIMARY_PREOUTCOME_SUPPORT": _ScopePolicy(
            "SUPPORT",
            "FINAL_LOCK",
            "PRIMARY",
            _labels("FINAL_LOCK", "X_3H_DECISION", "DECISION_METADATA"),
            "PREOUTCOME_SUPPORT",
            True,
        ),
        "CERTIFICATION_PRIMARY_OUTCOME_PREDICTION": _ScopePolicy(
            "CERTIFICATION",
            "CERTIFICATION",
            "PRIMARY",
            _labels("CERTIFICATION", "Z_24H_OUTCOME", "M_72H_OUTCOME"),
            "CONFIRMATORY_EVALUATION",
            True,
        ),
        "CERTIFICATION_PRIMARY_EVALUATION": _ScopePolicy(
            "CERTIFICATION",
            "CERTIFICATION",
            "PRIMARY",
            _labels("CERTIFICATION", "Z_24H_OUTCOME", "M_72H_OUTCOME"),
            "CONFIRMATORY_EVALUATION",
            True,
        ),
        "FINAL_LOCK_PRIMARY_OUTCOME_PREDICTION": _ScopePolicy(
            "FINAL",
            "FINAL_LOCK",
            "PRIMARY",
            _labels("FINAL_LOCK", "Z_24H_OUTCOME", "M_72H_OUTCOME"),
            "CONFIRMATORY_EVALUATION",
            True,
        ),
        "FINAL_LOCK_PRIMARY_EVALUATION": _ScopePolicy(
            "FINAL",
            "FINAL_LOCK",
            "PRIMARY",
            _labels("FINAL_LOCK", "Z_24H_OUTCOME", "M_72H_OUTCOME"),
            "CONFIRMATORY_EVALUATION",
            True,
        ),
    }
)


class _OpaqueBindingToken:
    """Non-serializable identity token; it contains no scientific mapping."""

    __slots__ = ("_nonce", "_seal")

    def __init__(self, nonce: object, *, _seal: object | None = None):
        if _seal is not _BINDING_TOKEN_SEAL:
            _fail("MODEL_BINDING_TOKEN_INVALID")
        self._nonce = nonce
        self._seal = _seal

    def __repr__(self) -> str:
        return "ModelBindingToken(opaque=True)"

    def __reduce__(self) -> object:
        raise TypeError("opaque model binding tokens are not serializable")

    def __copy__(self) -> object:
        raise TypeError("opaque model binding tokens are not copyable")

    def __deepcopy__(self, memo: object) -> object:
        del memo
        raise TypeError("opaque model binding tokens are not copyable")


class _ModelBindingPair:
    """Two distinct one-use tokens required by one model public entry."""

    __slots__ = ("_frame", "_partition", "_seal")

    def __init__(
        self,
        partition_binding: _OpaqueBindingToken,
        frame_binding: _OpaqueBindingToken,
        *,
        _seal: object | None = None,
    ):
        if (
            _seal is not _BINDING_PAIR_SEAL
            or type(partition_binding) is not _OpaqueBindingToken
            or type(frame_binding) is not _OpaqueBindingToken
        ):
            _fail("MODEL_BINDING_PAIR_INVALID")
        self._partition = partition_binding
        self._frame = frame_binding
        self._seal = _seal

    @property
    def partition_binding(self) -> object:
        return self._partition

    @property
    def frame_binding(self) -> object:
        return self._frame

    def __repr__(self) -> str:
        return "ModelBindingPair(partition=opaque, frame=opaque)"


@dataclass(frozen=True, slots=True, repr=False)
class _FrameSnapshot:
    data_contract_sha256: str
    source_manifest_sha256: str
    plan_sha256: str
    retained_frame_sha256: str
    component_counts: tuple[tuple[str, int], ...]
    component_digests: tuple[tuple[str, str], ...]
    components: tuple[tuple[str, tuple[bytes, ...]], ...]
    primary_episodes: tuple[tuple[str, tuple[bytes, ...]], ...]
    universe_sha256: str


@dataclass(slots=True, repr=False)
class _Registration:
    token: _OpaqueBindingToken
    token_kind: str
    pair_nonce: object
    frame: frame_module.PrivateRetainedFrame
    capability: state_module.StageAccessCapability
    lease: object
    lease_token: object
    stage: str
    invocation: int
    package_sha256: str
    head_sha256: str
    partition: str
    frame_kind: str
    use_scope: str
    preoutcome_registry_sha256: str | None
    snapshot: _FrameSnapshot
    consumed: bool = False


def _fail(code: str) -> None:
    raise state_module.SafeRunnerError(code)


def _valid_sha256(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and value != "0" * 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _canonical_json_sha256(value: Mapping[str, Any]) -> str:
    try:
        payload = json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise state_module.SafeRunnerError("MODEL_BINDING_COMMITMENT_INVALID") from exc
    return hashlib.sha256(payload).hexdigest()


def _ordered_partition_mapping(
    values: tuple[tuple[str, Any], ...],
) -> dict[str, Any]:
    result = dict(values)
    if tuple(result) != tuple(model_authority.PARTITIONS):
        _fail("MODEL_BINDING_PARTITION_FRAME_INVALID")
    return result


def _recompute_frame_builder_commitments(
    frame: frame_module.PrivateRetainedFrame,
) -> None:
    """Recompute every builder-level commitment from the retained records."""

    direct_ids = {
        member for members in frame.component_members.values() for member in members
    }
    if (
        len(frame.component_members) != frame_module.OFFICIAL_COMPONENT_COUNT
        or len(direct_ids) != frame_module.OFFICIAL_COMPONENT_COUNT
        or any(len(members) != 1 for members in frame.component_members.values())
    ):
        _fail("MODEL_BINDING_COMPONENT_FRAME_INVALID")
    for component, members in frame.component_members.items():
        if frame_module._model_component_bytes(members, direct_ids) != component:
            _fail("MODEL_BINDING_COMPONENT_FRAME_INVALID")
    for episode, record in frame.records.items():
        members = frame.component_members.get(record.component_bytes)
        if (
            members is None
            or frame_module._model_episode_bytes(record.key, members) != episode
        ):
            _fail("MODEL_BINDING_EPISODE_FRAME_INVALID")

    component_digest = frame_module._hash_records(
        b"LINCS_LJP_RETAINED_COMPONENT_SET_V1\x00", frame.component_members.keys()
    )
    primary_digest = frame_module._hash_records(
        b"LINCS_LJP_PRIMARY_EPISODE_SET_V1\x00", frame.primary_episode_bytes
    )
    signature_digest = frame_module._signature_plan_digest(
        frame.required_signatures.x_by_episode,
        frame.required_signatures.z_by_episode,
    )
    frame_rows: list[bytes] = []
    for episode in sorted(frame.records):
        record = frame.records[episode]
        partition = record.partition.encode("ascii")
        frame_rows.append(
            frame_module._u32(len(episode), "MODEL_BINDING_FRAME_COMMITMENT_INVALID")
            + episode
            + frame_module._u32(
                len(partition), "MODEL_BINDING_FRAME_COMMITMENT_INVALID"
            )
            + partition
            + bytes.fromhex(signature_digest)
        )
    retained_digest = frame_module._hash_records(
        b"LINCS_LJP_PRIMARY_RETAINED_FRAME_V2\x00", frame_rows
    )
    if (
        component_digest != frame.singleton_component_set_sha256
        or primary_digest != frame.primary_episode_set_sha256
        or signature_digest != frame.required_signatures.plan_sha256
        or retained_digest != frame.retained_frame_sha256
    ):
        _fail("MODEL_BINDING_FRAME_COMMITMENT_MISMATCH")


def _official_frame_snapshot(frame: object) -> _FrameSnapshot:
    if (
        type(frame) is not frame_module.PrivateRetainedFrame
        or frame._seal is not frame_module._FRAME_SEAL
    ):
        _fail("MODEL_BINDING_FRAME_INVALID")
    binding = frame.plan_binding
    if (
        type(binding) is not RetainedFramePlanBinding
        or binding._seal is not _RETAINED_FRAME_PLAN_SEAL
        or binding.provenance != "OFFICIAL"
    ):
        _fail("MODEL_BINDING_OFFICIAL_FRAME_REQUIRED")
    try:
        frame.__post_init__()
        binding.__post_init__()
        frame_module._assert_frame_signature_runtime_integrity(frame)
        _recompute_frame_builder_commitments(frame)
    except state_module.SafeRunnerError:
        raise
    except Exception as exc:
        code = getattr(exc, "code", "MODEL_BINDING_FRAME_INVALID")
        raise state_module.SafeRunnerError(code) from exc

    if (
        binding.data_contract_sha256 != model_authority.DATA_CONTRACT_SHA256
        or frame.source_manifest_sha256 != binding.source_manifest_sha256
        or frame.retained_frame_sha256 != binding.retained_frame_sha256
        or binding.singleton_component_count != frame_module.OFFICIAL_COMPONENT_COUNT
        or binding.primary_episode_count != frame_module.OFFICIAL_PRIMARY_COUNT
        or len(frame.primary_episode_bytes) != frame_module.OFFICIAL_PRIMARY_COUNT
        or len(frame.records) != frame_module.OFFICIAL_PRIMARY_COUNT
        or set(frame.records) != set(frame.primary_episode_bytes)
        or dict(frame.excluded_xz_without_m)
        != {
            "action_authorized": False,
            "components": frame_module.OFFICIAL_EXCLUDED_XZ_WITHOUT_M_COMPONENT_COUNT,
            "cross_source_candidate_inventory_direct_ids": (
                frame_module.OFFICIAL_EXCLUDED_CANDIDATE_INVENTORY_DIRECT_ID_COUNT
            ),
            "direct_ids": frame_module.OFFICIAL_EXCLUDED_XZ_WITHOUT_M_DIRECT_ID_COUNT,
            "episodes": frame_module.OFFICIAL_EXCLUDED_XZ_WITHOUT_M_EPISODE_COUNT,
            "identifiers_returned": False,
            "overlap_with_primary_direct_ids": (
                frame_module.OFFICIAL_EXCLUDED_PRIMARY_OVERLAP_DIRECT_ID_COUNT
            ),
            "overlap_with_primary_components": (
                frame_module.OFFICIAL_EXCLUDED_PRIMARY_OVERLAP_COMPONENT_COUNT
            ),
            "partitioned": False,
            "registry_authorized": False,
            "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
            "sensitivity_authorized": False,
            "signature_only_direct_ids": (
                frame_module.OFFICIAL_EXCLUDED_SIG_ONLY_DIRECT_ID_COUNT
            ),
        }
    ):
        _fail("MODEL_BINDING_OFFICIAL_FRAME_MISMATCH")

    components: list[tuple[str, tuple[bytes, ...]]] = []
    component_digests: list[tuple[str, str]] = []
    primary: list[tuple[str, tuple[bytes, ...]]] = []
    component_union: set[bytes] = set()
    try:
        expected_partition_by_component = frame_module._assign_partitions(
            tuple(frame.component_members), frame_module._OFFICIAL_EXPECTATIONS
        )
    except Exception as exc:
        raise state_module.SafeRunnerError(
            "MODEL_BINDING_PARTITION_FRAME_INVALID"
        ) from exc
    for partition in model_authority.PARTITIONS:
        partition_components = tuple(sorted(frame.partition_components[partition]))
        if (
            len(partition_components) != model_authority.PARTITION_COUNTS[partition]
            or len(partition_components) != len(set(partition_components))
            or component_union.intersection(partition_components)
            or partition_components
            != tuple(
                sorted(
                    component
                    for component, assigned in expected_partition_by_component.items()
                    if assigned == partition
                )
            )
        ):
            _fail("MODEL_BINDING_PARTITION_FRAME_INVALID")
        component_union.update(partition_components)
        partition_primary = tuple(
            sorted(
                episode
                for episode, record in frame.records.items()
                if record.partition == partition
            )
        )
        if (
            not partition_primary
            or {frame.records[episode].component_bytes for episode in partition_primary}
            != set(partition_components)
        ):
            _fail("MODEL_BINDING_PARTITION_EPISODE_FRAME_INVALID")
        try:
            digest = model_authority.component_set_sha256(partition_components)
        except Exception as exc:
            raise state_module.SafeRunnerError(
                "MODEL_BINDING_COMPONENT_COMMITMENT_INVALID"
            ) from exc
        components.append((partition, partition_components))
        component_digests.append((partition, digest))
        primary.append((partition, partition_primary))
    if component_union != set(frame.component_members):
        _fail("MODEL_BINDING_PARTITION_FRAME_INVALID")

    counts = tuple(
        (partition, len(dict(components)[partition]))
        for partition in model_authority.PARTITIONS
    )
    count_mapping = dict(counts)
    digest_mapping = dict(component_digests)
    universe_payload = {
        "component_counts": count_mapping,
        "component_set_sha256": digest_mapping,
        "data_contract_sha256": model_authority.DATA_CONTRACT_SHA256,
        "model_contract_sha256": model_authority.MODEL_CONTRACT_SHA256,
        "pairwise_component_overlap_zero": True,
        "plan_sha256": binding.plan_sha256,
        "retained_frame_sha256": frame.retained_frame_sha256,
        "source_manifest_sha256": frame.source_manifest_sha256,
    }
    return _FrameSnapshot(
        model_authority.DATA_CONTRACT_SHA256,
        frame.source_manifest_sha256,
        binding.plan_sha256,
        frame.retained_frame_sha256,
        counts,
        tuple(component_digests),
        tuple(components),
        tuple(primary),
        _canonical_json_sha256(universe_payload),
    )


def _validate_scope_table() -> None:
    if set(_SCOPE_POLICIES) != set(model_authority.USE_SCOPES):
        _fail("MODEL_BINDING_SCOPE_TABLE_MISMATCH")
    for scope, policy in _SCOPE_POLICIES.items():
        if (
            scope not in model_authority.USE_SCOPES
            or policy.partition not in model_authority.PARTITIONS
            or policy.frame_kind not in model_authority.FRAME_IDS
            or policy.phase_class
            not in {
                "DEVELOPMENT_FIT",
                "PREOUTCOME_ACTION_GENERATION",
                "PREOUTCOME_SUPPORT",
                "CONFIRMATORY_EVALUATION",
            }
        ):
            _fail("MODEL_BINDING_SCOPE_TABLE_MISMATCH")


def _validate_live_capability(
    capability: object,
    snapshot: _FrameSnapshot,
    policy: _ScopePolicy,
) -> state_module.StageAccessCapability:
    if type(capability) is not state_module.StageAccessCapability:
        _fail("MODEL_BINDING_STAGE_CAPABILITY_INVALID")
    lease = capability._lease
    if (
        type(lease) is not state_module._StageLease
        or capability._enrollment is not state_module._PRODUCTION_ENROLLMENT
        or lease.enrollment is not state_module._PRODUCTION_ENROLLMENT
        or lease.token is not capability._token
        or not lease.active
        or capability._sealed
        or capability._stage != policy.stage
        or capability._bound_source_sha256 != snapshot.source_manifest_sha256
        or capability._bound_frame_sha256 != snapshot.retained_frame_sha256
        or capability._expected_source_sha256
        not in {None, snapshot.source_manifest_sha256}
        or not _valid_sha256(capability._package_sha256)
        or not _valid_sha256(capability._head_sha256)
        or type(capability._invocation) is not int
        or capability._invocation < 1
        or not policy.required_labels.issubset(lease.accessed)
        or not policy.required_labels.issubset(lease.allowed)
    ):
        _fail("MODEL_BINDING_STAGE_LEASE_INVALID")
    return capability


def _validate_capability_policy_preflight(
    capability: object,
    policy: _ScopePolicy,
) -> state_module.StageAccessCapability:
    """Reject wrong stage/receipt state before rebuilding a large frame."""

    if type(capability) is not state_module.StageAccessCapability:
        _fail("MODEL_BINDING_STAGE_CAPABILITY_INVALID")
    lease = capability._lease
    if (
        type(lease) is not state_module._StageLease
        or capability._enrollment is not state_module._PRODUCTION_ENROLLMENT
        or lease.enrollment is not state_module._PRODUCTION_ENROLLMENT
        or lease.token is not capability._token
        or not lease.active
        or capability._sealed
        or capability._stage != policy.stage
        or not policy.required_labels.issubset(lease.accessed)
        or not policy.required_labels.issubset(lease.allowed)
    ):
        _fail("MODEL_BINDING_STAGE_LEASE_INVALID")
    return capability


class _FrameStateProductionAuthority:
    """Concrete strict verifier consumed only by ``gate1model.authority``."""

    __slots__ = ("_pair_success", "_registrations", "_registry_commitments")

    def __init__(self) -> None:
        self._registrations: dict[object, _Registration] = {}
        self._pair_success: dict[object, set[str]] = {}
        self._registry_commitments: dict[tuple[str, str, str, str, str], str] = {}

    @staticmethod
    def _registry_key(registration: _Registration) -> tuple[str, str, str, str, str]:
        return (
            registration.package_sha256,
            registration.snapshot.source_manifest_sha256,
            registration.snapshot.retained_frame_sha256,
            registration.partition,
            registration.frame_kind,
        )

    def _record_success(self, registration: _Registration) -> None:
        succeeded = self._pair_success.setdefault(registration.pair_nonce, set())
        succeeded.add(registration.token_kind)
        if succeeded != {"PARTITION", "FRAME"}:
            return
        policy = _SCOPE_POLICIES[registration.use_scope]
        if policy.phase_class != "PREOUTCOME_SUPPORT":
            return
        commitment = registration.preoutcome_registry_sha256
        if not _valid_sha256(commitment):
            _fail("MODEL_BINDING_REGISTRY_COMMITMENT_INVALID")
        key = self._registry_key(registration)
        prior = self._registry_commitments.get(key)
        if prior not in {None, commitment} or any(
            other_key != key and other_commitment == commitment
            for other_key, other_commitment in self._registry_commitments.items()
        ):
            _fail("MODEL_BINDING_REGISTRY_COMMITMENT_CONFLICT")
        self._registry_commitments[key] = commitment

    def _require_preoutcome_commitment(
        self,
        capability: state_module.StageAccessCapability,
        snapshot: _FrameSnapshot,
        *,
        partition: str,
        frame_kind: str,
        registry_sha256: str,
    ) -> None:
        key = (
            capability._package_sha256,
            snapshot.source_manifest_sha256,
            snapshot.retained_frame_sha256,
            partition,
            frame_kind,
        )
        if self._registry_commitments.get(key) != registry_sha256:
            _fail("MODEL_BINDING_PREOUTCOME_COMMITMENT_MISSING")

    def _register_pair(
        self,
        frame: frame_module.PrivateRetainedFrame,
        capability: state_module.StageAccessCapability,
        *,
        partition: str,
        frame_kind: str,
        use_scope: str,
        preoutcome_registry_sha256: str | None,
        snapshot: _FrameSnapshot,
    ) -> _ModelBindingPair:
        pair_nonce = object()
        tokens: list[_OpaqueBindingToken] = []
        for token_kind in ("PARTITION", "FRAME"):
            nonce = object()
            token = _OpaqueBindingToken(nonce, _seal=_BINDING_TOKEN_SEAL)
            registration = _Registration(
                token,
                token_kind,
                pair_nonce,
                frame,
                capability,
                capability._lease,
                capability._token,
                capability._stage,
                capability._invocation,
                capability._package_sha256,
                capability._head_sha256,
                partition,
                frame_kind,
                use_scope,
                preoutcome_registry_sha256,
                snapshot,
            )
            self._registrations[nonce] = registration
            tokens.append(token)
        return _ModelBindingPair(tokens[0], tokens[1], _seal=_BINDING_PAIR_SEAL)

    def _consume_registration(
        self,
        binding: object,
        *,
        token_kind: str,
        expected_use_scope: str,
    ) -> tuple[_Registration, _FrameSnapshot, _ScopePolicy]:
        if (
            type(binding) is not _OpaqueBindingToken
            or binding._seal is not _BINDING_TOKEN_SEAL
        ):
            _fail("MODEL_BINDING_TOKEN_INVALID")
        registration = self._registrations.get(binding._nonce)
        if registration is None or registration.token is not binding:
            _fail("MODEL_BINDING_TOKEN_INVALID")
        if registration.consumed:
            _fail("MODEL_BINDING_TOKEN_REPLAYED")
        registration.consumed = True
        if (
            registration.token_kind != token_kind
            or registration.use_scope != expected_use_scope
            or expected_use_scope not in _SCOPE_POLICIES
        ):
            _fail("MODEL_BINDING_TOKEN_SCOPE_MISMATCH")
        policy = _SCOPE_POLICIES[expected_use_scope]
        if (
            policy.stage != registration.stage
            or policy.partition != registration.partition
            or policy.frame_kind != registration.frame_kind
            or registration.lease is not registration.capability._lease
            or registration.lease_token is not registration.capability._token
            or registration.invocation != registration.capability._invocation
            or registration.package_sha256 != registration.capability._package_sha256
            or registration.head_sha256 != registration.capability._head_sha256
        ):
            _fail("MODEL_BINDING_TOKEN_CONTEXT_MISMATCH")
        _validate_live_capability(
            registration.capability, registration.snapshot, policy
        )
        fresh = _official_frame_snapshot(registration.frame)
        if fresh != registration.snapshot:
            _fail("MODEL_BINDING_FRAME_CHANGED")
        if policy.registry_required:
            if not _valid_sha256(registration.preoutcome_registry_sha256):
                _fail("MODEL_BINDING_REGISTRY_COMMITMENT_INVALID")
        elif registration.preoutcome_registry_sha256 is not None:
            _fail("MODEL_BINDING_PREOUTCOME_CYCLE_FORBIDDEN")
        return registration, fresh, policy

    def verify_partition_binding(
        self,
        binding: object,
        *,
        exact_components: tuple[bytes, ...],
        expected_partition: str,
        expected_component_count: int,
        expected_use_scope: str,
    ) -> Mapping[str, object]:
        registration, snapshot, policy = self._consume_registration(
            binding,
            token_kind="PARTITION",
            expected_use_scope=expected_use_scope,
        )
        components = _ordered_partition_mapping(snapshot.components)
        digests = _ordered_partition_mapping(snapshot.component_digests)
        counts = _ordered_partition_mapping(snapshot.component_counts)
        expected = components[registration.partition]
        if (
            policy.partition != expected_partition
            or registration.partition != expected_partition
            or expected_component_count
            != model_authority.PARTITION_COUNTS[expected_partition]
            or exact_components != expected
            or len(exact_components) != len(set(exact_components))
        ):
            _fail("MODEL_BINDING_PARTITION_MISMATCH")
        claim: dict[str, object] = {
            "component_count": len(expected),
            "component_set_sha256": digests[expected_partition],
            "data_contract_sha256": snapshot.data_contract_sha256,
            "model_contract_sha256": model_authority.MODEL_CONTRACT_SHA256,
            "pairwise_component_overlap_zero": True,
            "partition": expected_partition,
            "partition_component_counts": MappingProxyType(dict(counts)),
            "partition_component_set_sha256": MappingProxyType(dict(digests)),
            "plan_sha256": snapshot.plan_sha256,
            "provenance": "OFFICIAL",
            "retained_frame_sha256": snapshot.retained_frame_sha256,
            "source_manifest_sha256": snapshot.source_manifest_sha256,
            "universe_sha256": snapshot.universe_sha256,
            "use_scope": expected_use_scope,
        }
        self._record_success(registration)
        return MappingProxyType(claim)

    def verify_frame_binding(
        self,
        binding: object,
        *,
        exact_episodes: tuple[bytes, ...],
        expected_frame_id: bytes,
        expected_partition: str,
        partition_stamp: model_authority.PartitionStamp,
        expected_use_scope: str,
    ) -> Mapping[str, object]:
        registration, snapshot, policy = self._consume_registration(
            binding,
            token_kind="FRAME",
            expected_use_scope=expected_use_scope,
        )
        components = _ordered_partition_mapping(snapshot.components)
        digests = _ordered_partition_mapping(snapshot.component_digests)
        episodes_by_partition = _ordered_partition_mapping(snapshot.primary_episodes)
        expected = episodes_by_partition[registration.partition]
        frame_id = model_authority.FRAME_IDS["PRIMARY"]
        if (
            policy.partition != expected_partition
            or registration.partition != expected_partition
            or registration.frame_kind != "PRIMARY"
            or expected_frame_id != frame_id
            or exact_episodes != expected
            or len(exact_episodes) != len(set(exact_episodes))
            or type(partition_stamp) is not model_authority.PartitionStamp
            or partition_stamp.partition != expected_partition
            or partition_stamp.component_count != len(components[expected_partition])
            or partition_stamp.component_set_sha256 != digests[expected_partition]
            or partition_stamp.data_contract_sha256 != snapshot.data_contract_sha256
            or partition_stamp.model_contract_sha256
            != model_authority.MODEL_CONTRACT_SHA256
            or partition_stamp.source_manifest_sha256 != snapshot.source_manifest_sha256
            or partition_stamp.plan_sha256 != snapshot.plan_sha256
            or partition_stamp.retained_frame_sha256 != snapshot.retained_frame_sha256
            or partition_stamp.universe_sha256 != snapshot.universe_sha256
            or partition_stamp.provenance != "OFFICIAL"
        ):
            _fail("MODEL_BINDING_EPISODE_FRAME_MISMATCH")
        try:
            frame_sha256 = model_authority.episode_frame_sha256(
                frame_id=frame_id,
                partition=expected_partition,
                data_contract_sha256=snapshot.data_contract_sha256,
                model_contract_sha256=model_authority.MODEL_CONTRACT_SHA256,
                source_manifest_sha256=snapshot.source_manifest_sha256,
                plan_sha256=snapshot.plan_sha256,
                retained_frame_sha256=snapshot.retained_frame_sha256,
                component_set_digest=digests[expected_partition],
                component_count=len(components[expected_partition]),
                episodes=exact_episodes,
            )
        except Exception as exc:
            raise state_module.SafeRunnerError(
                "MODEL_BINDING_EPISODE_COMMITMENT_INVALID"
            ) from exc
        claim: dict[str, object] = {
            "component_count": len(components[expected_partition]),
            "component_set_sha256": digests[expected_partition],
            "data_contract_sha256": snapshot.data_contract_sha256,
            "frame_id_hex": frame_id.hex(),
            "frame_kind": registration.frame_kind,
            "frame_sha256": frame_sha256,
            "model_contract_sha256": model_authority.MODEL_CONTRACT_SHA256,
            "partition": expected_partition,
            "plan_sha256": snapshot.plan_sha256,
            "provenance": "OFFICIAL",
            "record_count": len(exact_episodes),
            "retained_frame_sha256": snapshot.retained_frame_sha256,
            "source_manifest_sha256": snapshot.source_manifest_sha256,
            "universe_sha256": snapshot.universe_sha256,
            "use_scope": expected_use_scope,
        }
        self._record_success(registration)
        return MappingProxyType(claim)


_validate_scope_table()
PRODUCTION_BINDING_AUTHORITY = _FrameStateProductionAuthority()

# This is the sole production wiring point.  There is intentionally no
# install/uninstall function and no caller-controlled registration seam.
if model_authority._PRODUCTION_AUTHORITY is not None:
    _fail("MODEL_BINDING_AUTHORITY_ALREADY_INSTALLED")
model_authority._PRODUCTION_AUTHORITY = PRODUCTION_BINDING_AUTHORITY


def _mint_official_model_binding_pair(
    frame: object,
    capability: object,
    *,
    partition: str,
    frame_kind: str,
    use_scope: str,
    preoutcome_registry_sha256: str | None = None,
) -> _ModelBindingPair:
    """Engine-only mint path called by ``StageAccessCapability``."""

    policy = _SCOPE_POLICIES.get(use_scope)
    if (
        policy is None
        or policy.partition != partition
        or policy.frame_kind != frame_kind
        or partition not in model_authority.PARTITIONS
        or frame_kind not in model_authority.FRAME_IDS
    ):
        _fail("MODEL_BINDING_SCOPE_INVALID")
    if policy.registry_required:
        if not _valid_sha256(preoutcome_registry_sha256):
            _fail("MODEL_BINDING_REGISTRY_COMMITMENT_INVALID")
    elif preoutcome_registry_sha256 is not None:
        _fail("MODEL_BINDING_PREOUTCOME_CYCLE_FORBIDDEN")
    _validate_capability_policy_preflight(capability, policy)
    snapshot = _official_frame_snapshot(frame)
    live_capability = _validate_live_capability(capability, snapshot, policy)
    if policy.phase_class == "CONFIRMATORY_EVALUATION":
        PRODUCTION_BINDING_AUTHORITY._require_preoutcome_commitment(
            live_capability,
            snapshot,
            partition=partition,
            frame_kind=frame_kind,
            registry_sha256=preoutcome_registry_sha256,
        )
    return PRODUCTION_BINDING_AUTHORITY._register_pair(
        frame,
        live_capability,
        partition=partition,
        frame_kind=frame_kind,
        use_scope=use_scope,
        preoutcome_registry_sha256=preoutcome_registry_sha256,
        snapshot=snapshot,
    )


__all__ = ["PRODUCTION_BINDING_AUTHORITY"]
