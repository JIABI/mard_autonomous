"""Fail-closed bindings to the externally issued retained-frame authority.

The model layer never accepts a caller-constructed dataclass as production
authority.  The frame/state integration must install an implementation of the
strict verifier protocol below.  Until that integration is hash-frozen, every
production entry point fails closed.  A separate sealed synthetic universe is
available only to this package's tests.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

from .errors import ModelFailureCode, closed_entry, require


DATA_CONTRACT_SHA256 = "c345a8f2866b2121be3187df05d160838b80b111039d90cfb6482a6dc63d1c0f"
MODEL_CONTRACT_SHA256 = "09087a7cd9fc5084f0b8bd71a90781d923ed288138de61053d7c0091a08897c2"
PARTITION_COUNTS = MappingProxyType(
    {"LEARN": 42, "CALIBRATION": 21, "CERTIFICATION": 21, "FINAL_LOCK": 21}
)
PARTITIONS = tuple(PARTITION_COUNTS)
EVALUATION_PARTITIONS = frozenset({"CERTIFICATION", "FINAL_LOCK"})
FRAME_IDS = MappingProxyType(
    {
        "PRIMARY": b"PRIMARY_LOCKED_4049",
    }
)
USE_SCOPES = frozenset(
    {
        "LEARN_PRIMARY_FIT",
        "CALIBRATION_PRIMARY_FIT",
        "COMPARATOR_LEARN_PRIMARY_FIT",
        "COMPARATOR_CALIBRATION_PRIMARY_FIT",
        "CALIBRATION_PRIMARY_OUTCOME_PREDICTION",
        "CERTIFICATION_PRIMARY_OUTCOME_PREDICTION",
        "FINAL_LOCK_PRIMARY_OUTCOME_PREDICTION",
        "CERTIFICATION_PRIMARY_X_PREDICTION",
        "FINAL_LOCK_PRIMARY_X_PREDICTION",
        "CERTIFICATION_PRIMARY_PREOUTCOME_SUPPORT",
        "FINAL_LOCK_PRIMARY_PREOUTCOME_SUPPORT",
        "CERTIFICATION_PRIMARY_EVALUATION",
        "FINAL_LOCK_PRIMARY_EVALUATION",
    }
)

_COMPONENT_SET_DOMAIN = b"LINCS_LJP_PARTITION_COMPONENT_SET_V1\x00"
_EPISODE_FRAME_DOMAIN = b"LINCS_LJP_EPISODE_FRAME_V1\x00"
_COMPONENT_DOMAIN = b"LINCS_LJP_COMPONENT_V1\x00"
_EPISODE_DOMAIN = b"LINCS_LJP_EPISODE_V1\x00"
_SYNTHETIC_SEAL = object()


def _u32(value: int) -> bytes:
    require(type(value) is int and 0 <= value <= 0xFFFFFFFF, ModelFailureCode.STOP_CONTRACT_BINDING)
    return struct.pack(">I", value)


def _lp(value: bytes) -> bytes:
    require(isinstance(value, bytes) and 0 < len(value) <= 0xFFFFFFFF, ModelFailureCode.STOP_CONTRACT_BINDING)
    return _u32(len(value)) + value


def _sha(value: str) -> str:
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None, ModelFailureCode.STOP_CONTRACT_BINDING)
    return value


def _canonical_json_sha256(value: Mapping[str, object]) -> str:
    try:
        encoded = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    except (TypeError, ValueError, UnicodeError):
        require(False, ModelFailureCode.STOP_CONTRACT_BINDING)
    return hashlib.sha256(encoded).hexdigest()


@closed_entry(ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
def component_set_sha256(components: Sequence[bytes]) -> str:
    ordered = tuple(sorted(components))
    require(len(ordered) > 0 and len(ordered) == len(set(ordered)), ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    require(all(value.startswith(_COMPONENT_DOMAIN) for value in ordered), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    payload = bytearray(_COMPONENT_SET_DOMAIN)
    payload.extend(_u32(len(ordered)))
    for component in ordered:
        payload.extend(_lp(component))
    return hashlib.sha256(bytes(payload)).hexdigest()


@closed_entry(ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
def derive_component_subset_stamp(
    parent: PartitionStamp,
    components: Sequence[bytes],
) -> PartitionStamp:
    """Bind an internal CV training subset to its exact component set."""
    ordered = tuple(sorted(components))
    require(0 < len(ordered) < parent.component_count, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    return PartitionStamp(
        parent.partition,
        len(ordered),
        component_set_sha256(ordered),
        parent.data_contract_sha256,
        parent.model_contract_sha256,
        parent.source_manifest_sha256,
        parent.plan_sha256,
        parent.retained_frame_sha256,
        parent.universe_sha256,
        f"{parent.provenance}_DERIVED_CV",
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def episode_frame_sha256(
    *,
    frame_id: bytes,
    partition: str,
    data_contract_sha256: str,
    model_contract_sha256: str,
    source_manifest_sha256: str,
    plan_sha256: str,
    retained_frame_sha256: str,
    component_set_digest: str,
    component_count: int,
    episodes: Sequence[bytes],
) -> str:
    ordered = tuple(sorted(episodes))
    require(len(ordered) == len(set(ordered)), ModelFailureCode.STOP_CONTRACT_BINDING)
    require(all(value.startswith(_EPISODE_DOMAIN) for value in ordered), ModelFailureCode.STOP_CONTRACT_BINDING)
    require(frame_id in set(FRAME_IDS.values()), ModelFailureCode.STOP_CONTRACT_BINDING)
    require(partition in PARTITIONS, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(frame_id == FRAME_IDS["PRIMARY"], ModelFailureCode.STOP_CONTRACT_BINDING)
    payload = bytearray(_EPISODE_FRAME_DOMAIN)
    payload.extend(_lp(frame_id))
    payload.extend(_lp(partition.encode("ascii")))
    for digest in (
        data_contract_sha256,
        model_contract_sha256,
        source_manifest_sha256,
        plan_sha256,
        retained_frame_sha256,
        component_set_digest,
    ):
        payload.extend(bytes.fromhex(_sha(digest)))
    payload.extend(_u32(component_count))
    payload.extend(_u32(len(ordered)))
    for episode in ordered:
        payload.extend(_lp(episode))
    return hashlib.sha256(bytes(payload)).hexdigest()


@dataclass(frozen=True, slots=True, repr=False)
class PartitionStamp:
    partition: str
    component_count: int
    component_set_sha256: str
    data_contract_sha256: str
    model_contract_sha256: str
    source_manifest_sha256: str
    plan_sha256: str
    retained_frame_sha256: str
    universe_sha256: str
    provenance: str


@dataclass(frozen=True, slots=True, repr=False)
class FrameStamp:
    frame_kind: str
    frame_id: bytes
    partition: str
    record_count: int
    frame_sha256: str
    partition_stamp: PartitionStamp


class ProductionBindingAuthority(Protocol):
    """Adapter contract to be implemented by the frozen frame/state layer."""

    def verify_partition_binding(
        self,
        binding: object,
        *,
        exact_components: tuple[bytes, ...],
        expected_partition: str,
        expected_component_count: int,
        expected_use_scope: str,
    ) -> Mapping[str, object]: ...

    def verify_frame_binding(
        self,
        binding: object,
        *,
        exact_episodes: tuple[bytes, ...],
        expected_frame_id: bytes,
        expected_partition: str,
        partition_stamp: PartitionStamp,
        expected_use_scope: str,
    ) -> Mapping[str, object]: ...


# Deliberately unset.  Production integration must replace this through a
# hash-reviewed code change; there is no public runtime registration seam.
_PRODUCTION_AUTHORITY: ProductionBindingAuthority | None = None


def _parse_partition_claim(
    claim: Mapping[str, object],
    *,
    components: tuple[bytes, ...],
    expected_partition: str,
    expected_count: int,
    expected_provenance: str,
    expected_use_scope: str,
) -> PartitionStamp:
    keys = {
        "component_count",
        "component_set_sha256",
        "data_contract_sha256",
        "model_contract_sha256",
        "pairwise_component_overlap_zero",
        "partition",
        "partition_component_counts",
        "partition_component_set_sha256",
        "plan_sha256",
        "provenance",
        "retained_frame_sha256",
        "source_manifest_sha256",
        "universe_sha256",
        "use_scope",
    }
    require(type(claim) in {dict, MappingProxyType} and set(claim) == keys, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(claim["partition"] == expected_partition, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    require(type(claim["component_count"]) is int and claim["component_count"] == expected_count, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    require(claim["pairwise_component_overlap_zero"] is True, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    require(claim["provenance"] == expected_provenance, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(claim["use_scope"] == expected_use_scope, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(claim["data_contract_sha256"] == DATA_CONTRACT_SHA256, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(claim["model_contract_sha256"] == MODEL_CONTRACT_SHA256, ModelFailureCode.STOP_CONTRACT_BINDING)
    digest = component_set_sha256(components)
    require(claim["component_set_sha256"] == digest, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    counts = claim["partition_component_counts"]
    digests = claim["partition_component_set_sha256"]
    require(isinstance(counts, Mapping) and isinstance(digests, Mapping), ModelFailureCode.STOP_CONTRACT_BINDING)
    require(set(counts) == set(PARTITIONS) == set(digests), ModelFailureCode.STOP_CONTRACT_BINDING)
    require(counts[expected_partition] == expected_count and digests[expected_partition] == digest, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    for value in counts.values():
        require(type(value) is int and value > 0, ModelFailureCode.STOP_CONTRACT_BINDING)
    for value in digests.values():
        _sha(value)  # type: ignore[arg-type]
    if expected_provenance == "OFFICIAL":
        require(
            {key: counts[key] for key in PARTITIONS} == dict(PARTITION_COUNTS),
            ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
        )
    universe_payload = {
        "component_counts": {key: counts[key] for key in PARTITIONS},
        "component_set_sha256": {key: digests[key] for key in PARTITIONS},
        "data_contract_sha256": DATA_CONTRACT_SHA256,
        "model_contract_sha256": MODEL_CONTRACT_SHA256,
        "pairwise_component_overlap_zero": True,
        "plan_sha256": _sha(claim["plan_sha256"]),  # type: ignore[arg-type]
        "retained_frame_sha256": _sha(claim["retained_frame_sha256"]),  # type: ignore[arg-type]
        "source_manifest_sha256": _sha(claim["source_manifest_sha256"]),  # type: ignore[arg-type]
    }
    universe = _canonical_json_sha256(universe_payload)
    require(claim["universe_sha256"] == universe, ModelFailureCode.STOP_CONTRACT_BINDING)
    return PartitionStamp(
        expected_partition,
        expected_count,
        digest,
        DATA_CONTRACT_SHA256,
        MODEL_CONTRACT_SHA256,
        str(claim["source_manifest_sha256"]),
        str(claim["plan_sha256"]),
        str(claim["retained_frame_sha256"]),
        universe,
        expected_provenance,
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def verify_official_partition_binding(
    binding: object,
    components: Sequence[bytes],
    *,
    expected_partition: str,
    use_scope: str,
) -> PartitionStamp:
    authority = _PRODUCTION_AUTHORITY
    require(authority is not None, ModelFailureCode.STOP_CONTRACT_BINDING)
    ordered = tuple(sorted(components))
    require(expected_partition in PARTITION_COUNTS, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(use_scope in USE_SCOPES, ModelFailureCode.STOP_CONTRACT_BINDING)
    try:
        claim = authority.verify_partition_binding(
            binding,
            exact_components=ordered,
            expected_partition=expected_partition,
            expected_component_count=PARTITION_COUNTS[expected_partition],
            expected_use_scope=use_scope,
        )
    except Exception:
        require(False, ModelFailureCode.STOP_CONTRACT_BINDING)
    return _parse_partition_claim(
        claim,
        components=ordered,
        expected_partition=expected_partition,
        expected_count=PARTITION_COUNTS[expected_partition],
        expected_provenance="OFFICIAL",
        expected_use_scope=use_scope,
    )


def _parse_frame_claim(
    claim: Mapping[str, object],
    *,
    episodes: tuple[bytes, ...],
    expected_frame_kind: str,
    partition_stamp: PartitionStamp,
    expected_provenance: str,
    expected_use_scope: str,
) -> FrameStamp:
    keys = {
        "component_count",
        "component_set_sha256",
        "data_contract_sha256",
        "frame_id_hex",
        "frame_kind",
        "frame_sha256",
        "model_contract_sha256",
        "partition",
        "plan_sha256",
        "provenance",
        "record_count",
        "retained_frame_sha256",
        "source_manifest_sha256",
        "universe_sha256",
        "use_scope",
    }
    require(type(claim) in {dict, MappingProxyType} and set(claim) == keys, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(expected_frame_kind in FRAME_IDS and claim["frame_kind"] == expected_frame_kind, ModelFailureCode.STOP_CONTRACT_BINDING)
    frame_id = FRAME_IDS[expected_frame_kind]
    require(claim["frame_id_hex"] == frame_id.hex(), ModelFailureCode.STOP_CONTRACT_BINDING)
    require(claim["partition"] == partition_stamp.partition, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(type(claim["record_count"]) is int and claim["record_count"] == len(episodes), ModelFailureCode.STOP_CONTRACT_BINDING)
    require(claim["component_count"] == partition_stamp.component_count, ModelFailureCode.STOP_CONTRACT_BINDING)
    for key, value in (
        ("component_set_sha256", partition_stamp.component_set_sha256),
        ("data_contract_sha256", partition_stamp.data_contract_sha256),
        ("model_contract_sha256", partition_stamp.model_contract_sha256),
        ("source_manifest_sha256", partition_stamp.source_manifest_sha256),
        ("plan_sha256", partition_stamp.plan_sha256),
        ("retained_frame_sha256", partition_stamp.retained_frame_sha256),
        ("universe_sha256", partition_stamp.universe_sha256),
        ("provenance", expected_provenance),
    ):
        require(claim[key] == value, ModelFailureCode.STOP_CONTRACT_BINDING)
    require(claim["use_scope"] == expected_use_scope, ModelFailureCode.STOP_CONTRACT_BINDING)
    recomputed = episode_frame_sha256(
        frame_id=frame_id,
        partition=partition_stamp.partition,
        data_contract_sha256=partition_stamp.data_contract_sha256,
        model_contract_sha256=partition_stamp.model_contract_sha256,
        source_manifest_sha256=partition_stamp.source_manifest_sha256,
        plan_sha256=partition_stamp.plan_sha256,
        retained_frame_sha256=partition_stamp.retained_frame_sha256,
        component_set_digest=partition_stamp.component_set_sha256,
        component_count=partition_stamp.component_count,
        episodes=episodes,
    )
    require(claim["frame_sha256"] == recomputed, ModelFailureCode.STOP_CONTRACT_BINDING)
    return FrameStamp(expected_frame_kind, frame_id, partition_stamp.partition, len(episodes), recomputed, partition_stamp)


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def verify_official_frame_binding(
    binding: object,
    episodes: Sequence[bytes],
    *,
    frame_kind: str,
    partition_stamp: PartitionStamp,
    use_scope: str,
) -> FrameStamp:
    authority = _PRODUCTION_AUTHORITY
    require(authority is not None, ModelFailureCode.STOP_CONTRACT_BINDING)
    ordered = tuple(sorted(episodes))
    require(
        frame_kind == "PRIMARY",
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    require(use_scope in USE_SCOPES, ModelFailureCode.STOP_CONTRACT_BINDING)
    try:
        claim = authority.verify_frame_binding(
            binding,
            exact_episodes=ordered,
            expected_frame_id=FRAME_IDS[frame_kind],
            expected_partition=partition_stamp.partition,
            partition_stamp=partition_stamp,
            expected_use_scope=use_scope,
        )
    except Exception:
        require(False, ModelFailureCode.STOP_CONTRACT_BINDING)
    return _parse_frame_claim(
        claim,
        episodes=ordered,
        expected_frame_kind=frame_kind,
        partition_stamp=partition_stamp,
        expected_provenance="OFFICIAL",
        expected_use_scope=use_scope,
    )


@dataclass(frozen=True, slots=True, repr=False)
class _SyntheticPartitionBinding:
    claim: Mapping[str, object] = field(repr=False)
    components: tuple[bytes, ...] = field(repr=False)
    _seal: object = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True, repr=False)
class _SyntheticFrameBinding:
    claim: Mapping[str, object] = field(repr=False)
    episodes: tuple[bytes, ...] = field(repr=False)
    partition_binding: _SyntheticPartitionBinding = field(repr=False)
    _seal: object = field(default=None, repr=False, compare=False)


def _make_synthetic_binding_universe(
    partition_components: Mapping[str, Sequence[bytes]],
) -> Mapping[str, _SyntheticPartitionBinding]:
    require(set(partition_components) == set(PARTITIONS), ModelFailureCode.STOP_CONTRACT_BINDING)
    normalized = {key: tuple(sorted(partition_components[key])) for key in PARTITIONS}
    require(all(values and len(values) == len(set(values)) for values in normalized.values()), ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    union = set()
    for values in normalized.values():
        require(not union.intersection(values), ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
        union.update(values)
    counts = {key: len(normalized[key]) for key in PARTITIONS}
    digests = {key: component_set_sha256(normalized[key]) for key in PARTITIONS}
    source = hashlib.sha256(b"SYNTHETIC_SOURCE_MANIFEST").hexdigest()
    plan = hashlib.sha256(b"SYNTHETIC_RETAINED_FRAME_PLAN").hexdigest()
    retained = hashlib.sha256(b"SYNTHETIC_RETAINED_FRAME").hexdigest()
    universe_payload = {
        "component_counts": counts,
        "component_set_sha256": digests,
        "data_contract_sha256": DATA_CONTRACT_SHA256,
        "model_contract_sha256": MODEL_CONTRACT_SHA256,
        "pairwise_component_overlap_zero": True,
        "plan_sha256": plan,
        "retained_frame_sha256": retained,
        "source_manifest_sha256": source,
    }
    universe = _canonical_json_sha256(universe_payload)
    result = {}
    for partition in PARTITIONS:
        claim = {
            "component_count": counts[partition],
            "component_set_sha256": digests[partition],
            "data_contract_sha256": DATA_CONTRACT_SHA256,
            "model_contract_sha256": MODEL_CONTRACT_SHA256,
            "pairwise_component_overlap_zero": True,
            "partition": partition,
            "partition_component_counts": MappingProxyType(dict(counts)),
            "partition_component_set_sha256": MappingProxyType(dict(digests)),
            "plan_sha256": plan,
            "provenance": "SYNTHETIC_TEST_ONLY",
            "retained_frame_sha256": retained,
            "source_manifest_sha256": source,
            "universe_sha256": universe,
            "use_scope": "SYNTHETIC_TEST_ONLY",
        }
        result[partition] = _SyntheticPartitionBinding(MappingProxyType(claim), normalized[partition], _SYNTHETIC_SEAL)
    return MappingProxyType(result)


def _verify_synthetic_partition_binding(
    binding: object,
    components: Sequence[bytes],
    *,
    expected_partition: str,
    expected_count: int,
) -> PartitionStamp:
    require(type(binding) is _SyntheticPartitionBinding and binding._seal is _SYNTHETIC_SEAL, ModelFailureCode.STOP_CONTRACT_BINDING)
    ordered = tuple(sorted(components))
    require(binding.components == ordered, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)
    return _parse_partition_claim(
        binding.claim,
        components=ordered,
        expected_partition=expected_partition,
        expected_count=expected_count,
        expected_provenance="SYNTHETIC_TEST_ONLY",
        expected_use_scope="SYNTHETIC_TEST_ONLY",
    )


def _make_synthetic_frame_binding(
    partition_binding: _SyntheticPartitionBinding,
    *,
    frame_kind: str,
    episodes: Sequence[bytes],
) -> _SyntheticFrameBinding:
    require(type(partition_binding) is _SyntheticPartitionBinding and partition_binding._seal is _SYNTHETIC_SEAL, ModelFailureCode.STOP_CONTRACT_BINDING)
    partition = str(partition_binding.claim["partition"])
    require(
        frame_kind == "PRIMARY",
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    stamp = _verify_synthetic_partition_binding(
        partition_binding,
        partition_binding.components,
        expected_partition=partition,
        expected_count=len(partition_binding.components),
    )
    ordered = tuple(sorted(episodes))
    frame_id = FRAME_IDS[frame_kind]
    digest = episode_frame_sha256(
        frame_id=frame_id,
        partition=partition,
        data_contract_sha256=stamp.data_contract_sha256,
        model_contract_sha256=stamp.model_contract_sha256,
        source_manifest_sha256=stamp.source_manifest_sha256,
        plan_sha256=stamp.plan_sha256,
        retained_frame_sha256=stamp.retained_frame_sha256,
        component_set_digest=stamp.component_set_sha256,
        component_count=stamp.component_count,
        episodes=ordered,
    )
    claim = {
        "component_count": stamp.component_count,
        "component_set_sha256": stamp.component_set_sha256,
        "data_contract_sha256": stamp.data_contract_sha256,
        "frame_id_hex": frame_id.hex(),
        "frame_kind": frame_kind,
        "frame_sha256": digest,
        "model_contract_sha256": stamp.model_contract_sha256,
        "partition": partition,
        "plan_sha256": stamp.plan_sha256,
        "provenance": "SYNTHETIC_TEST_ONLY",
        "record_count": len(ordered),
        "retained_frame_sha256": stamp.retained_frame_sha256,
        "source_manifest_sha256": stamp.source_manifest_sha256,
        "universe_sha256": stamp.universe_sha256,
        "use_scope": "SYNTHETIC_TEST_ONLY",
    }
    return _SyntheticFrameBinding(MappingProxyType(claim), ordered, partition_binding, _SYNTHETIC_SEAL)


def _verify_synthetic_frame_binding(
    binding: object,
    episodes: Sequence[bytes],
    *,
    frame_kind: str,
    partition_stamp: PartitionStamp,
) -> FrameStamp:
    require(type(binding) is _SyntheticFrameBinding and binding._seal is _SYNTHETIC_SEAL, ModelFailureCode.STOP_CONTRACT_BINDING)
    ordered = tuple(sorted(episodes))
    require(binding.episodes == ordered, ModelFailureCode.STOP_CONTRACT_BINDING)
    return _parse_frame_claim(
        binding.claim,
        episodes=ordered,
        expected_frame_kind=frame_kind,
        partition_stamp=partition_stamp,
        expected_provenance="SYNTHETIC_TEST_ONLY",
        expected_use_scope="SYNTHETIC_TEST_ONLY",
    )
