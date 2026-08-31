#!/usr/bin/env python3
"""Validate the value-free LINCS-LJP Gate 1 model and structural contracts."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any, Iterable


PROTOCOL = "LINCS_LJP_GATE1_MODEL_CONTRACT_V2_20260820"
GATE0_SHA256 = "3e26d339803625973eb2c598c9aae2778642a2881cccc5de44579d80d06347a3"
DATA_CONTRACT_PROTOCOL = "LINCS_LJP_GATE1_XZ_REPRESENTATION_V1_20260818"
DATA_CONTRACT_SHA256 = "c345a8f2866b2121be3187df05d160838b80b111039d90cfb6482a6dc63d1c0f"
COMPLETE_CASE_CONTRACT_PROTOCOL = "LINCS_LJP_GATE1_COMPLETE_CASE_EXCLUSION_V2_20260820"
COMPLETE_CASE_CONTRACT_SHA256 = "c6787cd5dbfc1ecfa1aab0cd361c4685ec1e9d6fc112b576a856ccfe6783c359"
NUMERICAL_CONTRACT_SHA256 = "5a9bfac342224a91808724970d0829de9420e2305a65c9490d42c87597ecdc91"
REFERENCE_RIDGE_SHA256 = "0d6e86a1c161ce779d85588f4f3186f22e4d3f24fe288ac4dbe825d69ae72c23"
SPLIT_KEY = b"LINCS_LJP_GATE1_COMPONENT_SPLIT_V1_20260818"
COMPONENT_DOMAIN = b"LINCS_LJP_COMPONENT_V1\x00"
EPISODE_DOMAIN = b"LINCS_LJP_EPISODE_V1\x00"
ACTION_MAP_DOMAIN = b"LINCS_LJP_ACTION_MAP_V2\x00"
EPISODE_FRAME_DOMAIN = b"LINCS_LJP_EPISODE_FRAME_V1\x00"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX128 = re.compile(r"^[0-9a-f]{128}$")
DOSE_CANONICAL = re.compile(r"^(?:0|[1-9][0-9]*)(?:\.[0-9]*[1-9])?$")
EXPECTED_LAMBDAS = [10.0**power for power in range(-6, 7)]
EXPECTED_THRESHOLDS = [
    -2.02, -1.5, -1.0, -0.5,
    -0.2, -0.18, -0.16, -0.14, -0.12, -0.1, -0.08, -0.06, -0.04, -0.02,
    0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2,
    0.5, 1.0, 1.5, 1.98,
]
EXPECTED_FOLD_PURPOSES = [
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
]
PARTITIONS = ("LEARN", "CALIBRATION", "CERTIFICATION", "FINAL_LOCK")
FRAME_IDS = ("PRIMARY_LOCKED_4049",)
GO_FAILURE_CODES = {"NONE"}
HOLD_FAILURE_CODES = {"PREFLIGHT_NOT_RUN", "SOURCE_UNAVAILABLE", "OFFICIAL_HASH_NOT_YET_VERIFIED"}
STOP_FAILURE_CODES = {
    "SOURCE_SET_MISMATCH",
    "SOURCE_HASH_MISMATCH",
    "SOURCE_SIZE_MISMATCH",
    "REPRESENTATION_MISMATCH",
    "MAPPING_MISMATCH",
    "CUSTODY_VIOLATION",
    "RETAINED_FRAME_MISMATCH",
    "NONPOSITIVE_DOSE",
    "NONFINITE_MATRIX",
    "INTERNAL_VALIDATION_FAILURE",
}
EXPECTED_SOURCE_CHECKS: dict[str, dict[str, Any]] = {
    "level5_matrix": {
        "filename": "GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz",
        "role": "LEVEL5_MATRIX",
        "sha512": "9d078903d3d028f37b0bae584c1afe48f5bab0082e61f6e542de471674c78946cff710132b8e95beb997a39dc2dd6442fdda0fbb1cc9b2399ef21cf636975c9f",
    },
    "gene_info": {
        "filename": "GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz",
        "role": "GENE_ANNOTATION",
        "sha512": "b2df105ebf7a69799b23130d03b7da769bfd6ab83fd69cbb419c91c78ae069ae3e5d474e09d36e3ac4271f3b7fc56b24caaf1ac5ece9554ea7738b15535dfefd",
    },
    "sig_info": {
        "byte_size": 1943865,
        "filename": "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz",
        "role": "SIGNATURE_METADATA",
        "sha256": "b78284478d62029f600d4397334c538d363123110affd2454bf0055bd0678e01",
        "sha512": "8d16dfc3a8fdfba572797f2519f9bc96b687c3666c78d386b53fc997164dd2a8ab5953c0b323795ec7f62de5de4ddbd0285e79f8be48487156479dc8ee0128c9",
    },
    "pert_info": {
        "byte_size": 82376,
        "filename": "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz",
        "role": "PERTURBAGEN_METADATA",
        "sha256": "000171e8ce17cb00a3e80a907d97f0bc4218077eb4cb2ac03f4e0f9f4f2e5493",
        "sha512": "b0df8aaa5653c581bd69a3dddd6eaa64e6296a70f40f50b1b80a2854abbee17a9d66e874dc00657c045be738df521f2e673115c1aae9f5972e820e88f0032ddc",
    },
    "cell_info": {
        "byte_size": 2528,
        "filename": "GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz",
        "role": "CELL_METADATA",
        "sha256": "88c6ca5ff8bb3cf3af22c2eb8cbe769f9ae8e305a760959b18711877d730d61c",
        "sha512": "75b5d4cf9b6f3955bfe888ce22ae85134dd9fd053111c0f0d7b02298640269454267b0bdfcb2dc9ab562e0281b332703eb1d94337e57355945ccc3505b609b4a",
    },
    "gr_data2": {
        "byte_size": 867410,
        "filename": "41467_2017_1383_MOESM5_ESM.txt",
        "role": "GR_DATA2",
        "sha256": "ac74d5e002f9e8125bc544da09fc487ab8fd0521602f9dcf15bb1b674dc0572e",
    },
}

EXPECTED_PRIMARY_TOTALS = {"components": 105, "direct_ids": 105, "episodes": 4049}
EXPECTED_EXCLUDED_XZ_WITHOUT_M = {
    "action_authorized": False,
    "components": 2,
    "cross_source_candidate_inventory_direct_ids": 1,
    "direct_ids": 2,
    "episodes": 70,
    "identifiers_returned": False,
    "overlap_with_primary_components": 0,
    "overlap_with_primary_direct_ids": 0,
    "partitioned": False,
    "registry_authorized": False,
    "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
    "sensitivity_authorized": False,
    "signature_only_direct_ids": 1,
}


class ContractError(ValueError):
    """A frozen contract or completed report is invalid."""


class StructuralHold(ContractError):
    """The structural preflight is safely incomplete without a mismatch."""

    def __init__(self, failure_code: str):
        super().__init__(failure_code)
        self.failure_code = failure_code


class ReportedStructuralStop(ContractError):
    """A closed-schema completed report records a structural STOP."""

    def __init__(self, failure_code: str):
        super().__init__(failure_code)
        self.failure_code = failure_code


def load_json_strict(path: Path) -> dict[str, Any]:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ContractError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicates)
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot load {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"{path} root must be an object")
    return value


def require_keys(obj: dict[str, Any], expected: set[str], label: str) -> None:
    if not isinstance(obj, dict):
        raise ContractError(f"{label} must be an object")
    actual = set(obj)
    if actual != expected:
        raise ContractError(
            f"{label} keys differ; missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _u32(value: int, label: str) -> bytes:
    require(isinstance(value, int) and 0 <= value <= 0xFFFFFFFF, f"{label} exceeds uint32")
    return struct.pack(">I", value)


def _exact_utf8(raw: bytes, label: str) -> bytes:
    require(isinstance(raw, bytes) and len(raw) > 0, f"{label} must be non-empty bytes")
    try:
        decoded = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ContractError(f"{label} is not strict UTF-8") from exc
    require(decoded.encode("utf-8") == raw, f"{label} UTF-8 round trip differs")
    return raw


def _canonical_direct_id(raw: bytes, label: str) -> bytes:
    value = _exact_utf8(raw, label)
    text = value.decode("utf-8", errors="strict")
    require(text == text.strip(), f"{label} was not trimmed by the DATA contract")
    return value


def _read_u32(raw: bytes, offset: int, label: str) -> tuple[int, int]:
    require(isinstance(raw, bytes), f"{label} container must be bytes")
    require(0 <= offset <= len(raw) - 4, f"{label} uint32 is truncated")
    return struct.unpack(">I", raw[offset:offset + 4])[0], offset + 4


def _read_length_prefixed(raw: bytes, offset: int, label: str) -> tuple[bytes, int]:
    length, offset = _read_u32(raw, offset, f"{label} length")
    require(length > 0 and offset + length <= len(raw), f"{label} payload is empty or truncated")
    return raw[offset:offset + length], offset + length


def validate_component_bytes(raw: bytes, official_brdids: set[bytes] | None = None) -> tuple[bytes, ...]:
    require(isinstance(raw, bytes) and raw.startswith(COMPONENT_DOMAIN), "component bytes have wrong domain")
    count, offset = _read_u32(raw, len(COMPONENT_DOMAIN), "component member count")
    require(count > 0, "component member count is zero")
    members: list[bytes] = []
    for index in range(count):
        member, offset = _read_length_prefixed(raw, offset, f"component member {index}")
        _canonical_direct_id(member, f"component member {index}")
        if official_brdids is not None:
            require(member in official_brdids, f"component member {index} is not an exact official BRDid")
        members.append(member)
    require(offset == len(raw), "component bytes have trailing content")
    require(members == sorted(members) and len(set(members)) == len(members), "component members are not strictly canonical sorted unique bytes")
    return tuple(members)


def validate_episode_bytes(raw: bytes) -> tuple[bytes, bytes, bytes, bytes]:
    require(isinstance(raw, bytes) and raw.startswith(EPISODE_DOMAIN), "episode bytes have wrong domain")
    offset = len(EPISODE_DOMAIN)
    labels = ("batch", "cell", "direct BRDid", "canonical dose")
    fields: list[bytes] = []
    for label in labels:
        field, offset = _read_length_prefixed(raw, offset, f"episode {label}")
        _exact_utf8(field, f"episode {label}")
        fields.append(field)
    require(offset == len(raw), "episode bytes have trailing content")
    batch, _cell, direct_brdid, dose = fields
    require(batch in {b"LJP005", b"LJP006"}, "episode batch is noncanonical")
    _canonical_direct_id(direct_brdid, "episode direct BRDid")
    try:
        dose_text = dose.decode("ascii", errors="strict")
    except UnicodeDecodeError as exc:
        raise ContractError("episode canonical dose is not ASCII") from exc
    require(DOSE_CANONICAL.fullmatch(dose_text) is not None, "episode dose is noncanonical")
    return fields[0], fields[1], fields[2], fields[3]


def encode_component(
    member_brdids: Iterable[bytes],
    official_brdids: set[bytes],
) -> bytes:
    require(isinstance(official_brdids, set) and len(official_brdids) > 0, "official BRDid set is absent")
    members = list(member_brdids)
    require(len(members) > 0, "component must have at least one member")
    checked: list[bytes] = []
    for index, raw in enumerate(members):
        value = _canonical_direct_id(raw, f"component member {index}")
        require(value in official_brdids, f"component member {index} is not an exact official BRDid")
        checked.append(value)
    require(len(set(checked)) == len(checked), "component has a duplicate BRDid")
    ordered = sorted(checked)
    output = bytearray(COMPONENT_DOMAIN)
    output.extend(_u32(len(ordered), "component member count"))
    for value in ordered:
        output.extend(_u32(len(value), "component member length"))
        output.extend(value)
    encoded = bytes(output)
    validate_component_bytes(encoded, official_brdids)
    return encoded


def encode_episode(
    member_brdids: Iterable[bytes],
    batch: bytes,
    cell: bytes,
    direct_brdid: bytes,
    canonical_dose_um: bytes,
    official_brdids: set[bytes],
    official_cells: set[bytes],
) -> bytes:
    members = list(member_brdids)
    encode_component(members, official_brdids)
    batch = _exact_utf8(batch, "batch")
    require(batch in {b"LJP005", b"LJP006"}, "batch is not canonical LJP005/LJP006")
    cell = _exact_utf8(cell, "cell")
    require(cell in official_cells, "cell is not an exact official canonical cell ID")
    direct_brdid = _canonical_direct_id(direct_brdid, "direct BRDid")
    require(direct_brdid in official_brdids, "direct BRDid is not official")
    require(direct_brdid in set(members), "direct BRDid is not in its component")
    canonical_dose_um = _exact_utf8(canonical_dose_um, "canonical dose")
    try:
        dose_text = canonical_dose_um.decode("ascii", errors="strict")
    except UnicodeDecodeError as exc:
        raise ContractError("canonical dose is not ASCII") from exc
    require(DOSE_CANONICAL.fullmatch(dose_text) is not None, "dose is not canonical fixed-point micromolar text")
    fields = [batch, cell, direct_brdid, canonical_dose_um]
    output = bytearray(EPISODE_DOMAIN)
    for field in fields:
        output.extend(_u32(len(field), "episode field length"))
        output.extend(field)
    encoded = bytes(output)
    validate_episode_bytes(encoded)
    return encoded


def _frozen_ascii_label(value: str, allowed: Iterable[str], label: str) -> bytes:
    require(type(value) is str and value in set(allowed), f"{label} is not frozen")
    encoded = value.encode("ascii", errors="strict")
    require(len(encoded) > 0, f"{label} is empty")
    return encoded


def hash_frozen_episode_frame(
    frame_id: str,
    partition: str,
    episode_bytes: Iterable[bytes],
) -> str:
    frame = list(episode_bytes)
    require(len(frame) <= 0xFFFFFFFF, "frozen frame record count exceeds uint32")
    for episode in frame:
        validate_episode_bytes(episode)
    require(len(set(frame)) == len(frame), "frozen frame has duplicate episodes")
    frame_id_bytes = _frozen_ascii_label(frame_id, FRAME_IDS, "frame ID")
    partition_bytes = _frozen_ascii_label(partition, PARTITIONS, "partition")
    output = bytearray(EPISODE_FRAME_DOMAIN)
    for label, value in (("frame ID", frame_id_bytes), ("partition", partition_bytes)):
        output.extend(_u32(len(value), f"{label} length"))
        output.extend(value)
    output.extend(_u32(len(frame), "frozen frame record count"))
    for episode in sorted(frame):
        output.extend(_u32(len(episode), "frozen frame episode length"))
        output.extend(episode)
    return hashlib.sha256(bytes(output)).hexdigest()


def encode_action_map(
    records: Iterable[tuple[bytes, bool]],
    *,
    frozen_frame_episode_bytes: Iterable[bytes],
    frame_id: str,
    partition: str,
    expected_frame_sha256: str,
    expected_record_count: int,
) -> bytes:
    rows = list(records)
    frame = list(frozen_frame_episode_bytes)
    require(type(expected_record_count) is int and 0 <= expected_record_count <= 0xFFFFFFFF, "expected record count is invalid")
    require(len(frame) == expected_record_count, "frozen frame record count differs")
    actual_frame_sha256 = hash_frozen_episode_frame(frame_id, partition, frame)
    require(type(expected_frame_sha256) is str and HEX64.fullmatch(expected_frame_sha256) is not None, "expected frame digest is invalid")
    require(actual_frame_sha256 == expected_frame_sha256, "frozen frame digest differs")
    episode_rows = [row[0] for row in rows]
    for episode in episode_rows:
        validate_episode_bytes(episode)
    require(len(set(episode_rows)) == len(episode_rows), "action map has duplicate episodes")
    require(len(rows) == expected_record_count, "action-map record count differs from frozen frame")
    require(set(episode_rows) == set(frame), "action map is missing or adding a frozen-frame episode")
    require(all(type(row[1]) is bool for row in rows), "action map action must be bool")
    frame_id_bytes = _frozen_ascii_label(frame_id, FRAME_IDS, "frame ID")
    partition_bytes = _frozen_ascii_label(partition, PARTITIONS, "partition")
    output = bytearray(ACTION_MAP_DOMAIN)
    for label, value in (("frame ID", frame_id_bytes), ("partition", partition_bytes)):
        output.extend(_u32(len(value), f"{label} length"))
        output.extend(value)
    output.extend(bytes.fromhex(actual_frame_sha256))
    output.extend(_u32(len(rows), "action-map record count"))
    for episode, action in sorted(rows, key=lambda row: row[0]):
        output.extend(_u32(len(episode), "action-map episode length"))
        output.extend(episode)
        output.extend(b"\x01" if action else b"\x00")
    return bytes(output)


def validate_retained_component_frame(
    components: list[Iterable[bytes]],
    official_retained_brdids: set[bytes],
) -> list[bytes]:
    require(isinstance(official_retained_brdids, set) and len(official_retained_brdids) == 105, "official retained direct-ID set must contain exactly 105 IDs")
    for index, direct_id in enumerate(official_retained_brdids):
        _canonical_direct_id(direct_id, f"official retained direct ID {index}")
    require(len(components) == 105, "component split requires exactly 105 components")
    materialized = [list(component) for component in components]
    require(all(len(component) == 1 for component in materialized), "every retained component must be a singleton")
    encoded = [encode_component(component, official_retained_brdids) for component in materialized]
    member_rows = [validate_component_bytes(value, official_retained_brdids) for value in encoded]
    flattened = [member for members in member_rows for member in members]
    require(len(flattened) == len(set(flattened)), "retained components overlap in direct ID")
    require(set(flattened) == official_retained_brdids, "component union differs from official retained direct-ID set")
    require(len(set(encoded)) == 105, "canonical components must be unique")
    return encoded


def component_order(components: list[Iterable[bytes]], official_brdids: set[bytes]) -> list[bytes]:
    encoded = validate_retained_component_frame(components, official_brdids)
    return sorted(encoded, key=lambda raw: (hmac.new(SPLIT_KEY, raw, hashlib.sha256).digest(), raw))


def assign_partitions(
    components: list[Iterable[bytes]],
    official_brdids: set[bytes],
) -> dict[str, list[bytes]]:
    ordered = component_order(components, official_brdids)
    return {
        "LEARN": ordered[0:42],
        "CALIBRATION": ordered[42:63],
        "CERTIFICATION": ordered[63:84],
        "FINAL_LOCK": ordered[84:105],
    }


def assign_internal_folds(
    components: list[Iterable[bytes]],
    official_brdids: set[bytes],
    folds: int,
    purpose: str,
    outer_fold_index: int | None = None,
) -> dict[int, list[bytes]]:
    require(isinstance(folds, int) and folds >= 2, "internal fold count must be at least two")
    require(len(components) >= folds, "internal fold count exceeds component count")
    require(purpose in EXPECTED_FOLD_PURPOSES, "internal fold purpose is not frozen")
    require((outer_fold_index is not None) == purpose.endswith("_INNER"), "inner-fold outer index usage differs")
    if outer_fold_index is not None:
        require(type(outer_fold_index) is int and 0 <= outer_fold_index < 7, "inner-fold outer index must be zero through six")
    encoded = [encode_component(component, official_brdids) for component in components]
    require(len(set(encoded)) == len(encoded), "internal-fold canonical components must be unique")
    outer = "NA" if outer_fold_index is None else str(outer_fold_index)
    key = f"LINCS_LJP_GATE1_INTERNAL_FOLD_V1_20260818|{purpose}|{outer}".encode("utf-8")
    ordered = sorted(encoded, key=lambda raw: (hmac.new(key, raw, hashlib.sha256).digest(), raw))
    result = {fold: [] for fold in range(folds)}
    for rank, component in enumerate(ordered):
        result[rank % folds].append(component)
    return result


def validate_contract(contract: dict[str, Any]) -> None:
    require_keys(
        contract,
        {
            "access_state", "acquisition_model", "baselines", "claim_boundary", "component_disjointness",
            "evaluation", "failure_routes", "feature_contract", "hyperparameters", "missing_m", "numerical_implementation",
            "outcome_models", "protocol_id", "release_sequence", "schema_version",
            "sealed_evaluation_boundary", "source_binding", "structural_preflight",
            "technical_influence", "threshold_calibration",
        },
        "contract",
    )
    require(contract["schema_version"] == "2.0", "unexpected contract schema")
    require(contract["protocol_id"] == PROTOCOL, "unexpected contract protocol")
    require(
        contract["access_state"] == {
            "component_membership_viewed_by_analysis_team": False,
            "gr_endpoint_field_indexed_for_contract_authoring": False,
            "gr_endpoint_reduction_executed_for_contract_authoring": False,
            "gr_source_file_bytes_accessed_for_contract_authoring": False,
            "l1000_matrix_content_accessed_for_contract_authoring": False,
            "outcome_access_authorized_by_this_file": False,
        },
        "contract access state is not value-free",
    )
    source = contract["source_binding"]
    require(source["companion_data_contract_protocol_id"] == DATA_CONTRACT_PROTOCOL, "data-contract protocol differs")
    require(source["companion_data_contract_relative_path"] == "../DATA_CONTRACT/OFFICIAL_PAYLOAD_LOCK.json", "data-contract path differs")
    require(source["companion_data_contract_sha256"] == DATA_CONTRACT_SHA256, "data-contract digest differs")
    require(source["complete_case_exclusion_contract_protocol_id"] == COMPLETE_CASE_CONTRACT_PROTOCOL, "complete-case contract protocol differs")
    require(source["complete_case_exclusion_contract_relative_path"] == "../DATA_CONTRACT/COMPLETE_CASE_EXCLUSION_CONTRACT_V2.json", "complete-case contract path differs")
    require(source["complete_case_exclusion_contract_sha256"] == COMPLETE_CASE_CONTRACT_SHA256, "complete-case contract digest differs")
    require(source["gate0_return_sha256"] == GATE0_SHA256, "Gate 0 digest differs")
    require(source["expected_accession"] == "GSE70138", "accession differs")
    require(source["expected_source_level"] == "LEVEL_5", "source level differs")
    require(source["expected_source_profile"] == "MODZ_CONSENSUS_SIGNATURE", "profile differs")
    require(source["expected_feature_count"] == 978, "feature count differs")
    require(source["exact_six_source_set_required"] is True, "exact six-source set is not required")

    structural = contract["structural_preflight"]
    require(structural["exact_source_keys"] == list(EXPECTED_SOURCE_CHECKS), "structural source keys differ")
    require(structural["exact_source_roles"] == {name: row["role"] for name, row in EXPECTED_SOURCE_CHECKS.items()}, "structural source roles differ")
    require(structural["passing_route"] == "GO_STRUCTURAL_PREFLIGHT", "structural GO route differs")
    require(structural["not_yet_verified_without_mismatch"] == "HOLD_STRUCTURAL_PREFLIGHT", "structural HOLD route differs")
    require(structural["extra_missing_or_mismatched_source"] == "STOP_STRUCTURAL_CONTRACT", "structural STOP route differs")
    require(structural["gate1a_gr_access"] == {
        "metadata_fields_indexed": True,
        "metadata_parse_allowlist": ["cellline", "drugname", "ljpplate", "hmslid", "brdid", "conc", "biological_replicate"],
        "metadata_use": "AUTOMATED_EPISODE_MEMBERSHIP_RECONSTRUCTION_ONLY_WITH_DRUGNAME_AND_HMSLID_AUDIT_OR_GRAPH_ONLY",
        "prohibited_fields_indexed_or_decoded": ["relcellcnt", "grvalue"],
        "scientific_or_endpoint_reduction": False,
        "whole_file_hash_recorded_separately": True,
    }, "Gate 1A GR access contract differs")

    profile = contract["feature_contract"]["profile"]
    require(profile["expected_feature_count"] == 978, "profile feature count differs")
    require(profile["additional_replicate_collapse"] is False, "extra replicate collapse is permitted")
    require(profile["directly_measured_landmarks_only"] is True, "non-landmark features are permitted")
    require(contract["feature_contract"]["category_handling"]["one_hot_scaling"] == "UNSCALED_ZERO_ONE", "one-hot scaling differs")

    split = contract["component_disjointness"]
    require(split["primary_partitions"] == {"CALIBRATION": 21, "CERTIFICATION": 21, "FINAL_LOCK": 21, "LEARN": 42}, "partition sizes differ")
    serialization = split["identity_serialization"]
    require(serialization["component"]["domain_prefix_ascii_then_nul"] == "LINCS_LJP_COMPONENT_V1", "component domain differs")
    require(serialization["component"]["count_prefix"] == "UINT32_BIG_ENDIAN_MEMBER_COUNT", "component count prefix differs")
    require(serialization["component"]["member_prefix"] == "UINT32_BIG_ENDIAN_BYTE_LENGTH", "component member prefix differs")
    require(serialization["episode"]["domain_prefix_ascii_then_nul"] == "LINCS_LJP_EPISODE_V1", "episode domain differs")
    require(serialization["episode"]["field_prefix"] == "UINT32_BIG_ENDIAN_BYTE_LENGTH_PER_FIELD", "episode field prefix differs")
    require(serialization["episode"]["field_order"] == ["CANONICAL_BATCH_BYTES", "CANONICAL_CELL_BYTES", "EXACT_OFFICIAL_DIRECT_BRDID_BYTES", "CANONICAL_DOSE_UM_ASCII_BYTES"], "episode fields differ from the four-field DATA_CONTRACT key")
    require(serialization["episode"]["membership_validation_not_serialized"] == "DIRECT_BRDID_MUST_BE_AN_EXACT_MEMBER_OF_THE_SEPARATELY_CANONICALIZED_COMPONENT_BEFORE_ENCODING", "episode membership validation differs")
    assignment = split["primary_assignment"]
    require(assignment["canonical_message_bytes"] == "CANONICAL_COMPONENT_BYTES_V1", "split message bytes differ")
    require(assignment["hmac_key_utf8"] == SPLIT_KEY.decode(), "split HMAC key differs")
    require(assignment["no_balancing"] is True and assignment["no_rerandomization"] is True and assignment["no_stratified_rerandomization"] is True, "split can be rerandomized")
    require(assignment["partition_slices_zero_based_half_open"] == {"CALIBRATION": [42, 63], "CERTIFICATION": [63, 84], "FINAL_LOCK": [84, 105], "LEARN": [0, 42]}, "partition slices differ")
    internal = split["internal_fold_assignment"]
    require(internal["canonical_message_bytes"] == "CANONICAL_COMPONENT_BYTES_V1", "fold message bytes differ")
    require(internal["purposes"] == EXPECTED_FOLD_PURPOSES, "fold purposes differ")
    require(split["required_pairwise_component_overlap"] == 0, "component overlap is permitted")
    require(split["retained_frame_validation"] == {
        "component_count": 105,
        "component_member_count_each": 1,
        "direct_id_count": 105,
        "pairwise_member_overlap": 0,
        "union_rule": "EXACTLY_EQUALS_THE_OFFICIAL_GATE0_COMPLETE_XZM_PRIMARY_DIRECT_ID_SET_WITH_NO_MISSING_OR_EXTRA_ID",
    }, "retained singleton-frame validation differs")

    require(contract["hyperparameters"]["lambda_grid"] == EXPECTED_LAMBDAS, "lambda grid differs")
    require(contract["hyperparameters"]["tie_tolerance"] == "ABSOLUTE_1E_MINUS12", "lambda tie tolerance differs")
    require(contract["threshold_calibration"]["candidate_thresholds"] == EXPECTED_THRESHOLDS, "threshold grid differs")
    require("CALIBRATION_ACTION_DISTRIBUTION_V1_PASS" in contract["threshold_calibration"]["eligible_candidate_screens"], "calibration distribution screen is undefined")

    evaluation = contract["evaluation"]
    require_keys(
        evaluation,
        {
            "action_map_serialization",
            "activation",
            "activation_fraction",
            "certification",
            "false_selected_episode",
            "fdp",
            "final",
            "gross_gain",
            "minimum_component_equal_episode_activation_fraction_strictly_greater_than",
            "net_episode_value",
            "prediction_when_active",
            "prediction_when_inactive",
            "preoutcome_action_registry",
            "primary_preoutcome_support",
            "value",
        },
        "evaluation",
    )
    require_keys(
        evaluation["certification"],
        {"action_map_timing", "passing_route", "preoutcome_support_required"},
        "evaluation.certification",
    )
    require_keys(
        evaluation["fdp"],
        {
            "alpha",
            "component_quantity",
            "design_minimum_activated_components",
            "method",
            "primary",
            "tau",
            "tie_at_zero_net_gain_is_false",
        },
        "evaluation.fdp",
    )
    require_keys(
        evaluation["final"],
        {"action_map_timing", "one_opening", "rule_change_after_certification"},
        "evaluation.final",
    )
    require_keys(
        evaluation["value"],
        {"alpha", "component_value", "delta", "method", "primary", "required_lower_bound"},
        "evaluation.value",
    )
    require("LINCS_LJP_ACTION_MAP_V2" in evaluation["action_map_serialization"], "action-map domain is not frame-bound V2")
    require("REQUIRE_ACTION_EPISODE_SET_EXACTLY_EQUALS_HASH_BOUND_FROZEN_FRAME" in evaluation["action_map_serialization"], "action-map exact-frame binding is absent")
    action_registry = evaluation["preoutcome_action_registry"]
    require_keys(
        action_registry,
        {
            "action_manifest",
            "descriptive_oracle_exception",
            "frame_binding",
            "frames",
            "methods_hashed_before_any_certification_z_or_m",
            "post_outcome_change",
        },
        "evaluation.preoutcome_action_registry",
    )
    require(action_registry["frames"] == ["PRIMARY_LOCKED_4049_EVALUATION_PARTITIONS"], "preoutcome action-registry frames differ")
    require(action_registry["methods_hashed_before_any_certification_z_or_m"] == ["PRIMARY", "UNGATED_ENB", "RISK_ONLY_DESCRIPTIVE_SCAN", "VALUE_ONLY_DESCRIPTIVE_SCAN_IF_APPLICABLE_ELSE_RECORDED_NOT_APPLICABLE", "SHARED_SCORE_NO_JOINT_AUTHORIZATION", "HASH_RANDOM_MATCHED_100_ALL_REPLICATES", "X_ERROR_RISK_MATCHED", "METADATA_GAIN_MATCHED", "X_NORM_NOVELTY_MATCHED", "NEVER_Z", "ALWAYS_Z"], "preoutcome comparator action registry differs")
    require("OWN_DOMAIN_SEPARATED_EPISODE_FRAME_SHA256" in action_registry["frame_binding"], "partition-specific frame binding is absent")
    require(action_registry["post_outcome_change"] == "FORBIDDEN" and "DESCRIPTIVE_ONLY" in action_registry["descriptive_oracle_exception"], "preoutcome action registry permits adaptation")
    support = evaluation["primary_preoutcome_support"]
    require_keys(
        support,
        {
            "action_frames_frozen_before_certification_outcomes",
            "activated_components_minimum_in_each_partition",
            "component_equal_episode_activation_fraction_strictly_greater_than_in_each_partition",
            "must_pass_before_any_certification_z_or_m_access",
            "partitions",
            "support_denominator",
        },
        "evaluation.primary_preoutcome_support",
    )
    require("dual_preoutcome_support" not in evaluation, "obsolete dual support contract remains")
    require(support["action_frames_frozen_before_certification_outcomes"] == ["PRIMARY_LOCKED_4049"], "primary action frames differ")
    require(support["support_denominator"] == "PRIMARY_LOCKED_4049_ONLY", "support denominator differs")
    require(support["activated_components_minimum_in_each_partition"] == 14, "support component minimum differs")
    require(support["component_equal_episode_activation_fraction_strictly_greater_than_in_each_partition"] == 0.5395375244676814, "support activation fraction differs")
    require(evaluation["false_selected_episode"] == "ACTIVATED_AND_E_EQUALS_0_OR_ACTIVATED_AND_E_EQUALS_1_AND_GROSS_GAIN_LESS_THAN_OR_EQUAL_TO_0.02", "false definition differs")
    require(evaluation["net_episode_value"] == "IF_INACTIVE_THEN_0_ELSE_GROSS_GAIN_MINUS_0.02", "value definition differs")

    missing = contract["missing_m"]
    require(missing["primary_locked_episode_count"] == 4049, "primary locked denominator differs")
    require(missing["development_rule"]["invalid_m_in_learn_or_calibration"] == "STOP_DEVELOPMENT_M_FRAME_DRIFT", "development M route differs")
    require(missing["evaluation_rule"]["selected_e0"] == {"false_indicator": 1, "gross_gain": -2.0, "net_value": -2.02}, "selected E=0 rule differs")
    require(missing["evaluation_rule"]["inactive_any_e"]["net_value"] == 0.0, "inactive value differs")
    require(missing["evaluation_rule"]["stop_or_global_drop_after_action_hash"] == "FORBIDDEN", "evaluation can globally stop/drop")
    require(missing["estimand_scope"] == "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY", "estimand scope differs")
    require(missing["excluded_xz_without_m"] == EXPECTED_EXCLUDED_XZ_WITHOUT_M, "excluded XZ-without-M contract differs")
    require(missing["missing_only_generalization"] == "NOT_CLAIMED", "missing-only generalization differs")
    require("worst_case_sensitivity" not in missing, "excluded records retain sensitivity analysis")
    claim = contract["claim_boundary"]
    require(claim == {
        "complete_case_scope": "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY",
        "conditional_on_m_observability": True,
        "missing_at_random_claim": False,
        "missingness_robustness_claim": False,
        "primary_direct_id_count": 105,
        "primary_episode_count": 4049,
        "transport_to_excluded_xz_without_m_ids": False,
        "universe_expansion_to_107": False,
    }, "claim boundary differs")

    influence = contract["technical_influence"]
    calibration = influence["calibration_action_distribution"]
    require(calibration["id"] == "CALIBRATION_ACTION_DISTRIBUTION_V1", "calibration action-distribution ID differs")
    require(calibration["outcomes_used"] is False, "calibration action-distribution check uses outcomes")
    require(calibration["activated_component_minimum"] == 14, "calibration support minimum differs")
    require(calibration["activation_fraction_strictly_greater_than"] == 0.5395375244676814, "calibration fraction differs")
    require(influence["group_count"] == 12 and influence["use_as_independent_inference_units"] is False, "technical-group inference differs")

    baselines = contract["baselines"]
    require([row["id"] for row in baselines["registered_comparators"]] == ["UNGATED_ENB", "RISK_ONLY_DESCRIPTIVE_SCAN", "VALUE_ONLY_DESCRIPTIVE_SCAN", "SHARED_SCORE_NO_JOINT_AUTHORIZATION"], "comparator registry differs")
    for row in baselines["registered_comparators"][1:3]:
        require(row["category"] == "DESCRIPTIVE_LEARNED_COMPARATOR", "learned scan is not descriptive")
        require("NO_ERROR_CONTROL_NO_AUTHORIZATION" in row["inferential_status"], "descriptive learned scan implies authorization")
        serialized = json.dumps(row, sort_keys=True).upper()
        require(all(token not in serialized for token in ("FWER", "CERTIFIED", "SAFE_IMPROVEMENT", "_UCB", "_LCB", "ALPHA_")), "descriptive learned scan retains inferential wording")
    shared = baselines["registered_comparators"][3]
    require(shared["category"] == "ROUTE_ONLY_AUTHORIZATION_ABLATION" and shared["same_action_and_performance_as_primary"] is True, "shared-score ablation is not route-only")
    require(shared["superiority_comparison"] == "FORBIDDEN", "shared-score route ablation permits a superiority comparison")
    require(baselines["comparative_inference"] == "DESCRIPTIVE_ONLY_NO_ALGORITHMIC_SUPERIORITY_TEST_OR_CLAIM_IS_AUTHORIZED_BY_THIS_REGISTRY", "comparator registry permits an inferential superiority claim")
    require([row["id"] for row in baselines["structural_not_applicable_native_methods"]] == ["EDDI_FULL_AFA", "FULL_EVSI", "SPIBB", "CSPI_MT"], "structural N/A registry differs")
    require(all(row["status"] == "NOT_APPLICABLE" for row in baselines["structural_not_applicable_native_methods"]), "a structurally unavailable native method is mislabeled")
    require("NO_CURRENT_HEURISTIC" in baselines["terminology_prohibition"], "native-method terminology prohibition is absent")
    require("SCIENCE_ADVANCES_ROUTE_HOLD" in baselines["venue_claim_boundary"], "SA claim boundary is absent")

    failure_codes = [row["code"] for row in contract["failure_routes"]]
    require("HOLD_STRUCTURAL_PREFLIGHT" in failure_codes and "STOP_STRUCTURAL_CONTRACT" in failure_codes, "structural routes are absent")
    require("STOP_DEVELOPMENT_M_FRAME_DRIFT" in failure_codes, "development M route is absent")
    require("STOP_NUMERICAL_ENVIRONMENT" in failure_codes and "STOP_NUMERICAL_CONTRACT" in failure_codes, "numerical failure routes are absent")
    require("STOP_FRAME_DRIFT" not in failure_codes and "STOP_STRUCTURAL_PREFLIGHT" not in failure_codes, "obsolete failure route remains")
    require("PASS_CONDITIONAL_OBSERVED_M_ROBUSTNESS_HOLD" not in failure_codes, "obsolete conditional robustness route remains")
    require(failure_codes[-1] == "FINAL_PASS_COMPLETE_CASE_ONLY", "terminal PASS route differs")
    require(contract["failure_routes"][-1]["trigger"] == "FINAL_PRIMARY_COMPLETE_CASE_GATES_PASS", "terminal PASS detail differs")

    release_stages = [row["stage"] for row in contract["release_sequence"]]
    require(release_stages == ["GATE1A_STRUCTURAL_PREFLIGHT", "GATE1B_DEVELOPMENT", "GATE1C_RULE_FREEZE", "GATE1D_PRIMARY_PREOUTCOME_SUPPORT", "GATE1E_CERTIFICATION_INTERNAL_ATOMIC", "GATE1F_ATOMIC_FINAL_AND_SINGLE_TERMINAL_RETURN"], "release sequence differs")
    require(all(row["analysis_team_episode_value_release"] is False for row in contract["release_sequence"]), "a release stage returns episode values")
    sealed = contract["sealed_evaluation_boundary"]
    require(sealed["analysis_team_raw_episode_values_returned"] is False, "raw episode values can be returned")
    require(sealed["action_maps_frozen_before_evaluation_z_or_m_access"] is True, "evaluation can precede action freeze")
    require("NO_OUTWARD_CERT_RESULT_OR_HUMAN_DECISION_BETWEEN" in sealed["atomic_post_support_execution"], "post-support execution is not atomic")
    numerical = contract["numerical_implementation"]
    require(numerical == {
        "environment_and_parity_required_before_development": True,
        "outcome_access_if_binding_or_parity_fails": "FORBIDDEN",
        "protocol_id": "LINCS_LJP_GATE1_NUMERICAL_IMPLEMENTATION_V1_20260818",
        "reference_implementation_relative_path": "deterministic_ridge.py",
        "reference_implementation_sha256": REFERENCE_RIDGE_SHA256,
        "relative_path": "NUMERICAL_IMPLEMENTATION_CONTRACT.json",
        "sha256": NUMERICAL_CONTRACT_SHA256,
    }, "numerical implementation binding differs")
    require(contract["outcome_models"]["learner"] == "HASH_BOUND_DETERMINISTIC_WEIGHTED_RIDGE_GESVD_WITH_UNPENALIZED_INTERCEPT", "outcome numerical learner differs")
    require(contract["outcome_models"]["episode_weight_within_component"] == "ONE_DIVIDED_BY_NUMBER_OF_TRAINING_COMPONENTS_TIMES_NUMBER_OF_TRAINING_EPISODES_IN_COMPONENT_SO_ALL_WEIGHTS_SUM_TO_ONE", "outcome-model weights differ from numerical contract")


def validate_companion_data_contract(contract: dict[str, Any], contract_path: Path) -> None:
    relative = Path(contract["source_binding"]["companion_data_contract_relative_path"])
    require(not relative.is_absolute(), "companion data-contract path must be relative")
    target = (contract_path.parent / relative).resolve()
    try:
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
    except OSError as exc:
        raise ContractError(f"cannot hash companion data contract: {exc}") from exc
    require(actual == DATA_CONTRACT_SHA256, "companion data-contract file digest differs")


def validate_complete_case_contract(contract: dict[str, Any], contract_path: Path) -> None:
    relative = Path(contract["source_binding"]["complete_case_exclusion_contract_relative_path"])
    require(not relative.is_absolute(), "complete-case contract path must be relative")
    target = (contract_path.parent / relative).resolve()
    complete_case = load_json_strict(target)
    try:
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
    except OSError as exc:
        raise ContractError(f"cannot hash complete-case contract: {exc}") from exc
    require(actual == COMPLETE_CASE_CONTRACT_SHA256, "complete-case contract file digest differs")
    require_keys(
        complete_case,
        {
            "access_state", "claim_ceiling", "excluded_xz_without_m", "estimand_scope",
            "frame_expansion", "missing_only_generalization", "primary_complete_case_estimand",
            "primary_stage_time_unevaluability", "primary_totals", "protocol_id",
            "schema_version", "source_evidence",
        },
        "complete-case contract",
    )
    require(complete_case["protocol_id"] == COMPLETE_CASE_CONTRACT_PROTOCOL, "complete-case protocol differs")
    require(complete_case["schema_version"] == "2.0", "complete-case schema differs")
    require(complete_case["estimand_scope"] == "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY", "complete-case estimand scope differs")
    require(complete_case["primary_totals"] == EXPECTED_PRIMARY_TOTALS, "complete-case primary totals differ")
    require(complete_case["excluded_xz_without_m"] == EXPECTED_EXCLUDED_XZ_WITHOUT_M, "complete-case excluded aggregate differs")
    require(complete_case["missing_only_generalization"] == "NOT_CLAIMED", "complete-case generalization differs")
    require(complete_case["access_state"] == {
        "certification_outcomes_access": "UNOPENED",
        "development_outcomes_access": "UNOPENED",
        "final_outcomes_access": "UNOPENED",
        "frozen_before_gate1_outcome_access": True,
        "outcome_values_used_to_define_this_contract": False,
    }, "complete-case amendment is not outcome-unopened")
    require(complete_case["primary_stage_time_unevaluability"] == {
        "inactive_any_e_net_value": 0.0,
        "scope": "LOCKED_PRIMARY_CERTIFICATION_AND_FINAL_LOCK_EPISODES_ONLY",
        "selected_e0_false_indicator": 1,
        "selected_e0_gross_gain": -2.0,
        "selected_e0_net_value": -2.02,
        "status": "UNCHANGED_LEAST_FAVOURABLE_RULE",
    }, "primary stage-time E=0 rule differs")


def validate_numerical_binding(contract: dict[str, Any], contract_path: Path) -> None:
    binding = contract["numerical_implementation"]
    numerical_path = (contract_path.parent / binding["relative_path"]).resolve()
    reference_path = (contract_path.parent / binding["reference_implementation_relative_path"]).resolve()
    try:
        numerical_sha = hashlib.sha256(numerical_path.read_bytes()).hexdigest()
        reference_sha = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ContractError(f"cannot hash numerical implementation binding: {exc}") from exc
    require(numerical_sha == NUMERICAL_CONTRACT_SHA256, "numerical implementation contract digest differs")
    require(reference_sha == REFERENCE_RIDGE_SHA256, "reference ridge implementation digest differs")


def _validate_source_row(name: str, row: dict[str, Any], conclusion: str) -> None:
    expected = EXPECTED_SOURCE_CHECKS[name]
    require_keys(row, {"hash_algorithm", "hash_pass", "role", "size_pass"}, f"source_checks.{name}")
    algorithms = [field.upper() for field in ("sha256", "sha512") if field in expected]
    require(row["hash_algorithm"] == "_AND_".join(algorithms), f"{name} hash algorithm differs")
    require(row["role"] == expected["role"], f"{name} role differs")
    if conclusion == "GO_STRUCTURAL_PREFLIGHT":
        require(row["hash_pass"] is True, f"{name} hash did not pass")
        require(row["size_pass"] is (True if "byte_size" in expected else None), f"{name} size status differs")
    elif conclusion == "HOLD_STRUCTURAL_PREFLIGHT":
        require(row["hash_pass"] is None or row["hash_pass"] is True, f"{name} failed hash cannot HOLD")
        require((row["size_pass"] is None or row["size_pass"] is True) if "byte_size" in expected else row["size_pass"] is None, f"{name} failed size cannot HOLD")
    else:
        require(row["hash_pass"] is None or type(row["hash_pass"]) is bool, f"{name} hash status is invalid")
        require((row["size_pass"] is None or type(row["size_pass"]) is bool) if "byte_size" in expected else row["size_pass"] is None, f"{name} size status is invalid")


def _optional_passing_integer(value: Any, expected: int, label: str, conclusion: str) -> None:
    if conclusion == "GO_STRUCTURAL_PREFLIGHT":
        require(type(value) is int and value == expected, f"{label} differs")
    elif conclusion == "HOLD_STRUCTURAL_PREFLIGHT":
        require(value is None or (type(value) is int and value == expected), f"{label} mismatch cannot HOLD")
    else:
        require(value is None or (type(value) is int and value == expected), f"{label} is invalid")


def _validate_structural_scope(structural: dict[str, Any], conclusion: str) -> None:
    require_keys(
        structural,
        {"estimand_scope", "excluded_xz_without_m", "missing_only_generalization", "primary_totals"},
        "preflight.structural",
    )
    require(structural["estimand_scope"] == "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY", "structural estimand scope differs")
    require(structural["missing_only_generalization"] == "NOT_CLAIMED", "structural missing-only generalization differs")
    primary = structural["primary_totals"]
    excluded = structural["excluded_xz_without_m"]
    require_keys(primary, set(EXPECTED_PRIMARY_TOTALS), "preflight.structural.primary_totals")
    require_keys(excluded, set(EXPECTED_EXCLUDED_XZ_WITHOUT_M), "preflight.structural.excluded_xz_without_m")
    for key, expected in EXPECTED_EXCLUDED_XZ_WITHOUT_M.items():
        if type(expected) is not int:
            require(excluded[key] == expected, f"excluded_xz_without_m.{key} differs")
    numeric_values = [primary[key] for key in EXPECTED_PRIMARY_TOTALS]
    numeric_values.extend(
        excluded[key]
        for key, expected in EXPECTED_EXCLUDED_XZ_WITHOUT_M.items()
        if type(expected) is int
    )
    if conclusion == "GO_STRUCTURAL_PREFLIGHT":
        require(primary == EXPECTED_PRIMARY_TOTALS, "structural primary totals differ")
        require(excluded == EXPECTED_EXCLUDED_XZ_WITHOUT_M, "structural excluded aggregate differs")
    else:
        all_null = all(value is None for value in numeric_values)
        all_exact = primary == EXPECTED_PRIMARY_TOTALS and excluded == EXPECTED_EXCLUDED_XZ_WITHOUT_M
        require(all_null or all_exact, "structural numeric aggregates must be all null or exact")


def validate_preflight(report: dict[str, Any], contract_path: Path) -> None:
    require_keys(
        report,
        {"conclusion", "contract", "custody", "expression_integrity", "failure_code", "feature_universe", "mapping", "schema_version", "source_checks", "source_representation", "structural"},
        "preflight",
    )
    require(report["schema_version"] == "2.0", "unexpected preflight schema")
    conclusion = report["conclusion"]
    require(conclusion in {"GO_STRUCTURAL_PREFLIGHT", "HOLD_STRUCTURAL_PREFLIGHT", "STOP_STRUCTURAL_CONTRACT"}, "unknown structural route")
    allowed_codes = {
        "GO_STRUCTURAL_PREFLIGHT": GO_FAILURE_CODES,
        "HOLD_STRUCTURAL_PREFLIGHT": HOLD_FAILURE_CODES,
        "STOP_STRUCTURAL_CONTRACT": STOP_FAILURE_CODES,
    }[conclusion]
    failure_code = report["failure_code"]
    require(type(failure_code) is str and failure_code in allowed_codes, "failure code is not closed for the structural route")

    binding = report["contract"]
    require_keys(binding, {"companion_data_contract_protocol_id", "companion_data_contract_sha256", "complete_case_exclusion_contract_protocol_id", "complete_case_exclusion_contract_sha256", "contract_sha256", "gate0_return_sha256", "protocol_id"}, "preflight.contract")
    require(binding["protocol_id"] == PROTOCOL, "preflight protocol differs")
    require(binding["companion_data_contract_protocol_id"] == DATA_CONTRACT_PROTOCOL, "preflight data-contract protocol differs")
    require(binding["companion_data_contract_sha256"] == DATA_CONTRACT_SHA256, "preflight data-contract digest differs")
    require(binding["complete_case_exclusion_contract_protocol_id"] == COMPLETE_CASE_CONTRACT_PROTOCOL, "preflight complete-case protocol differs")
    require(binding["complete_case_exclusion_contract_sha256"] == COMPLETE_CASE_CONTRACT_SHA256, "preflight complete-case digest differs")
    require(binding["gate0_return_sha256"] == GATE0_SHA256, "preflight Gate 0 digest differs")
    contract_sha256 = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    if conclusion == "GO_STRUCTURAL_PREFLIGHT":
        require(binding["contract_sha256"] == contract_sha256, "preflight contract digest differs")
    else:
        require(binding["contract_sha256"] in {None, contract_sha256}, "preflight contract digest is invalid")

    custody = report["custody"]
    require_keys(custody, {"gr_source_access", "matrix_source_access", "only_aggregate_report_returned", "payload_modified", "scientific_episode_values_returned"}, "preflight.custody")
    require(custody["only_aggregate_report_returned"] is True, "return is not aggregate-only")
    require(custody["payload_modified"] is False, "source payload was modified")
    require(custody["scientific_episode_values_returned"] is False, "scientific values were returned")
    gr_access = custody["gr_source_access"]
    require_keys(gr_access, {"metadata_parse", "whole_file_hash"}, "preflight.custody.gr_source_access")
    whole_hash = gr_access["whole_file_hash"]
    require_keys(whole_hash, {"automated_full_file_byte_stream_access", "sha256_completed"}, "preflight.custody.gr_source_access.whole_file_hash")
    metadata = gr_access["metadata_parse"]
    require_keys(metadata, {"allowed_fields", "endpoint_reduction_executed", "episode_membership_reduction", "forbidden_fields_indexed_or_decoded", "manual_value_preview", "metadata_fields_indexed", "prohibited_fields", "scientific_value_analysis_executed"}, "preflight.custody.gr_source_access.metadata_parse")
    require(metadata["allowed_fields"] == ["cellline", "drugname", "ljpplate", "hmslid", "brdid", "conc", "biological_replicate"], "GR metadata allowlist differs")
    require(metadata["prohibited_fields"] == ["relcellcnt", "grvalue"], "GR prohibited-field list differs")
    matrix_access = custody["matrix_source_access"]
    require_keys(matrix_access, {"automated_content_scan", "feature_or_value_row_returned", "manual_value_preview", "scan_scope", "scientific_value_analysis_executed"}, "preflight.custody.matrix_source_access")
    require(matrix_access["scan_scope"] == ["DTYPE", "SHAPE", "ROW_INDEX", "COLUMN_INDEX", "FINITE_STATUS"], "matrix scan scope differs")
    if conclusion == "GO_STRUCTURAL_PREFLIGHT":
        require(whole_hash == {"automated_full_file_byte_stream_access": True, "sha256_completed": True}, "GR whole-file hash custody differs")
        require(metadata["metadata_fields_indexed"] is True and metadata["episode_membership_reduction"] is True, "GR identity metadata was not used for membership")
        require(metadata["forbidden_fields_indexed_or_decoded"] is False, "GR scientific fields were indexed or decoded")
        require(metadata["endpoint_reduction_executed"] is False and metadata["scientific_value_analysis_executed"] is False and metadata["manual_value_preview"] is False, "GR scientific access occurred in Gate 1A")
        require(matrix_access["automated_content_scan"] is True and matrix_access["feature_or_value_row_returned"] is False and matrix_access["manual_value_preview"] is False and matrix_access["scientific_value_analysis_executed"] is False, "matrix custody differs")
    elif conclusion == "HOLD_STRUCTURAL_PREFLIGHT":
        for key in whole_hash:
            require(whole_hash[key] is None or whole_hash[key] is True, f"GR {key} state is invalid for HOLD")
        for key in ("metadata_fields_indexed", "episode_membership_reduction"):
            require(metadata[key] is None or metadata[key] is True, f"GR {key} state is invalid for HOLD")
        require(metadata["forbidden_fields_indexed_or_decoded"] is False and metadata["endpoint_reduction_executed"] is False and metadata["scientific_value_analysis_executed"] is False and metadata["manual_value_preview"] is False, "GR custody violation cannot HOLD")
        require((matrix_access["automated_content_scan"] is None or matrix_access["automated_content_scan"] is True) and matrix_access["feature_or_value_row_returned"] is False and matrix_access["manual_value_preview"] is False and matrix_access["scientific_value_analysis_executed"] is False, "matrix custody violation cannot HOLD")
    else:
        for value in (*whole_hash.values(), metadata["metadata_fields_indexed"], metadata["episode_membership_reduction"], metadata["forbidden_fields_indexed_or_decoded"], metadata["endpoint_reduction_executed"], metadata["scientific_value_analysis_executed"], metadata["manual_value_preview"], matrix_access["automated_content_scan"], matrix_access["feature_or_value_row_returned"], matrix_access["manual_value_preview"], matrix_access["scientific_value_analysis_executed"]):
            require(value is None or type(value) is bool, "STOP custody state is invalid")

    require_keys(report["source_checks"], set(EXPECTED_SOURCE_CHECKS), "source_checks")
    for name in EXPECTED_SOURCE_CHECKS:
        _validate_source_row(name, report["source_checks"][name], conclusion)
    if conclusion == "STOP_STRUCTURAL_CONTRACT" and failure_code == "SOURCE_HASH_MISMATCH":
        require(any(row["hash_pass"] is False for row in report["source_checks"].values()), "source-hash STOP has no failed hash")
    if conclusion == "STOP_STRUCTURAL_CONTRACT" and failure_code == "SOURCE_SIZE_MISMATCH":
        require(any(row["size_pass"] is False for row in report["source_checks"].values()), "source-size STOP has no failed size")

    source = report["source_representation"]
    require_keys(source, {"accession", "data_level", "profile_semantics", "source_consensus_signature_used_once"}, "preflight.source_representation")
    require(source["accession"] == "GSE70138" and source["data_level"] == "LEVEL_5" and source["profile_semantics"] == "MODZ_CONSENSUS_SIGNATURE", "source representation differs")
    features = report["feature_universe"]
    require_keys(features, {"directly_measured_landmarks_only", "duplicate_feature_ids", "feature_count", "inferred_feature_count", "ordered_feature_ids_sha256", "x_z_identical_feature_ids_and_order"}, "preflight.feature_universe")
    require(features["directly_measured_landmarks_only"] is True and type(features["feature_count"]) is int and features["feature_count"] == 978 and type(features["inferred_feature_count"]) is int and features["inferred_feature_count"] == 0, "feature universe fixed fields differ")
    expression = report["expression_integrity"]
    require_keys(expression, {"additional_batch_correction_applied", "additional_characteristic_direction_applied", "additional_gene_filtering_applied", "additional_replicate_collapse_applied", "nonfinite_x_tokens", "nonfinite_z_tokens"}, "preflight.expression_integrity")
    require(all(expression[key] is False for key in ("additional_batch_correction_applied", "additional_characteristic_direction_applied", "additional_gene_filtering_applied", "additional_replicate_collapse_applied")), "forbidden expression transformation was recorded")

    _validate_structural_scope(report["structural"], conclusion)

    mapping = report["mapping"]
    require_keys(mapping, {"ambiguous_episode_time_mappings", "batch_cell_groups", "batches", "cells", "duplicate_episode_time_mappings", "max_source_profiles_per_episode_time", "nonpositive_primary_dose_count", "partition_counts", "retained_frame", "unmapped_primary_episodes", "x_time_hours", "z_time_hours"}, "preflight.mapping")
    for key, expected in {"batches": 2, "batch_cell_groups": 12, "cells": 6, "x_time_hours": 3, "z_time_hours": 24}.items():
        require(type(mapping[key]) is int and mapping[key] == expected, f"mapping.{key} differs")
    require_keys(mapping["partition_counts"], set(PARTITIONS), "preflight.mapping.partition_counts")
    primary_sum = 0
    expected_components = {"LEARN": 42, "CALIBRATION": 21, "CERTIFICATION": 21, "FINAL_LOCK": 21}
    for partition in PARTITIONS:
        row = mapping["partition_counts"][partition]
        require_keys(row, {"component_count", "primary_episode_count"}, f"preflight.mapping.partition_counts.{partition}")
        require(type(row["component_count"]) is int and row["component_count"] == expected_components[partition], f"{partition} component count differs")
        for key in ("primary_episode_count",):
            value = row[key]
            if conclusion == "GO_STRUCTURAL_PREFLIGHT":
                require(type(value) is int and value >= 0, f"{partition} {key} is invalid")
            else:
                require(value is None or (type(value) is int and value >= 0), f"{partition} {key} is invalid")
        if type(row["primary_episode_count"]) is int:
            primary_sum += row["primary_episode_count"]
    retained = mapping["retained_frame"]
    require_keys(retained, {"component_count", "direct_id_count", "official_retained_set_extra_count", "official_retained_set_missing_count", "official_retained_set_union_match", "pairwise_direct_id_overlap_count", "singleton_component_count"}, "preflight.mapping.retained_frame")
    require(retained["component_count"] == 105 and retained["direct_id_count"] == 105, "retained frame fixed counts differ")
    require(source["source_consensus_signature_used_once"] is None or type(source["source_consensus_signature_used_once"]) is bool, "source consensus status is invalid")
    require(features["duplicate_feature_ids"] is None or (type(features["duplicate_feature_ids"]) is int and features["duplicate_feature_ids"] >= 0), "duplicate feature count is invalid")
    require(features["x_z_identical_feature_ids_and_order"] is None or type(features["x_z_identical_feature_ids_and_order"]) is bool, "X/Z feature-order status is invalid")
    require(features["ordered_feature_ids_sha256"] is None or (type(features["ordered_feature_ids_sha256"]) is str and HEX64.fullmatch(features["ordered_feature_ids_sha256"]) is not None), "feature-order digest is invalid")
    for key in ("nonfinite_x_tokens", "nonfinite_z_tokens"):
        require(expression[key] is None or (type(expression[key]) is int and expression[key] >= 0), f"expression.{key} is invalid")
    for key in ("ambiguous_episode_time_mappings", "duplicate_episode_time_mappings", "max_source_profiles_per_episode_time", "unmapped_primary_episodes", "nonpositive_primary_dose_count"):
        require(mapping[key] is None or (type(mapping[key]) is int and mapping[key] >= 0), f"mapping.{key} is invalid")
    for key in ("official_retained_set_extra_count", "official_retained_set_missing_count", "pairwise_direct_id_overlap_count", "singleton_component_count"):
        require(retained[key] is None or (type(retained[key]) is int and retained[key] >= 0), f"retained_frame.{key} is invalid")
    require(retained["official_retained_set_union_match"] is None or type(retained["official_retained_set_union_match"]) is bool, "retained union status is invalid")

    if conclusion == "GO_STRUCTURAL_PREFLIGHT":
        require(source["source_consensus_signature_used_once"] is True, "source consensus was not used once")
        require(features["duplicate_feature_ids"] == 0 and features["x_z_identical_feature_ids_and_order"] is True, "feature universe differs")
        require(type(features["ordered_feature_ids_sha256"]) is str and HEX64.fullmatch(features["ordered_feature_ids_sha256"]) is not None, "feature-order digest is invalid")
        require(expression["nonfinite_x_tokens"] == 0 and expression["nonfinite_z_tokens"] == 0, "expression integrity differs")
        for key, expected in {"ambiguous_episode_time_mappings": 0, "duplicate_episode_time_mappings": 0, "max_source_profiles_per_episode_time": 1, "unmapped_primary_episodes": 0, "nonpositive_primary_dose_count": 0}.items():
            require(type(mapping[key]) is int and mapping[key] == expected, f"mapping.{key} differs")
        require(primary_sum == 4049, "partition episode counts do not sum to frozen primary total")
        require(retained == {"component_count": 105, "direct_id_count": 105, "official_retained_set_extra_count": 0, "official_retained_set_missing_count": 0, "official_retained_set_union_match": True, "pairwise_direct_id_overlap_count": 0, "singleton_component_count": 105}, "retained singleton frame differs")
    elif conclusion == "HOLD_STRUCTURAL_PREFLIGHT":
        require(source["source_consensus_signature_used_once"] is None or source["source_consensus_signature_used_once"] is True, "source consensus mismatch cannot HOLD")
        require(features["duplicate_feature_ids"] is None or features["duplicate_feature_ids"] == 0, "duplicate feature mismatch cannot HOLD")
        require(features["x_z_identical_feature_ids_and_order"] is None or features["x_z_identical_feature_ids_and_order"] is True, "X/Z feature-order mismatch cannot HOLD")
        require(features["ordered_feature_ids_sha256"] is None or (type(features["ordered_feature_ids_sha256"]) is str and HEX64.fullmatch(features["ordered_feature_ids_sha256"]) is not None), "feature-order digest is invalid")
        for key, expected in {"nonfinite_x_tokens": 0, "nonfinite_z_tokens": 0}.items():
            _optional_passing_integer(expression[key], expected, f"expression.{key}", conclusion)
        for key, expected in {"ambiguous_episode_time_mappings": 0, "duplicate_episode_time_mappings": 0, "max_source_profiles_per_episode_time": 1, "unmapped_primary_episodes": 0, "nonpositive_primary_dose_count": 0}.items():
            _optional_passing_integer(mapping[key], expected, f"mapping.{key}", conclusion)
        for key, expected in {"official_retained_set_extra_count": 0, "official_retained_set_missing_count": 0, "pairwise_direct_id_overlap_count": 0, "singleton_component_count": 105}.items():
            _optional_passing_integer(retained[key], expected, f"retained_frame.{key}", conclusion)
        require(retained["official_retained_set_union_match"] is None or retained["official_retained_set_union_match"] is True, "retained union mismatch cannot HOLD")
        if all(type(mapping["partition_counts"][partition]["primary_episode_count"]) is int for partition in PARTITIONS):
            require(primary_sum == 4049, "completed partition primary counts mismatch cannot HOLD")
        raise StructuralHold(failure_code)
    else:
        raise ReportedStructuralStop(failure_code)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--preflight", type=Path)
    args = parser.parse_args()
    try:
        contract = load_json_strict(args.contract)
        validate_contract(contract)
        validate_companion_data_contract(contract, args.contract)
        validate_complete_case_contract(contract, args.contract)
        validate_numerical_binding(contract, args.contract)
        status: dict[str, Any] = {
            "contract_protocol": PROTOCOL,
            "contract_status": "PASS",
            "outcome_access_authorized": False,
            "outcomes_used": False,
        }
        if args.preflight is not None:
            validate_preflight(load_json_strict(args.preflight), args.contract)
            status["preflight_status"] = "GO_STRUCTURAL_PREFLIGHT"
        print(json.dumps(status, sort_keys=True))
        return 0
    except StructuralHold as exc:
        print(json.dumps({"failure_code": exc.failure_code, "outcomes_used": False, "status": "HOLD_STRUCTURAL_PREFLIGHT"}, sort_keys=True))
        return 10
    except ReportedStructuralStop as exc:
        print(json.dumps({"failure_code": exc.failure_code, "outcomes_used": False, "status": "STOP_STRUCTURAL_CONTRACT"}, sort_keys=True))
        return 2
    except (ContractError, KeyError, OSError, TypeError):
        print(json.dumps({"failure_code": "INTERNAL_VALIDATION_FAILURE", "outcomes_used": False, "status": "STOP_STRUCTURAL_CONTRACT"}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
