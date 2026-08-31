"""Private retained-frame reconstruction and partition-gated GR decoding.

The structural pass decodes only the seven frozen GR identity fields.  The
``relcellcnt`` and ``grvalue`` byte ranges are neither sliced nor decoded, and
no endpoint-field locator is retained.  Only whole-row locations plus the
replicate identity are retained for a later capability-gated pass.
Nothing in this module is an outbox schema.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import hmac
import io
import math
import re
import struct
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .gctx_reader import RetainedFramePlanBinding, _seal_official_retained_frame_plan
from .source_verifier import (
    Gate1SafeError,
    ROLE_CELL,
    ROLE_GR,
    ROLE_PERT,
    ROLE_SIG,
    VerifiedSourceSet,
    _assert_current_source_set,
    _assert_open_source_unchanged,
    _assert_verified_source_role_current,
    _open_verified_source_descriptor,
    _verify_open_source,
)


TARGET_BATCHES = frozenset({"LJP005", "LJP006"})
TARGET_CELLS = frozenset({"BT20", "HS578T", "MCF10A", "MCF7", "MDAMB231", "SKBR3"})
PARTITIONS = ("LEARN", "CALIBRATION", "CERTIFICATION", "FINAL_LOCK")
OFFICIAL_PARTITION_COUNTS = MappingProxyType(
    {"LEARN": 42, "CALIBRATION": 21, "CERTIFICATION": 21, "FINAL_LOCK": 21}
)
OFFICIAL_COMPONENT_COUNT = 105
OFFICIAL_PRIMARY_COUNT = 4_049
OFFICIAL_EXCLUDED_XZ_WITHOUT_M_DIRECT_ID_COUNT = 2
OFFICIAL_EXCLUDED_XZ_WITHOUT_M_COMPONENT_COUNT = 2
OFFICIAL_EXCLUDED_XZ_WITHOUT_M_EPISODE_COUNT = 70
OFFICIAL_EXCLUDED_CANDIDATE_INVENTORY_DIRECT_ID_COUNT = 1
OFFICIAL_EXCLUDED_SIG_ONLY_DIRECT_ID_COUNT = 1
OFFICIAL_EXCLUDED_PRIMARY_OVERLAP_DIRECT_ID_COUNT = 0
OFFICIAL_EXCLUDED_PRIMARY_OVERLAP_COMPONENT_COUNT = 0
OFFICIAL_BATCH_COUNT = 2
OFFICIAL_CELL_COUNT = 6
OFFICIAL_BATCH_CELL_COUNT = 12
PRIOR_EXPOSURE_DIGESTS = frozenset(
    {
        "dcd818a7addf8a6ef3fb4d43bd8f0a5f3e0e43caec2c92a0dc8854267ce379e9",
        "00f5d259854d03afbb0e58bcaccaa959390d4b4b94a639dd80e13afe3321c225",
        "d48b90170f0ebd161ba9a6dabcb5ab379a028bd95a7e544ce41bcf63b54d9658",
    }
)

_MISSING_COMPONENT_TOKENS = frozenset({"", "na", "n/a", "null", "none", "-666"})
_GR_HEADER = (
    "cellline",
    "drugname",
    "ljpplate",
    "hmslid",
    "brdid",
    "conc",
    "relcellcnt",
    "grvalue",
    "biological_replicate",
)
_GR_METADATA_INDEXES = (0, 1, 2, 3, 4, 5, 8)
_GR_VALUE_INDEX = 7
_MODEL_COMPONENT_DOMAIN = b"LINCS_LJP_COMPONENT_V1\x00"
_MODEL_EPISODE_DOMAIN = b"LINCS_LJP_EPISODE_V1\x00"
_MODEL_SPLIT_KEY = b"LINCS_LJP_GATE1_COMPONENT_SPLIT_V1_20260818"
_FRAME_SEAL = object()
_SIGNATURE_PLAN_SEAL = object()
_CAPABILITY_SEAL = object()
_ENDPOINT_BATCH_SEAL = object()
_GCTX_BATCH_SEAL = object()
_GCTX_SCAN_SEAL = object()
_BATCH_CAPABILITY_SEAL = object()
_GCTX_BATCH_DOMAIN = b"LINCS_LJP_GATE1_PARTITION_GCTX_BATCH_V1\x00"
_ENDPOINT_BATCH_DOMAIN = b"LINCS_LJP_GATE1_PARTITION_ENDPOINT_BATCH_V1\x00"


def _stop(code: str) -> None:
    raise Gate1SafeError(code)


def _u32(value: int, code: str) -> bytes:
    if type(value) is not int or value < 0 or value > 0xFFFFFFFF:
        _stop(code)
    return struct.pack(">I", value)


def _strict_identity_text(
    raw: str, code: str, *, nfkc: bool, maximum: int = 5000
) -> str:
    if type(raw) is not str:
        _stop(code)
    value = unicodedata.normalize("NFKC", raw).strip() if nfkc else raw.strip()
    if (
        not value
        or len(value) > maximum
        or any(ord(character) < 32 for character in value)
    ):
        _stop(code)
    try:
        if value.encode("utf-8").decode("utf-8") != value:
            _stop(code)
    except UnicodeError:
        _stop(code)
    return value


def _normalize_header(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).strip().casefold()
    text = text.replace("µ", "u").replace("μ", "u")
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def _canonical_decimal(value: Decimal, code: str) -> str:
    if not value.is_finite() or value < 0:
        _stop(code)
    rendered = format(value.normalize(), "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered or "0"


def _canonical_dose_um(raw: str, *, explicit_unit: bool) -> str:
    text = unicodedata.normalize("NFKC", raw).strip().casefold()
    text = text.replace("µ", "u").replace("μ", "u").replace(" ", "")
    match = re.fullmatch(
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*(nm|um|mm)?",
        text,
    )
    if match is None or (explicit_unit and match.group(2) is None):
        _stop("DOSE_NOT_CANONICALIZABLE")
    try:
        dose = Decimal(match.group(1))
    except InvalidOperation:
        _stop("DOSE_NOT_CANONICALIZABLE")
    unit = match.group(2) or "um"
    if unit == "nm":
        dose /= Decimal(1000)
    elif unit == "mm":
        dose *= Decimal(1000)
    return _canonical_decimal(dose, "DOSE_NOT_CANONICALIZABLE")


def _canonical_time(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw).strip().casefold().replace(" ", "")
    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))(h|hr|hrs|hour|hours)", text)
    if match is None:
        _stop("TIME_NOT_CANONICALIZABLE")
    try:
        return _canonical_decimal(Decimal(match.group(1)), "TIME_NOT_CANONICALIZABLE")
    except InvalidOperation:
        _stop("TIME_NOT_CANONICALIZABLE")


def _canonical_batch_gr(raw: str) -> str:
    match = re.fullmatch(r"\s*LJP0*(\d+)\s*", raw, flags=re.IGNORECASE)
    if match is None:
        _stop("BATCH_NOT_CANONICALIZABLE")
    number = int(match.group(1))
    if number < 0 or number > 999:
        _stop("BATCH_NOT_CANONICALIZABLE")
    return f"LJP{number:03d}"


def _leading_batch_sig(raw: str) -> str | None:
    value = unicodedata.normalize("NFKC", raw).strip()
    match = re.match(r"^(LJP\d{3})(?:[_:])", value)
    if match is not None:
        return match.group(1)
    if "LJP" in value.upper():
        _stop("SIG_BATCH_NOT_CANONICALIZABLE")
    return None


def _component_token(raw: str, kind: str) -> tuple[str | None, bool]:
    value = raw.strip()
    if value.casefold() in _MISSING_COMPONENT_TOKENS:
        return None, False
    if any(ord(character) < 32 for character in value):
        return None, True
    if kind == "H":
        return (value, False) if len(value) <= 100 else (None, True)
    if kind == "I":
        valid = re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", value) is not None
        return (value, False) if valid else (None, True)
    if kind == "S":
        return (value, False) if len(value) <= 5000 else (None, True)
    _stop("INTERNAL_FRAME_ERROR")


def _exposure_digest(cell: str, name: str, dose: str) -> str:
    return hashlib.sha256(f"{cell}|{name}|{dose}".encode("utf-8")).hexdigest()


def _hash_records(domain: bytes, records: Iterable[bytes]) -> str:
    ordered = sorted(records)
    if len(ordered) != len(set(ordered)):
        _stop("PRIVATE_COMMITMENT_DUPLICATE_RECORD")
    payload = bytearray(domain)
    payload.extend(_u32(len(ordered), "PRIVATE_COMMITMENT_COUNT_OVERFLOW"))
    for record in ordered:
        payload.extend(_u32(len(record), "PRIVATE_COMMITMENT_LENGTH_OVERFLOW"))
        payload.extend(record)
    return hashlib.sha256(bytes(payload)).hexdigest()


# Isolated byte adapter for the final MODEL validator serialization contract.
def _model_component_bytes(members: Sequence[str], official_ids: set[str]) -> bytes:
    if not members or len(members) != len(set(members)):
        _stop("COMPONENT_MEMBERSHIP_INVALID")
    encoded: list[bytes] = []
    for member in members:
        if member not in official_ids or member != member.strip():
            _stop("COMPONENT_MEMBERSHIP_INVALID")
        try:
            raw = member.encode("utf-8", errors="strict")
        except UnicodeError:
            _stop("COMPONENT_MEMBERSHIP_INVALID")
        if not raw:
            _stop("COMPONENT_MEMBERSHIP_INVALID")
        encoded.append(raw)
    encoded.sort()
    output = bytearray(_MODEL_COMPONENT_DOMAIN)
    output.extend(_u32(len(encoded), "COMPONENT_COUNT_OVERFLOW"))
    for raw in encoded:
        output.extend(_u32(len(raw), "COMPONENT_MEMBER_LENGTH_OVERFLOW"))
        output.extend(raw)
    return bytes(output)


def _model_episode_bytes(
    episode: "_EpisodeKey", component_members: Sequence[str]
) -> bytes:
    if episode.direct_id not in component_members:
        _stop("EPISODE_COMPONENT_MEMBERSHIP_INVALID")
    fields = (
        episode.batch.encode("utf-8"),
        episode.cell.encode("utf-8"),
        episode.direct_id.encode("utf-8"),
        episode.dose_um.encode("ascii"),
    )
    output = bytearray(_MODEL_EPISODE_DOMAIN)
    for raw in fields:
        if not raw:
            _stop("EPISODE_FIELD_EMPTY")
        output.extend(_u32(len(raw), "EPISODE_FIELD_LENGTH_OVERFLOW"))
        output.extend(raw)
    return bytes(output)


@dataclass(frozen=True, order=True, repr=False)
class _EpisodeKey:
    batch: str
    cell: str
    direct_id: str
    dose_um: str

    @property
    def biological(self) -> tuple[str, str, str]:
        return (self.cell, self.direct_id, self.dose_um)


@dataclass(frozen=True, order=True, repr=False)
class _GrRowLocator:
    row_start: int
    row_length: int
    replicate_token: str

    def __post_init__(self) -> None:
        if (
            type(self.row_start) is not int
            or self.row_start < 0
            or type(self.row_length) is not int
            or self.row_length < 1
        ):
            _stop("GR_ROW_LOCATOR_INVALID")


@dataclass(frozen=True, repr=False)
class _SignatureRecord:
    sig_id: str
    distil_ids: tuple[str, ...]


@dataclass(frozen=True, repr=False)
class _EpisodeRecord:
    key: _EpisodeKey
    episode_bytes: bytes
    component_bytes: bytes
    partition: str
    x: _SignatureRecord
    z: _SignatureRecord
    gr_row_locators: tuple[_GrRowLocator, ...]
    technical_group: tuple[str, str]


@dataclass(frozen=True)
class _FrameExpectations:
    component_count: int
    primary_count: int
    excluded_xz_without_m_direct_id_count: int
    excluded_xz_without_m_component_count: int
    excluded_xz_without_m_episode_count: int
    excluded_candidate_inventory_direct_id_count: int
    excluded_sig_only_direct_id_count: int
    excluded_primary_overlap_direct_id_count: int
    excluded_primary_overlap_component_count: int
    partition_counts: Mapping[str, int]
    batch_count: int
    cell_count: int
    batch_cell_count: int
    prior_exposure_digests: frozenset[str]

    def __post_init__(self) -> None:
        integer_fields = (
            self.component_count,
            self.primary_count,
            self.excluded_xz_without_m_direct_id_count,
            self.excluded_xz_without_m_component_count,
            self.excluded_xz_without_m_episode_count,
            self.excluded_candidate_inventory_direct_id_count,
            self.excluded_sig_only_direct_id_count,
            self.excluded_primary_overlap_direct_id_count,
            self.excluded_primary_overlap_component_count,
            self.batch_count,
            self.cell_count,
            self.batch_cell_count,
        )
        if any(type(value) is not int or value < 0 for value in integer_fields):
            _stop("FRAME_EXPECTATION_COUNTS_INVALID")
        if set(self.partition_counts) != set(PARTITIONS):
            _stop("FRAME_EXPECTATION_PARTITIONS_INVALID")
        if sum(self.partition_counts.values()) != self.component_count:
            _stop("FRAME_EXPECTATION_PARTITIONS_INVALID")
        if any(
            type(value) is not int or value < 0
            for value in self.partition_counts.values()
        ):
            _stop("FRAME_EXPECTATION_PARTITIONS_INVALID")
        if self.component_count <= 0:
            _stop("FRAME_EXPECTATION_COUNTS_INVALID")


_OFFICIAL_EXPECTATIONS = _FrameExpectations(
    component_count=OFFICIAL_COMPONENT_COUNT,
    primary_count=OFFICIAL_PRIMARY_COUNT,
    excluded_xz_without_m_direct_id_count=(
        OFFICIAL_EXCLUDED_XZ_WITHOUT_M_DIRECT_ID_COUNT
    ),
    excluded_xz_without_m_component_count=(
        OFFICIAL_EXCLUDED_XZ_WITHOUT_M_COMPONENT_COUNT
    ),
    excluded_xz_without_m_episode_count=OFFICIAL_EXCLUDED_XZ_WITHOUT_M_EPISODE_COUNT,
    excluded_candidate_inventory_direct_id_count=(
        OFFICIAL_EXCLUDED_CANDIDATE_INVENTORY_DIRECT_ID_COUNT
    ),
    excluded_sig_only_direct_id_count=OFFICIAL_EXCLUDED_SIG_ONLY_DIRECT_ID_COUNT,
    excluded_primary_overlap_direct_id_count=(
        OFFICIAL_EXCLUDED_PRIMARY_OVERLAP_DIRECT_ID_COUNT
    ),
    excluded_primary_overlap_component_count=(
        OFFICIAL_EXCLUDED_PRIMARY_OVERLAP_COMPONENT_COUNT
    ),
    partition_counts=OFFICIAL_PARTITION_COUNTS,
    batch_count=OFFICIAL_BATCH_COUNT,
    cell_count=OFFICIAL_CELL_COUNT,
    batch_cell_count=OFFICIAL_BATCH_CELL_COUNT,
    prior_exposure_digests=PRIOR_EXPOSURE_DIGESTS,
)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[tuple[str, str], tuple[str, str]] = {}
        self.rank: dict[tuple[str, str], int] = {}

    def add(self, node: tuple[str, str]) -> None:
        if node not in self.parent:
            self.parent[node] = node
            self.rank[node] = 0

    def find(self, node: tuple[str, str]) -> tuple[str, str]:
        self.add(node)
        if self.parent[node] != node:
            self.parent[node] = self.find(self.parent[node])
        return self.parent[node]

    def union(self, left: tuple[str, str], right: tuple[str, str]) -> None:
        left = self.find(left)
        right = self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1


@dataclass(frozen=True, repr=False)
class _Pert:
    official_ids: frozenset[str]
    name_to_ids: Mapping[str, frozenset[str]]
    inchikeys: Mapping[str, frozenset[str]]
    smiles: Mapping[str, frozenset[str]]
    invalid_inchikey_ids: frozenset[str]
    invalid_smiles_ids: frozenset[str]


@dataclass(frozen=True, repr=False)
class _Sig:
    x: Mapping[_EpisodeKey, _SignatureRecord]
    z: Mapping[_EpisodeKey, _SignatureRecord]
    direct_ids: frozenset[str]
    exposures: Mapping[str, tuple[str, str, str]]


@dataclass(frozen=True, repr=False)
class _Gr:
    row_locators: Mapping[_EpisodeKey, tuple[_GrRowLocator, ...]]
    direct_ids: frozenset[str]
    hmsl: Mapping[str, frozenset[str]]
    scheduled_biological: frozenset[tuple[str, str, str]]


def _gunzip(raw: bytes, code: str) -> bytes:
    try:
        return gzip.decompress(raw)
    except (OSError, EOFError, gzip.BadGzipFile):
        _stop(code)


def _tsv_rows(raw: bytes, code: str) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
    try:
        text = raw.decode("utf-8-sig", errors="strict")
        reader = csv.reader(io.StringIO(text, newline=""), delimiter="\t", strict=True)
        rows = list(reader)
    except (UnicodeError, csv.Error):
        _stop(code)
    if not rows or not rows[0] or len(rows[0]) != len(set(rows[0])):
        _stop(code)
    width = len(rows[0])
    if any(len(row) != width for row in rows[1:] if row):
        _stop(code)
    return tuple(rows[0]), [tuple(row) for row in rows[1:] if row]


def _parse_cells(raw_gzip: bytes) -> frozenset[str]:
    header, rows = _tsv_rows(
        _gunzip(raw_gzip, "CELL_METADATA_GZIP_INVALID"), "CELL_METADATA_INVALID"
    )
    required = {"cell_id", "cell_type", "base_cell_id"}
    if not required.issubset(header):
        _stop("CELL_METADATA_HEADER_INVALID")
    index = header.index("cell_id")
    cells: set[str] = set()
    for row in rows:
        cell = _strict_identity_text(
            row[index], "CELL_ID_INVALID", nfkc=True, maximum=80
        )
        if cell in cells:
            _stop("CELL_ID_DUPLICATE")
        cells.add(cell)
    if not TARGET_CELLS.issubset(cells):
        _stop("TARGET_CELL_NOT_OFFICIAL")
    return frozenset(cells)


def _parse_pert(raw_gzip: bytes) -> _Pert:
    header, rows = _tsv_rows(
        _gunzip(raw_gzip, "PERT_METADATA_GZIP_INVALID"), "PERT_METADATA_INVALID"
    )
    expected = frozenset(
        {"pert_id", "canonical_smiles", "inchi_key", "pert_iname", "pert_type"}
    )
    if len(header) != len(expected) or frozenset(header) != expected:
        _stop("PERT_METADATA_HEADER_INVALID")
    column = {name: index for index, name in enumerate(header)}
    official: set[str] = set()
    names: dict[str, set[str]] = defaultdict(set)
    inchikeys: dict[str, set[str]] = defaultdict(set)
    smiles: dict[str, set[str]] = defaultdict(set)
    invalid_ik: set[str] = set()
    invalid_smiles: set[str] = set()
    for row in rows:
        if row[column["pert_type"]].strip() != "trt_cp":
            continue
        direct_id = _strict_identity_text(
            row[column["pert_id"]],
            "PERT_DIRECT_ID_INVALID",
            nfkc=False,
            maximum=100,
        )
        official.add(direct_id)
        try:
            name = _strict_identity_text(
                row[column["pert_iname"]],
                "PERT_NAME_INVALID",
                nfkc=True,
                maximum=200,
            )
        except Gate1SafeError:
            name = None
        if name is not None:
            names[name].add(direct_id)
        inchikey, ik_invalid = _component_token(row[column["inchi_key"]], "I")
        canonical_smiles, smiles_invalid = _component_token(
            row[column["canonical_smiles"]], "S"
        )
        if ik_invalid:
            invalid_ik.add(direct_id)
        elif inchikey is not None:
            inchikeys[direct_id].add(inchikey)
        if smiles_invalid:
            invalid_smiles.add(direct_id)
        elif canonical_smiles is not None:
            smiles[direct_id].add(canonical_smiles)
    if not official:
        _stop("PERT_OFFICIAL_SET_EMPTY")
    return _Pert(
        official_ids=frozenset(official),
        name_to_ids=MappingProxyType(
            {key: frozenset(value) for key, value in names.items()}
        ),
        inchikeys=MappingProxyType(
            {key: frozenset(value) for key, value in inchikeys.items()}
        ),
        smiles=MappingProxyType(
            {key: frozenset(value) for key, value in smiles.items()}
        ),
        invalid_inchikey_ids=frozenset(invalid_ik),
        invalid_smiles_ids=frozenset(invalid_smiles),
    )


def _parse_distil(raw: str) -> tuple[str, ...]:
    value = raw.strip()
    tokens = tuple(token for token in re.split(r"[|;]", value) if token)
    if not tokens or len(tokens) != len(set(tokens)):
        _stop("L1000_REPLICATE_MEMBERSHIP_INVALID")
    for token in tokens:
        _strict_identity_text(
            token, "L1000_REPLICATE_MEMBERSHIP_INVALID", nfkc=False, maximum=500
        )
    return tokens


def _parse_sig(
    raw_gzip: bytes,
    expected_fields: tuple[str, ...],
    cells: frozenset[str],
    pert: _Pert,
    prior_digests: frozenset[str],
) -> _Sig:
    header, rows = _tsv_rows(
        _gunzip(raw_gzip, "SIG_METADATA_GZIP_INVALID"), "SIG_METADATA_INVALID"
    )
    if header != expected_fields:
        _stop("SIG_METADATA_HEADER_INVALID")
    column = {name: header.index(name) for name in header}
    x: dict[_EpisodeKey, _SignatureRecord] = {}
    z: dict[_EpisodeKey, _SignatureRecord] = {}
    direct_ids: set[str] = set()
    exposures: dict[str, tuple[str, str, str]] = {}
    seen_sig_ids: set[str] = set()
    for row in rows:
        if row[column["pert_type"]].strip() != "trt_cp":
            continue
        sig_id = _strict_identity_text(
            row[column["sig_id"]], "SIG_ID_INVALID", nfkc=False, maximum=500
        )
        if sig_id in seen_sig_ids:
            _stop("SIG_ID_DUPLICATE")
        seen_sig_ids.add(sig_id)
        batch = _leading_batch_sig(sig_id)
        if batch is None:
            continue
        if batch not in TARGET_BATCHES:
            continue
        cell = _strict_identity_text(
            row[column["cell_id"]], "SIG_CELL_INVALID", nfkc=True, maximum=80
        )
        if cell not in TARGET_CELLS:
            continue
        if cell not in cells:
            _stop("SIG_CELL_NOT_OFFICIAL")
        time = _canonical_time(row[column["pert_itime"]])
        if time not in {"3", "24"}:
            continue
        direct_id = _strict_identity_text(
            row[column["pert_id"]], "SIG_DIRECT_ID_INVALID", nfkc=False, maximum=100
        )
        if direct_id not in pert.official_ids:
            _stop("SIG_DIRECT_ID_NOT_OFFICIAL")
        dose = _canonical_dose_um(row[column["pert_idose"]], explicit_unit=True)
        episode = _EpisodeKey(batch, cell, direct_id, dose)
        record = _SignatureRecord(sig_id, _parse_distil(row[column["distil_id"]]))
        target = x if time == "3" else z
        if episode in target:
            _stop("L1000_EPISODE_TIME_NOT_UNIQUE")
        target[episode] = record
        direct_ids.add(direct_id)
        try:
            name = _strict_identity_text(
                row[column["pert_iname"]], "SIG_NAME_INVALID", nfkc=True, maximum=200
            )
        except Gate1SafeError:
            name = None
        if name is not None:
            digest = _exposure_digest(cell, name, dose)
            if digest in prior_digests:
                if pert.name_to_ids.get(name) != frozenset({direct_id}):
                    _stop("PRIOR_EXPOSURE_IDENTITY_AMBIGUOUS")
                prior = exposures.get(digest)
                if prior is not None and prior != episode.biological:
                    _stop("PRIOR_EXPOSURE_IDENTITY_AMBIGUOUS")
                exposures[digest] = episode.biological
    if not x or not z:
        _stop("L1000_TARGET_TIME_EMPTY")
    return _Sig(
        x=MappingProxyType(x),
        z=MappingProxyType(z),
        direct_ids=frozenset(direct_ids),
        exposures=MappingProxyType(exposures),
    )


def _line_field_spans(line: bytes) -> tuple[tuple[int, int], ...]:
    content_end = len(line)
    while content_end and line[content_end - 1] in {10, 13}:
        content_end -= 1
    spans: list[tuple[int, int]] = []
    start = 0
    for index in range(content_end):
        if line[index] == 9:
            spans.append((start, index))
            start = index + 1
    spans.append((start, content_end))
    return tuple(spans)


def _decode_gr_metadata(
    line: bytes, spans: tuple[tuple[int, int], ...], index: int
) -> str:
    if index not in _GR_METADATA_INDEXES:
        _stop("GR_FORBIDDEN_FIELD_DECODE_ATTEMPT")
    start, end = spans[index]
    try:
        return line[start:end].decode("utf-8-sig", errors="strict")
    except UnicodeError:
        _stop("GR_METADATA_UTF8_INVALID")


def _decode_structural_gr_metadata_fields(line: bytes) -> Mapping[int, str]:
    """Decode allowlisted columns while never retaining forbidden field spans."""

    content_end = len(line)
    while content_end and line[content_end - 1] in {10, 13}:
        content_end -= 1
    decoded: dict[int, str] = {}
    column = 0
    start = 0
    for index in range(content_end + 1):
        if index != content_end and line[index] != 9:
            continue
        if column in _GR_METADATA_INDEXES:
            try:
                decoded[column] = line[start:index].decode(
                    "utf-8-sig", errors="strict"
                )
            except UnicodeError:
                _stop("GR_METADATA_UTF8_INVALID")
        column += 1
        start = index + 1
    if column != len(_GR_HEADER) or set(decoded) != set(_GR_METADATA_INDEXES):
        _stop("GR_ROW_WIDTH_INVALID")
    return MappingProxyType(decoded)


def _parse_gr(raw: bytes, cells: frozenset[str], pert: _Pert) -> _Gr:
    lines = raw.splitlines(keepends=True)
    header_line: int | None = None
    offsets: list[int] = []
    cursor = 0
    for line in lines:
        offsets.append(cursor)
        cursor += len(line)
    for index, line in enumerate(lines[:100]):
        spans = _line_field_spans(line)
        if len(spans) != len(_GR_HEADER):
            continue
        try:
            decoded = tuple(
                _normalize_header(line[start:end].decode("utf-8-sig", errors="strict"))
                for start, end in spans
            )
        except UnicodeError:
            continue
        if decoded == _GR_HEADER:
            header_line = index
            break
    if header_line is None:
        _stop("GR_HEADER_INVALID")
    row_locators: dict[_EpisodeKey, dict[str, _GrRowLocator]] = defaultdict(dict)
    hmsl: dict[str, set[str]] = defaultdict(set)
    direct_ids: set[str] = set()
    biological: set[tuple[str, str, str]] = set()
    for line_index in range(header_line + 1, len(lines)):
        line = lines[line_index]
        if line.rstrip(b"\r\n\t ") == b"":
            continue
        metadata = _decode_structural_gr_metadata_fields(line)
        batch = _canonical_batch_gr(metadata[2])
        if batch not in TARGET_BATCHES:
            continue
        cell = _strict_identity_text(
            metadata[0],
            "GR_CELL_INVALID",
            nfkc=True,
            maximum=80,
        )
        if cell not in TARGET_CELLS:
            continue
        if cell not in cells:
            _stop("GR_CELL_NOT_OFFICIAL")
        direct_id = _strict_identity_text(
            metadata[4],
            "GR_DIRECT_ID_INVALID",
            nfkc=False,
            maximum=100,
        )
        if direct_id not in pert.official_ids:
            _stop("GR_DIRECT_ID_NOT_OFFICIAL")
        dose = _canonical_dose_um(
            metadata[5], explicit_unit=False
        )
        episode = _EpisodeKey(batch, cell, direct_id, dose)
        replicate = _strict_identity_text(
            metadata[8],
            "GR_REPLICATE_TOKEN_INVALID",
            nfkc=False,
            maximum=100,
        )
        if replicate in row_locators[episode]:
            _stop("GR_DUPLICATE_REPLICATE_MEMBERSHIP")
        locator = _GrRowLocator(
            row_start=offsets[line_index],
            row_length=len(line),
            replicate_token=replicate,
        )
        row_locators[episode][replicate] = locator
        direct_ids.add(direct_id)
        biological.add(episode.biological)
        token, invalid = _component_token(metadata[3], "H")
        if invalid:
            _stop("GR_HMSL_TOKEN_INVALID")
        if token is not None:
            hmsl[direct_id].add(token)
        # DrugName is deliberately decoded as allowed metadata but never joins
        # an episode or repairs an identity.
        _ = metadata[1]
    if not row_locators:
        _stop("GR_TARGET_MEMBERSHIP_EMPTY")
    return _Gr(
        row_locators=MappingProxyType(
            {
                episode: tuple(
                    sorted(
                        rows.values(),
                        key=lambda item: item.replicate_token.encode("utf-8"),
                    )
                )
                for episode, rows in row_locators.items()
            }
        ),
        direct_ids=frozenset(direct_ids),
        hmsl=MappingProxyType({key: frozenset(value) for key, value in hmsl.items()}),
        scheduled_biological=frozenset(biological),
    )


def _component_graph(
    sig: _Sig,
    gr: _Gr,
    pert: _Pert,
) -> tuple[
    dict[str, tuple[str, str]], dict[tuple[str, str], tuple[str, ...]], set[str]
]:
    target_ids = set(sig.direct_ids | gr.direct_ids)
    candidate_ids = set(sig.direct_ids & gr.direct_ids)
    union = _UnionFind()
    for direct_id in sorted(target_ids, key=lambda value: value.encode("utf-8")):
        direct = ("B", direct_id)
        union.add(direct)
        for kind, tokens in (
            ("H", gr.hmsl.get(direct_id, frozenset())),
            ("I", pert.inchikeys.get(direct_id, frozenset())),
            ("S", pert.smiles.get(direct_id, frozenset())),
        ):
            for token in sorted(tokens, key=lambda value: value.encode("utf-8")):
                union.union(direct, (kind, token))
    component_by_id = {
        direct_id: union.find(("B", direct_id)) for direct_id in target_ids
    }
    members: dict[tuple[str, str], list[str]] = defaultdict(list)
    for direct_id, component in component_by_id.items():
        members[component].append(direct_id)
    canonical_members = {
        component: tuple(sorted(values, key=lambda value: value.encode("utf-8")))
        for component, values in members.items()
    }
    return component_by_id, canonical_members, candidate_ids


def _assign_partitions(
    component_bytes: Sequence[bytes], expectations: _FrameExpectations
) -> Mapping[bytes, str]:
    if (
        len(component_bytes) != len(set(component_bytes))
        or len(component_bytes) != expectations.component_count
    ):
        _stop("RETAINED_COMPONENT_FRAME_INVALID")
    ordered = sorted(
        component_bytes,
        key=lambda raw: (hmac.new(_MODEL_SPLIT_KEY, raw, hashlib.sha256).digest(), raw),
    )
    result: dict[bytes, str] = {}
    offset = 0
    for partition in PARTITIONS:
        count = expectations.partition_counts[partition]
        for component in ordered[offset : offset + count]:
            result[component] = partition
        offset += count
    if offset != len(ordered):
        _stop("RETAINED_COMPONENT_PARTITION_INVALID")
    return MappingProxyType(result)


@dataclass(frozen=True, repr=False)
class RequiredSignaturePlan:
    required_x_signature_ids: tuple[str, ...] = field(repr=False)
    required_z_signature_ids: tuple[str, ...] = field(repr=False)
    x_by_episode: Mapping[bytes, str] = field(repr=False)
    z_by_episode: Mapping[bytes, str] = field(repr=False)
    plan_sha256: str
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._seal is not _SIGNATURE_PLAN_SEAL:
            _stop("REQUIRED_SIGNATURE_PLAN_TOKEN_INVALID")
        if len(self.required_x_signature_ids) != len(
            set(self.required_x_signature_ids)
        ):
            _stop("REQUIRED_X_SIGNATURE_DUPLICATE")
        if len(self.required_z_signature_ids) != len(
            set(self.required_z_signature_ids)
        ):
            _stop("REQUIRED_Z_SIGNATURE_DUPLICATE")
        if set(self.required_x_signature_ids) & set(self.required_z_signature_ids):
            _stop("REQUIRED_XZ_SIGNATURE_OVERLAP")
        if set(self.x_by_episode) != set(self.z_by_episode):
            _stop("REQUIRED_SIGNATURE_EPISODE_FRAME_MISMATCH")
        if (
            tuple(
                sorted(
                    self.x_by_episode.values(), key=lambda value: value.encode("utf-8")
                )
            )
            != self.required_x_signature_ids
        ):
            _stop("REQUIRED_X_SIGNATURE_FRAME_MISMATCH")
        if (
            tuple(
                sorted(
                    self.z_by_episode.values(), key=lambda value: value.encode("utf-8")
                )
            )
            != self.required_z_signature_ids
        ):
            _stop("REQUIRED_Z_SIGNATURE_FRAME_MISMATCH")
        if (
            _signature_plan_digest(self.x_by_episode, self.z_by_episode)
            != self.plan_sha256
        ):
            _stop("REQUIRED_SIGNATURE_PLAN_DIGEST_MISMATCH")

    def private_internal_summary(self) -> dict[str, Any]:
        return {
            "primary_episode_count": len(self.x_by_episode),
            "plan_sha256": self.plan_sha256,
            "required_x_signature_count": len(self.required_x_signature_ids),
            "required_z_signature_count": len(self.required_z_signature_ids),
        }


class _GrReader:
    def read_many(
        self, locators: Sequence[_GrRowLocator]
    ) -> Mapping[_GrRowLocator, bytes]:
        raise NotImplementedError


@dataclass(frozen=True, repr=False)
class _MemoryGrReader(_GrReader):
    raw: bytes = field(repr=False)
    source_sha256: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_sha256", hashlib.sha256(self.raw).hexdigest())

    def read_many(
        self, locators: Sequence[_GrRowLocator]
    ) -> Mapping[_GrRowLocator, bytes]:
        if hashlib.sha256(self.raw).hexdigest() != self.source_sha256:
            _stop("GR_SOURCE_BINDING_MISMATCH")
        result: dict[_GrRowLocator, bytes] = {}
        for locator in locators:
            end = locator.row_start + locator.row_length
            if end > len(self.raw):
                _stop("GR_ROW_LOCATOR_OUT_OF_RANGE")
            result[locator] = self.raw[locator.row_start : end]
        return MappingProxyType(result)


@dataclass(frozen=True, repr=False)
class _VerifiedGrReader(_GrReader):
    verified: VerifiedSourceSet = field(repr=False)

    def read_many(
        self, locators: Sequence[_GrRowLocator]
    ) -> Mapping[_GrRowLocator, bytes]:
        spec = self.verified.contract.specs_by_role[ROLE_GR]
        result: dict[_GrRowLocator, bytes] = {}
        with _open_verified_source_descriptor(self.verified, ROLE_GR) as handle:
            fingerprint = _verify_open_source(
                handle, spec, "GR_SOURCE_BINDING_MISMATCH"
            )
            for locator in sorted(locators):
                try:
                    handle.seek(locator.row_start)
                    raw = handle.read(locator.row_length)
                except OSError:
                    _stop("GR_ROW_RANGE_READ_FAILED")
                if len(raw) != locator.row_length:
                    _stop("GR_ROW_RANGE_READ_FAILED")
                result[locator] = raw
            _assert_open_source_unchanged(handle, fingerprint)
        _assert_verified_source_role_current(self.verified, ROLE_GR)
        return MappingProxyType(result)


@dataclass(frozen=True, repr=False)
class PrivateRetainedFrame:
    plan_binding: RetainedFramePlanBinding | None
    required_signatures: RequiredSignaturePlan
    records: Mapping[bytes, _EpisodeRecord] = field(repr=False)
    component_members: Mapping[bytes, tuple[str, ...]] = field(repr=False)
    partition_components: Mapping[str, tuple[bytes, ...]] = field(repr=False)
    primary_episode_bytes: tuple[bytes, ...] = field(repr=False)
    singleton_component_set_sha256: str
    primary_episode_set_sha256: str
    retained_frame_sha256: str
    source_manifest_sha256: str
    excluded_xz_without_m: Mapping[str, Any]
    structural_custody: Mapping[str, Any]
    _gr_reader: _GrReader = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._seal is not _FRAME_SEAL:
            _stop("PRIVATE_RETAINED_FRAME_TOKEN_INVALID")
        if set(self.records) != set(self.primary_episode_bytes):
            _stop("PRIVATE_RETAINED_FRAME_EPISODE_SET_INVALID")
        if set(self.partition_components) != set(PARTITIONS):
            _stop("PRIVATE_RETAINED_FRAME_PARTITIONS_INVALID")
        if any(
            type(value) is not str
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in (
                self.singleton_component_set_sha256,
                self.primary_episode_set_sha256,
                self.retained_frame_sha256,
                self.source_manifest_sha256,
            )
        ):
            _stop("PRIVATE_RETAINED_FRAME_DIGEST_INVALID")
        component_union = {
            component
            for components in self.partition_components.values()
            for component in components
        }
        if component_union != set(self.component_members) or sum(
            len(components) for components in self.partition_components.values()
        ) != len(component_union):
            _stop("PRIVATE_RETAINED_FRAME_COMPONENT_PARTITION_INVALID")
        for episode, record in self.records.items():
            if (
                episode != record.episode_bytes
                or record.component_bytes not in self.component_members
            ):
                _stop("PRIVATE_RETAINED_FRAME_RECORD_INVALID")
            if (
                record.partition not in PARTITIONS
                or record.component_bytes
                not in self.partition_components[record.partition]
            ):
                _stop("PRIVATE_RETAINED_FRAME_RECORD_INVALID")
            if record.technical_group != (record.key.batch, record.key.cell):
                _stop("PRIVATE_RETAINED_FRAME_RECORD_INVALID")
            if len(record.gr_row_locators) != 3:
                _stop("PRIVATE_RETAINED_FRAME_RECORD_INVALID")
        if (
            set(self.required_signatures.x_by_episode) != set(self.records)
            or set(self.required_signatures.z_by_episode) != set(self.records)
            or any(
                self.required_signatures.x_by_episode[episode] != record.x.sig_id
                or self.required_signatures.z_by_episode[episode] != record.z.sig_id
                for episode, record in self.records.items()
            )
        ):
            _stop("PRIVATE_RETAINED_FRAME_SIGNATURE_FRAME_MISMATCH")
        expected_excluded_keys = {
            "action_authorized",
            "components",
            "cross_source_candidate_inventory_direct_ids",
            "direct_ids",
            "episodes",
            "identifiers_returned",
            "overlap_with_primary_direct_ids",
            "overlap_with_primary_components",
            "partitioned",
            "registry_authorized",
            "role",
            "signature_only_direct_ids",
            "sensitivity_authorized",
        }
        if (
            set(self.excluded_xz_without_m) != expected_excluded_keys
            or self.excluded_xz_without_m.get("role")
            != "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION"
            or self.excluded_xz_without_m.get("identifiers_returned") is not False
            or self.excluded_xz_without_m.get("partitioned") is not False
            or self.excluded_xz_without_m.get("action_authorized") is not False
            or self.excluded_xz_without_m.get("registry_authorized") is not False
            or self.excluded_xz_without_m.get("sensitivity_authorized") is not False
            or any(
                type(value) is not int or value < 0
                for key, value in self.excluded_xz_without_m.items()
                if key
                in {
                    "components",
                    "cross_source_candidate_inventory_direct_ids",
                    "direct_ids",
                    "episodes",
                    "overlap_with_primary_direct_ids",
                    "overlap_with_primary_components",
                    "signature_only_direct_ids",
                }
            )
            or self.excluded_xz_without_m[
                "cross_source_candidate_inventory_direct_ids"
            ]
            + self.excluded_xz_without_m["signature_only_direct_ids"]
            != self.excluded_xz_without_m["direct_ids"]
        ):
            _stop("PRIVATE_EXCLUDED_FRAME_AGGREGATE_INVALID")
        if self.plan_binding is not None:
            binding = self.plan_binding
            if (
                binding.source_manifest_sha256 != self.source_manifest_sha256
                or binding.singleton_component_set_sha256
                != self.singleton_component_set_sha256
                or binding.primary_episode_set_sha256 != self.primary_episode_set_sha256
                or binding.retained_frame_sha256 != self.retained_frame_sha256
                or binding.required_x_signature_ids
                != self.required_signatures.required_x_signature_ids
                or binding.required_z_signature_ids
                != self.required_signatures.required_z_signature_ids
                or dict(binding.partition_component_counts)
                != {
                    partition: len(self.partition_components[partition])
                    for partition in PARTITIONS
                }
            ):
                _stop("PRIVATE_RETAINED_FRAME_PLAN_BINDING_MISMATCH")

    def __repr__(self) -> str:
        return (
            "PrivateRetainedFrame("
            f"components={len(self.component_members)}, "
            f"primary={len(self.primary_episode_bytes)}, sealed=True)"
        )

    def private_internal_summary(self) -> dict[str, Any]:
        partition_episode_counts = {}
        for partition in PARTITIONS:
            rows = [
                record
                for record in self.records.values()
                if record.partition == partition
            ]
            partition_episode_counts[partition] = {
                "primary_episode_count": len(rows),
            }
        primary_rows = list(self.records.values())
        return {
            "batch_cell_group_count": len(
                {record.technical_group for record in primary_rows}
            ),
            "batch_count": len({record.key.batch for record in primary_rows}),
            "cell_count": len({record.key.cell for record in primary_rows}),
            "excluded_xz_without_m": dict(self.excluded_xz_without_m),
            "partition_component_counts": {
                partition: len(self.partition_components[partition])
                for partition in PARTITIONS
            },
            "partition_episode_counts": partition_episode_counts,
            "primary_episode_count": len(self.primary_episode_bytes),
            "retained_frame_sha256": self.retained_frame_sha256,
            "singleton_component_count": len(self.component_members),
            "structural_custody": dict(self.structural_custody),
        }


def _signature_plan_digest(
    x_by_episode: Mapping[bytes, str],
    z_by_episode: Mapping[bytes, str],
) -> str:
    commitment_rows = []
    for episode in sorted(x_by_episode):
        x_raw = x_by_episode[episode].encode("utf-8")
        z_raw = z_by_episode[episode].encode("utf-8")
        commitment_rows.append(
            _u32(len(episode), "SIGNATURE_PLAN_LENGTH_OVERFLOW")
            + episode
            + _u32(len(x_raw), "SIGNATURE_PLAN_LENGTH_OVERFLOW")
            + x_raw
            + _u32(len(z_raw), "SIGNATURE_PLAN_LENGTH_OVERFLOW")
            + z_raw
        )
    return _hash_records(b"LINCS_LJP_REQUIRED_SIGNATURE_PLAN_V1\x00", commitment_rows)


def _required_signature_plan(
    records: Mapping[bytes, _EpisodeRecord],
) -> RequiredSignaturePlan:
    x_by_episode = {episode: record.x.sig_id for episode, record in records.items()}
    z_by_episode = {episode: record.z.sig_id for episode, record in records.items()}
    x_ids = tuple(
        sorted(x_by_episode.values(), key=lambda value: value.encode("utf-8"))
    )
    z_ids = tuple(
        sorted(z_by_episode.values(), key=lambda value: value.encode("utf-8"))
    )
    return RequiredSignaturePlan(
        required_x_signature_ids=x_ids,
        required_z_signature_ids=z_ids,
        x_by_episode=MappingProxyType(x_by_episode),
        z_by_episode=MappingProxyType(z_by_episode),
        plan_sha256=_signature_plan_digest(x_by_episode, z_by_episode),
        _seal=_SIGNATURE_PLAN_SEAL,
    )


def _build_frame(
    *,
    sig_raw_gzip: bytes,
    pert_raw_gzip: bytes,
    cell_raw_gzip: bytes,
    gr_raw: bytes,
    l1000_fields: tuple[str, ...],
    source_manifest_sha256: str,
    expectations: _FrameExpectations,
    gr_reader: _GrReader,
) -> tuple[PrivateRetainedFrame, dict[str, Any]]:
    cells = _parse_cells(cell_raw_gzip)
    pert = _parse_pert(pert_raw_gzip)
    sig = _parse_sig(
        sig_raw_gzip, l1000_fields, cells, pert, expectations.prior_exposure_digests
    )
    gr = _parse_gr(gr_raw, cells, pert)
    if set(sig.exposures) != set(expectations.prior_exposure_digests):
        _stop("PRIOR_EXPOSURE_SET_NOT_FULLY_RESOLVED")
    if not set(sig.exposures.values()).issubset(gr.scheduled_biological):
        _stop("PRIOR_EXPOSURE_SET_NOT_FULLY_RESOLVED")

    component_by_id, _, candidate_ids = _component_graph(sig, gr, pert)
    invalid_ik_carriers = set(pert.invalid_inchikey_ids) & set(component_by_id)
    quality_components = {
        component_by_id[direct_id] for direct_id in invalid_ik_carriers
    }
    prior_components = {
        component_by_id[biological[1]]
        for biological in sig.exposures.values()
        if biological[1] in component_by_id
    }
    if len(prior_components) == 0:
        _stop("PRIOR_EXPOSURE_COMPONENT_EMPTY")
    excluded_components = quality_components | prior_components
    retained_sig_ids = {
        direct_id
        for direct_id in sig.direct_ids
        if component_by_id[direct_id] not in excluded_components
    }
    retained_candidate_ids = {
        direct_id
        for direct_id in candidate_ids
        if component_by_id[direct_id] not in excluded_components
    }

    retained_x = {
        episode: row
        for episode, row in sig.x.items()
        if episode.direct_id in retained_sig_ids
    }
    retained_z = {
        episode: row
        for episode, row in sig.z.items()
        if episode.direct_id in retained_sig_ids
    }
    xz = set(retained_x) & set(retained_z)
    primary = xz & set(gr.row_locators)
    excluded_xz_without_m = xz - set(gr.row_locators)
    excluded_direct_ids = {
        episode.direct_id for episode in excluded_xz_without_m
    }
    primary_direct_ids = {episode.direct_id for episode in primary}
    excluded_candidate_ids = excluded_direct_ids & retained_candidate_ids
    excluded_sig_only_ids = excluded_direct_ids - retained_candidate_ids
    excluded_primary_overlap_ids = excluded_direct_ids & primary_direct_ids
    excluded_component_roots = {
        component_by_id[direct_id] for direct_id in excluded_direct_ids
    }
    primary_component_roots = {
        component_by_id[direct_id] for direct_id in primary_direct_ids
    }
    excluded_primary_overlap_components = (
        excluded_component_roots & primary_component_roots
    )
    if len(primary) != expectations.primary_count:
        _stop("RETAINED_EPISODE_COUNT_MISMATCH")
    if (
        len(excluded_direct_ids)
        != expectations.excluded_xz_without_m_direct_id_count
        or len(excluded_component_roots)
        != expectations.excluded_xz_without_m_component_count
        or len(excluded_xz_without_m)
        != expectations.excluded_xz_without_m_episode_count
        or len(excluded_candidate_ids)
        != expectations.excluded_candidate_inventory_direct_id_count
        or len(excluded_sig_only_ids)
        != expectations.excluded_sig_only_direct_id_count
        or len(excluded_primary_overlap_ids)
        != expectations.excluded_primary_overlap_direct_id_count
        or len(excluded_primary_overlap_components)
        != expectations.excluded_primary_overlap_component_count
    ):
        _stop("EXCLUDED_FRAME_AGGREGATE_MISMATCH")
    if excluded_candidate_ids | excluded_sig_only_ids != excluded_direct_ids:
        _stop("EXCLUDED_FRAME_CATEGORY_INVALID")
    if any(Decimal(episode.dose_um) <= 0 for episode in primary):
        _stop("NONPOSITIVE_DOSE")
    if any(len(gr.row_locators[episode]) != 3 for episode in primary):
        _stop("PRIMARY_GR_REPLICATE_MEMBERSHIP_INVALID")

    frame_ids = set(primary_direct_ids)
    if not frame_ids.issubset(retained_candidate_ids):
        _stop("RETAINED_DIRECT_ID_FRAME_MISMATCH")
    if any(
        direct_id not in pert.smiles or direct_id in pert.invalid_smiles_ids
        for direct_id in frame_ids
    ):
        _stop("RETAINED_CANONICAL_SMILES_INVALID")
    retained_component_roots = {
        component_by_id[direct_id] for direct_id in frame_ids
    }
    if len(retained_component_roots) != expectations.component_count:
        _stop("RETAINED_COMPONENT_COUNT_MISMATCH")
    retained_component_members = {
        root: tuple(
            sorted(
                (
                    direct_id
                    for direct_id in frame_ids
                    if component_by_id[direct_id] == root
                ),
                key=lambda value: value.encode("utf-8"),
            )
        )
        for root in retained_component_roots
    }
    if any(len(members) != 1 for members in retained_component_members.values()):
        _stop("RETAINED_COMPONENT_NOT_SINGLETON")
    if any(
        component_by_id[episode.direct_id] in excluded_components
        for episode in primary
    ):
        _stop("EXCLUDED_COMPONENT_REENTRY")

    component_bytes_by_root = {
        root: _model_component_bytes(members, frame_ids)
        for root, members in retained_component_members.items()
    }
    partition_by_component = _assign_partitions(
        tuple(component_bytes_by_root.values()), expectations
    )
    records: dict[bytes, _EpisodeRecord] = {}
    for episode in sorted(primary):
        component = component_bytes_by_root[component_by_id[episode.direct_id]]
        episode_bytes = _model_episode_bytes(
            episode, retained_component_members[component_by_id[episode.direct_id]]
        )
        if episode_bytes in records:
            _stop("CANONICAL_EPISODE_DUPLICATE")
        records[episode_bytes] = _EpisodeRecord(
            key=episode,
            episode_bytes=episode_bytes,
            component_bytes=component,
            partition=partition_by_component[component],
            x=retained_x[episode],
            z=retained_z[episode],
            gr_row_locators=gr.row_locators[episode],
            technical_group=(episode.batch, episode.cell),
        )
    primary_bytes = tuple(sorted(records))
    component_members = MappingProxyType(
        {
            component_bytes_by_root[root]: retained_component_members[root]
            for root in sorted(
                retained_component_roots, key=lambda item: component_bytes_by_root[item]
            )
        }
    )
    partition_components = MappingProxyType(
        {
            partition: tuple(
                sorted(
                    component
                    for component, assigned in partition_by_component.items()
                    if assigned == partition
                )
            )
            for partition in PARTITIONS
        }
    )
    observed_batches = {row.key.batch for row in records.values()}
    observed_cells = {row.key.cell for row in records.values()}
    observed_groups = {
        (row.key.batch, row.key.cell) for row in records.values()
    }
    if (
        len(observed_batches) != expectations.batch_count
        or len(observed_cells) != expectations.cell_count
        or len(observed_groups) != expectations.batch_cell_count
    ):
        _stop("RETAINED_TECHNICAL_GROUP_COUNT_MISMATCH")

    signatures = _required_signature_plan(records)
    component_digest = _hash_records(
        b"LINCS_LJP_RETAINED_COMPONENT_SET_V1\x00", component_members.keys()
    )
    primary_digest = _hash_records(
        b"LINCS_LJP_PRIMARY_EPISODE_SET_V1\x00", primary_bytes
    )
    frame_rows: list[bytes] = []
    for episode_bytes in primary_bytes:
        row = records[episode_bytes]
        partition = row.partition.encode("ascii")
        frame_rows.append(
            _u32(len(episode_bytes), "FRAME_COMMITMENT_LENGTH_OVERFLOW")
            + episode_bytes
            + _u32(len(partition), "FRAME_COMMITMENT_LENGTH_OVERFLOW")
            + partition
            + bytes.fromhex(signatures.plan_sha256)
        )
    retained_frame_digest = _hash_records(
        b"LINCS_LJP_PRIMARY_RETAINED_FRAME_V2\x00", frame_rows
    )
    custody = MappingProxyType(
        {
            "allowed_metadata_fields": (
                "cellline",
                "drugname",
                "ljpplate",
                "hmslid",
                "brdid",
                "conc",
                "biological_replicate",
            ),
            "endpoint_byte_ranges_captured_for_stage_gating": False,
            "endpoint_field_located_structurally": False,
            "endpoint_reduction_executed": False,
            "endpoint_tokens_decoded": False,
            "episode_membership_reduction": True,
            "forbidden_fields_indexed_or_decoded": False,
            "metadata_fields_indexed": True,
            "relcellcnt_tokens_decoded": False,
            "whole_row_byte_ranges_captured_for_stage_gating": True,
        }
    )
    frame = PrivateRetainedFrame(
        plan_binding=None,
        required_signatures=signatures,
        records=MappingProxyType(records),
        component_members=component_members,
        partition_components=partition_components,
        primary_episode_bytes=primary_bytes,
        singleton_component_set_sha256=component_digest,
        primary_episode_set_sha256=primary_digest,
        retained_frame_sha256=retained_frame_digest,
        source_manifest_sha256=source_manifest_sha256,
        excluded_xz_without_m=MappingProxyType(
            {
                "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
                "direct_ids": len(excluded_direct_ids),
                "components": len(excluded_component_roots),
                "episodes": len(excluded_xz_without_m),
                "overlap_with_primary_direct_ids": len(
                    excluded_primary_overlap_ids
                ),
                "overlap_with_primary_components": len(
                    excluded_primary_overlap_components
                ),
                "cross_source_candidate_inventory_direct_ids": len(
                    excluded_candidate_ids
                ),
                "signature_only_direct_ids": len(excluded_sig_only_ids),
                "identifiers_returned": False,
                "partitioned": False,
                "action_authorized": False,
                "registry_authorized": False,
                "sensitivity_authorized": False,
            }
        ),
        structural_custody=custody,
        _gr_reader=gr_reader,
        _seal=_FRAME_SEAL,
    )
    factory_inputs = {
        "primary_episode_set_sha256": primary_digest,
        "required_x_signature_ids": signatures.required_x_signature_ids,
        "required_z_signature_ids": signatures.required_z_signature_ids,
        "retained_frame_sha256": retained_frame_digest,
        "singleton_component_set_sha256": component_digest,
    }
    return frame, factory_inputs


def _read_verified_source(verified: VerifiedSourceSet, role: str) -> bytes:
    spec = verified.contract.specs_by_role[role]
    with _open_verified_source_descriptor(verified, role) as handle:
        fingerprint = _verify_open_source(handle, spec, "FRAME_SOURCE_BINDING_MISMATCH")
        try:
            raw = handle.read()
        except OSError:
            _stop("FRAME_SOURCE_READ_FAILED")
        _assert_open_source_unchanged(handle, fingerprint)
    _assert_verified_source_role_current(verified, role)
    return raw


def build_official_retained_frame(verified: VerifiedSourceSet) -> PrivateRetainedFrame:
    """Seal the official 105/4049 primary frame and aggregate exclusions."""
    if verified.provenance != "OFFICIAL" or not verified.contract.is_official:
        _stop("OFFICIAL_VERIFIED_SOURCE_REQUIRED")
    _assert_current_source_set(verified)
    payloads = {
        role: _read_verified_source(verified, role)
        for role in (ROLE_SIG, ROLE_PERT, ROLE_CELL, ROLE_GR)
    }
    frame, factory_inputs = _build_frame(
        sig_raw_gzip=payloads[ROLE_SIG],
        pert_raw_gzip=payloads[ROLE_PERT],
        cell_raw_gzip=payloads[ROLE_CELL],
        gr_raw=payloads[ROLE_GR],
        l1000_fields=verified.contract.l1000_fields,
        source_manifest_sha256=verified.private_manifest_sha256,
        expectations=_OFFICIAL_EXPECTATIONS,
        gr_reader=_VerifiedGrReader(verified),
    )
    binding = _seal_official_retained_frame_plan(verified, **factory_inputs)
    _assert_current_source_set(verified)
    return PrivateRetainedFrame(
        plan_binding=binding,
        required_signatures=frame.required_signatures,
        records=frame.records,
        component_members=frame.component_members,
        partition_components=frame.partition_components,
        primary_episode_bytes=frame.primary_episode_bytes,
        singleton_component_set_sha256=frame.singleton_component_set_sha256,
        primary_episode_set_sha256=frame.primary_episode_set_sha256,
        retained_frame_sha256=frame.retained_frame_sha256,
        source_manifest_sha256=frame.source_manifest_sha256,
        excluded_xz_without_m=frame.excluded_xz_without_m,
        structural_custody=frame.structural_custody,
        _gr_reader=frame._gr_reader,
        _seal=_FRAME_SEAL,
    )


def _build_synthetic_retained_frame(
    *,
    sig_raw_gzip: bytes,
    pert_raw_gzip: bytes,
    cell_raw_gzip: bytes,
    gr_raw: bytes,
    l1000_fields: tuple[str, ...],
    expectations: _FrameExpectations,
) -> PrivateRetainedFrame:
    """Private test seam.  It cannot issue an official plan binding."""
    manifest = hashlib.sha256(
        b"SYNTHETIC_FRAME_SOURCE_MANIFEST_V1\x00" + gr_raw
    ).hexdigest()
    frame, _ = _build_frame(
        sig_raw_gzip=sig_raw_gzip,
        pert_raw_gzip=pert_raw_gzip,
        cell_raw_gzip=cell_raw_gzip,
        gr_raw=gr_raw,
        l1000_fields=l1000_fields,
        source_manifest_sha256=manifest,
        expectations=expectations,
        gr_reader=_MemoryGrReader(gr_raw),
    )
    return frame


class PartitionEndpointCapability:
    """One-use GR decoder authority derived only from a consumed state grant."""

    __slots__ = (
        "_consumed",
        "_frame_sha256",
        "_partition",
        "_seal",
        "_source_sha256",
        "_stage",
    )

    def __init__(
        self,
        *,
        partition: str,
        stage: str,
        frame_sha256: str,
        source_sha256: str,
        _seal: object | None = None,
    ):
        if _seal is not _CAPABILITY_SEAL:
            _stop("PARTITION_ENDPOINT_CAPABILITY_INVALID")
        self._partition = partition
        self._stage = stage
        self._frame_sha256 = frame_sha256
        self._source_sha256 = source_sha256
        self._seal = _seal
        self._consumed = False

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            _stop("PARTITION_ENDPOINT_CAPABILITY_INVALID")
        object.__setattr__(self, name, value)

    @property
    def partition(self) -> str:
        return self._partition

    @property
    def stage(self) -> str:
        return self._stage

    def __repr__(self) -> str:
        return (
            "PartitionEndpointCapability("
            f"partition={self._partition!r}, stage={self._stage!r}, sealed=True)"
        )


def issue_partition_value_grant(
    frame: PrivateRetainedFrame,
    stage_capability: object,
    *,
    partition: str,
    timepoint: str,
) -> object:
    """Ask the real ledger-stage capability to bind one read to this frame."""

    if frame._seal is not _FRAME_SEAL:
        _stop("PRIVATE_RETAINED_FRAME_TOKEN_INVALID")
    issuer = getattr(stage_capability, "_issue_value_grant_from_frame", None)
    if not callable(issuer):
        _stop("STAGE_VALUE_GRANT_INVALID")
    try:
        return issuer(frame, partition=partition, timepoint=timepoint)
    except Exception as exc:
        code = getattr(exc, "code", "STAGE_VALUE_GRANT_INVALID")
        _stop(code)


def issue_model_binding_pair(
    frame: PrivateRetainedFrame,
    stage_capability: object,
    *,
    partition: str,
    frame_kind: str,
    use_scope: str,
    preoutcome_registry_sha256: str | None = None,
) -> object:
    """Mint one-use authenticated model bindings from a live stage lease.

    No digest, component set, episode set or provenance claim is accepted from
    the caller.  Those commitments are derived again from ``frame`` by the
    frame/state authority after the required value grants have been consumed.
    """

    if frame._seal is not _FRAME_SEAL:
        _stop("PRIVATE_RETAINED_FRAME_TOKEN_INVALID")
    if frame_kind != "PRIMARY":
        _stop("STAGE_MODEL_BINDING_INVALID")
    issuer = getattr(stage_capability, "_mint_model_binding_pair_from_frame", None)
    if not callable(issuer):
        _stop("STAGE_MODEL_BINDING_INVALID")
    try:
        return issuer(
            frame,
            partition=partition,
            frame_kind=frame_kind,
            use_scope=use_scope,
            preoutcome_registry_sha256=preoutcome_registry_sha256,
        )
    except Exception as exc:
        code = getattr(exc, "code", "STAGE_MODEL_BINDING_INVALID")
        _stop(code)


def _consume_state_value_grant(
    frame: PrivateRetainedFrame,
    grant: object,
    *,
    partition: str,
    timepoint: str,
) -> tuple[str, str, str]:
    try:
        from EXECUTION.state_machine import _consume_gate1_value_grant

        provenance = (
            "OFFICIAL" if frame.plan_binding is not None else "SYNTHETIC_TEST_ONLY"
        )
        return _consume_gate1_value_grant(
            grant,
            partition=partition,
            timepoint=timepoint,
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
            provenance=provenance,
        )
    except Exception as exc:
        code = getattr(exc, "code", "STAGE_VALUE_GRANT_INVALID")
        _stop(code)


def _assert_frame_signature_runtime_integrity(frame: PrivateRetainedFrame) -> None:
    if frame._seal is not _FRAME_SEAL:
        _stop("PRIVATE_RETAINED_FRAME_TOKEN_INVALID")
    episode_set = set(frame.records)
    if (
        episode_set != set(frame.primary_episode_bytes)
        or set(frame.required_signatures.x_by_episode) != episode_set
        or set(frame.required_signatures.z_by_episode) != episode_set
        or any(
            frame.required_signatures.x_by_episode[episode] != record.x.sig_id
            or frame.required_signatures.z_by_episode[episode] != record.z.sig_id
            for episode, record in frame.records.items()
        )
    ):
        _stop("PRIVATE_RETAINED_FRAME_SIGNATURE_FRAME_MISMATCH")
    component_union: set[bytes] = set()
    for partition in PARTITIONS:
        components = frame.partition_components.get(partition)
        if components is None or len(components) != len(set(components)):
            _stop("PRIVATE_RETAINED_FRAME_COMPONENT_PARTITION_INVALID")
        if component_union & set(components):
            _stop("PRIVATE_RETAINED_FRAME_COMPONENT_PARTITION_INVALID")
        component_union.update(components)
    if component_union != set(frame.component_members):
        _stop("PRIVATE_RETAINED_FRAME_COMPONENT_PARTITION_INVALID")
    for episode, record in frame.records.items():
        if (
            episode != record.episode_bytes
            or record.partition not in PARTITIONS
            or record.component_bytes not in frame.partition_components[record.partition]
        ):
            _stop("PRIVATE_RETAINED_FRAME_RECORD_INVALID")
    if frame.plan_binding is not None:
        binding = frame.plan_binding
        if (
            len(frame.records) != OFFICIAL_PRIMARY_COUNT
            or len(binding.required_x_signature_ids) != OFFICIAL_PRIMARY_COUNT
            or len(binding.required_z_signature_ids) != OFFICIAL_PRIMARY_COUNT
            or binding.required_x_signature_ids
            != frame.required_signatures.required_x_signature_ids
            or binding.required_z_signature_ids
            != frame.required_signatures.required_z_signature_ids
        ):
            _stop("PRIVATE_RETAINED_FRAME_PLAN_BINDING_MISMATCH")


def _partition_signature_selection(
    frame: PrivateRetainedFrame,
    partition: str,
    signal: str,
) -> tuple[tuple[bytes, ...], tuple[str, ...]]:
    _assert_frame_signature_runtime_integrity(frame)
    if partition not in PARTITIONS or signal not in {"X", "Z"}:
        _stop("GCTX_PARTITION_SIGNAL_INVALID")

    rows = tuple(
        sorted(
            (
                (episode, record)
                for episode, record in frame.records.items()
                if record.partition == partition
            ),
            key=lambda item: item[0],
        )
    )
    if not rows:
        _stop("GCTX_PARTITION_SIGNATURE_SET_EMPTY")
    episode_bytes = tuple(episode for episode, _ in rows)
    mapping = (
        frame.required_signatures.x_by_episode
        if signal == "X"
        else frame.required_signatures.z_by_episode
    )
    signature_ids = tuple(mapping[episode] for episode in episode_bytes)
    if (
        len(signature_ids) != len(set(signature_ids))
        or set(episode_bytes)
        != {
            episode
            for episode, record in frame.records.items()
            if record.partition == partition
        }
    ):
        _stop("GCTX_PARTITION_SIGNATURE_FRAME_MISMATCH")
    return episode_bytes, signature_ids


def _validate_gctx_frame_binding(
    structure: object,
    frame: PrivateRetainedFrame,
    verified: VerifiedSourceSet | None,
) -> None:
    from .gctx_reader import GctxStructure, _GCTX_STRUCTURE_SEAL

    if (
        type(structure) is not GctxStructure
        or structure._seal is not _GCTX_STRUCTURE_SEAL
    ):
        _stop("GCTX_STRUCTURE_TOKEN_INVALID")
    if frame.plan_binding is None:
        if verified is not None or structure.provenance not in {
            "SYNTHETIC_TEST_ONLY",
            "SYNTHETIC_TEST_UNBOUND",
        }:
            _stop("SYNTHETIC_GCTX_STRUCTURE_REQUIRED")
        return
    binding = frame.plan_binding
    if (
        verified is None
        or verified.provenance != "OFFICIAL"
        or not verified.contract.is_official
        or structure.provenance != "OFFICIAL"
        or binding.provenance != "OFFICIAL"
        or binding.data_contract_sha256 != verified.contract.contract_sha256
        or structure.data_contract_sha256 != binding.data_contract_sha256
        or binding.source_manifest_sha256 != verified.private_manifest_sha256
        or structure.source_manifest_sha256 != binding.source_manifest_sha256
        or frame.source_manifest_sha256 != binding.source_manifest_sha256
    ):
        _stop("GCTX_FRAME_SOURCE_BINDING_MISMATCH")
    _assert_current_source_set(verified)


@dataclass(frozen=True, repr=False)
class GctxStructuralScan:
    partition: str
    timepoint: str
    status: str
    signature_count: int
    finite_signature_count: int
    nonfinite_value_count: int
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._seal is not _GCTX_SCAN_SEAL:
            _stop("GCTX_STRUCTURAL_SCAN_INVALID")

    def __repr__(self) -> str:
        return (
            "GctxStructuralScan("
            f"partition={self.partition!r}, timepoint={self.timepoint!r}, "
            f"status={self.status!r}, count={self.signature_count})"
        )


@dataclass(frozen=True, repr=False)
class PartitionGctxBatch:
    partition: str
    timepoint: str
    episode_bytes: tuple[bytes, ...] = field(repr=False)
    matrix: np.ndarray = field(repr=False, compare=False)
    frame_sha256: str = field(repr=False)
    source_sha256: str = field(repr=False)
    _capability: object = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            self._seal is not _GCTX_BATCH_SEAL
            or type(self.matrix) is not np.ndarray
            or self.matrix.ndim != 2
            or self.matrix.shape[0] != len(self.episode_bytes)
            or not np.isfinite(self.matrix).all()
            or type(self._capability) is not _BatchCapability
            or self._capability._seal is not _BATCH_CAPABILITY_SEAL
        ):
            _stop("PARTITION_GCTX_BATCH_INVALID")
        self.matrix.setflags(write=False)
        if self._capability.digest != _gctx_batch_digest(
            self.partition,
            self.timepoint,
            self.episode_bytes,
            self.matrix,
            self.frame_sha256,
            self.source_sha256,
        ):
            _stop("PARTITION_GCTX_BATCH_INVALID")

    def __repr__(self) -> str:
        return (
            "PartitionGctxBatch("
            f"partition={self.partition!r}, timepoint={self.timepoint!r}, "
            f"episodes={len(self.episode_bytes)}, features={self.matrix.shape[1]}, "
            "sealed=True)"
        )


class _BatchCapability:
    __slots__ = ("_seal", "digest")

    def __init__(self, digest: str, *, _seal: object | None = None):
        if _seal is not _BATCH_CAPABILITY_SEAL:
            _stop("PARTITION_BATCH_CAPABILITY_INVALID")
        self.digest = digest
        self._seal = _seal

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            _stop("PARTITION_BATCH_CAPABILITY_INVALID")
        object.__setattr__(self, name, value)


def _batch_digest_prefix(
    domain: bytes,
    partition: str,
    label: str,
    episodes: Sequence[bytes],
    frame_sha256: str,
    source_sha256: str,
) -> bytearray:
    if (
        partition not in PARTITIONS
        or type(label) is not str
        or not label
        or len(frame_sha256) != 64
        or len(source_sha256) != 64
    ):
        _stop("PARTITION_BATCH_COMMITMENT_INVALID")
    try:
        output = bytearray(domain)
        for value in (partition.encode("ascii"), label.encode("ascii")):
            output.extend(_u32(len(value), "PARTITION_BATCH_COMMITMENT_INVALID"))
            output.extend(value)
        output.extend(bytes.fromhex(frame_sha256))
        output.extend(bytes.fromhex(source_sha256))
        output.extend(_u32(len(episodes), "PARTITION_BATCH_COMMITMENT_INVALID"))
        for episode in episodes:
            output.extend(
                _u32(len(episode), "PARTITION_BATCH_COMMITMENT_INVALID")
            )
            output.extend(episode)
        return output
    except (UnicodeError, ValueError):
        _stop("PARTITION_BATCH_COMMITMENT_INVALID")


def _gctx_batch_digest(
    partition: str,
    timepoint: str,
    episodes: Sequence[bytes],
    matrix: np.ndarray,
    frame_sha256: str,
    source_sha256: str,
) -> str:
    if (
        type(matrix) is not np.ndarray
        or matrix.dtype != np.dtype(np.float64)
        or matrix.ndim != 2
        or not matrix.flags.c_contiguous
    ):
        _stop("PARTITION_BATCH_COMMITMENT_INVALID")
    output = _batch_digest_prefix(
        _GCTX_BATCH_DOMAIN,
        partition,
        timepoint,
        episodes,
        frame_sha256,
        source_sha256,
    )
    output.extend(_u32(matrix.shape[0], "PARTITION_BATCH_COMMITMENT_INVALID"))
    output.extend(_u32(matrix.shape[1], "PARTITION_BATCH_COMMITMENT_INVALID"))
    digest = hashlib.sha256(output)
    digest.update(memoryview(matrix).cast("B"))
    return digest.hexdigest()


def _make_partition_gctx_batch(
    *,
    partition: str,
    timepoint: str,
    episode_bytes: tuple[bytes, ...],
    matrix: np.ndarray,
    frame_sha256: str,
    source_sha256: str,
) -> PartitionGctxBatch:
    matrix = np.asarray(matrix, dtype=np.float64, order="C")
    digest = _gctx_batch_digest(
        partition,
        timepoint,
        episode_bytes,
        matrix,
        frame_sha256,
        source_sha256,
    )
    return PartitionGctxBatch(
        partition,
        timepoint,
        episode_bytes,
        matrix,
        frame_sha256,
        source_sha256,
        _BatchCapability(digest, _seal=_BATCH_CAPABILITY_SEAL),
        _GCTX_BATCH_SEAL,
    )


def scan_partition_gctx_finiteness(
    structure: object,
    frame: PrivateRetainedFrame,
    grant: object,
    *,
    verified: VerifiedSourceSet | None = None,
) -> GctxStructuralScan:
    """Structural read returning only finite/status/count, never an array."""

    from .gctx_reader import _scan_landmark_submatrix_finiteness

    partition = getattr(grant, "partition", None)
    timepoint = getattr(grant, "timepoint", None)
    signal_by_timepoint = {
        "X_3H_STRUCTURE": "X",
        "Z_24H_STRUCTURE": "Z",
    }
    if partition not in PARTITIONS or timepoint not in signal_by_timepoint:
        _stop("GCTX_STRUCTURAL_GRANT_INVALID")
    _validate_gctx_frame_binding(structure, frame, verified)
    _, signature_ids = _partition_signature_selection(
        frame, partition, signal_by_timepoint[timepoint]
    )
    stage, _, _ = _consume_state_value_grant(
        frame,
        grant,
        partition=partition,
        timepoint=timepoint,
    )
    if stage != "STRUCTURAL":
        _stop("GCTX_STRUCTURAL_GRANT_INVALID")
    requested, finite, nonfinite_values = _scan_landmark_submatrix_finiteness(
        structure, signature_ids
    )
    return GctxStructuralScan(
        partition=partition,
        timepoint=timepoint,
        status="PASS" if requested == finite else "FAIL_NONFINITE",
        signature_count=requested,
        finite_signature_count=finite,
        nonfinite_value_count=nonfinite_values,
        _seal=_GCTX_SCAN_SEAL,
    )


def read_partition_gctx_values(
    structure: object,
    frame: PrivateRetainedFrame,
    grant: object,
    *,
    verified: VerifiedSourceSet | None = None,
    chunk_size: int = 128,
) -> PartitionGctxBatch:
    """Read the exact sealed-frame partition/timepoint after state authorization."""

    from .gctx_reader import _read_landmark_submatrix

    partition = getattr(grant, "partition", None)
    timepoint = getattr(grant, "timepoint", None)
    route = {
        ("DEVELOPMENT", "LEARN", "X_3H_OUTCOME"): "X",
        ("DEVELOPMENT", "LEARN", "Z_24H_OUTCOME"): "Z",
        ("DEVELOPMENT", "CALIBRATION", "X_3H_OUTCOME"): "X",
        ("DEVELOPMENT", "CALIBRATION", "Z_24H_OUTCOME"): "Z",
        ("SUPPORT", "CERTIFICATION", "X_3H_DECISION"): "X",
        ("SUPPORT", "FINAL_LOCK", "X_3H_DECISION"): "X",
        ("CERTIFICATION", "CERTIFICATION", "Z_24H_OUTCOME"): "Z",
        ("FINAL", "FINAL_LOCK", "Z_24H_OUTCOME"): "Z",
    }
    if partition not in PARTITIONS or type(timepoint) is not str:
        _stop("GCTX_PARTITION_GRANT_INVALID")
    _validate_gctx_frame_binding(structure, frame, verified)
    stage = getattr(grant, "stage", None)
    signal = route.get((stage, partition, timepoint))
    if signal is None:
        _stop("GCTX_PARTITION_STAGE_NOT_AUTHORIZED")
    episode_bytes, signature_ids = _partition_signature_selection(
        frame,
        partition,
        signal,
    )
    consumed_stage, _, _ = _consume_state_value_grant(
        frame,
        grant,
        partition=partition,
        timepoint=timepoint,
    )
    if consumed_stage != stage:
        _stop("GCTX_PARTITION_STAGE_NOT_AUTHORIZED")
    matrix = _read_landmark_submatrix(
        structure, signature_ids, chunk_size=chunk_size
    )
    return _make_partition_gctx_batch(
        partition=partition,
        timepoint=timepoint,
        episode_bytes=episode_bytes,
        matrix=matrix,
        frame_sha256=frame.retained_frame_sha256,
        source_sha256=frame.source_manifest_sha256,
    )


def _issue_partition_endpoint_capability(
    frame: PrivateRetainedFrame,
    grant: object,
) -> PartitionEndpointCapability:
    """Consume an exact M-read state grant and mint one GR decoder authority."""

    partition = getattr(grant, "partition", None)
    if partition not in PARTITIONS:
        _stop("STAGE_VALUE_GRANT_INVALID")
    stage, _, _ = _consume_state_value_grant(
        frame,
        grant,
        partition=partition,
        timepoint="M_72H_OUTCOME",
    )
    expected_stage = {
        "LEARN": "DEVELOPMENT",
        "CALIBRATION": "DEVELOPMENT",
        "CERTIFICATION": "CERTIFICATION",
        "FINAL_LOCK": "FINAL",
    }
    if expected_stage[partition] != stage:
        _stop("PARTITION_ENDPOINT_STAGE_NOT_AUTHORIZED")
    return PartitionEndpointCapability(
        partition=partition,
        stage=stage,
        frame_sha256=frame.retained_frame_sha256,
        source_sha256=frame.source_manifest_sha256,
        _seal=_CAPABILITY_SEAL,
    )


def consume_partition_decision_metadata_access(
    frame: PrivateRetainedFrame,
    grant: object,
) -> None:
    """Consume the SUPPORT metadata label without returning private frame rows."""

    partition = getattr(grant, "partition", None)
    if partition not in {"CERTIFICATION", "FINAL_LOCK"}:
        _stop("DECISION_METADATA_GRANT_INVALID")
    stage, _, _ = _consume_state_value_grant(
        frame,
        grant,
        partition=partition,
        timepoint="DECISION_METADATA",
    )
    if stage != "SUPPORT":
        _stop("DECISION_METADATA_GRANT_INVALID")


@dataclass(frozen=True, repr=False)
class EndpointObservation:
    m_is_finite_valid: bool
    m_star: float | None


@dataclass(frozen=True, repr=False)
class PartitionEndpointBatch:
    partition: str
    stage: str
    observations: Mapping[bytes, EndpointObservation] = field(repr=False)
    decoded_episode_count: int
    unevaluable_episode_count: int
    frame_sha256: str = field(repr=False)
    source_sha256: str = field(repr=False)
    _capability: object = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            self._seal is not _ENDPOINT_BATCH_SEAL
            or type(self._capability) is not _BatchCapability
            or self._capability._seal is not _BATCH_CAPABILITY_SEAL
            or self._capability.digest
            != _endpoint_batch_digest(
                self.partition,
                self.stage,
                self.observations,
                self.decoded_episode_count,
                self.unevaluable_episode_count,
                self.frame_sha256,
                self.source_sha256,
            )
        ):
            _stop("PARTITION_ENDPOINT_BATCH_INVALID")

    def __repr__(self) -> str:
        return (
            "PartitionEndpointBatch("
            f"partition={self.partition!r}, decoded={self.decoded_episode_count}, "
            f"unevaluable={self.unevaluable_episode_count}, sealed=True)"
        )


def _endpoint_batch_digest(
    partition: str,
    stage: str,
    observations: Mapping[bytes, EndpointObservation],
    decoded_episode_count: int,
    unevaluable_episode_count: int,
    frame_sha256: str,
    source_sha256: str,
) -> str:
    episodes = tuple(sorted(observations))
    output = _batch_digest_prefix(
        _ENDPOINT_BATCH_DOMAIN,
        partition,
        stage,
        episodes,
        frame_sha256,
        source_sha256,
    )
    output.extend(_u32(decoded_episode_count, "PARTITION_BATCH_COMMITMENT_INVALID"))
    output.extend(
        _u32(unevaluable_episode_count, "PARTITION_BATCH_COMMITMENT_INVALID")
    )
    for episode in episodes:
        observation = observations[episode]
        if type(observation) is not EndpointObservation or type(
            observation.m_is_finite_valid
        ) is not bool:
            _stop("PARTITION_BATCH_COMMITMENT_INVALID")
        output.extend(b"\x01" if observation.m_is_finite_valid else b"\x00")
        if observation.m_star is None:
            output.extend(b"\x00")
        elif type(observation.m_star) is float and math.isfinite(
            observation.m_star
        ):
            output.extend(b"\x01" + struct.pack(">d", observation.m_star))
        else:
            _stop("PARTITION_BATCH_COMMITMENT_INVALID")
    return hashlib.sha256(output).hexdigest()


def _make_partition_endpoint_batch(
    *,
    partition: str,
    stage: str,
    observations: Mapping[bytes, EndpointObservation],
    decoded_episode_count: int,
    unevaluable_episode_count: int,
    frame_sha256: str,
    source_sha256: str,
) -> PartitionEndpointBatch:
    frozen = MappingProxyType(dict(observations))
    digest = _endpoint_batch_digest(
        partition,
        stage,
        frozen,
        decoded_episode_count,
        unevaluable_episode_count,
        frame_sha256,
        source_sha256,
    )
    return PartitionEndpointBatch(
        partition,
        stage,
        frozen,
        decoded_episode_count,
        unevaluable_episode_count,
        frame_sha256,
        source_sha256,
        _BatchCapability(digest, _seal=_BATCH_CAPABILITY_SEAL),
        _ENDPOINT_BATCH_SEAL,
    )


def _decode_gr_value(raw: bytes) -> float | None:
    try:
        text = raw.decode("ascii", errors="strict").strip()
        if not text or text.casefold() in {"na", "n/a", "nan", "null", "none"}:
            return None
        value = float(text)
    except (UnicodeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _stage_gr_endpoint_span(
    spans: tuple[tuple[int, int], ...]
) -> tuple[int, int]:
    """Stage-only endpoint location; structural parsing must never call this."""

    if len(spans) != len(_GR_HEADER):
        _stop("GR_ROW_WIDTH_CHANGED_AT_ENDPOINT_READ")
    return spans[_GR_VALUE_INDEX]


def _stage_gr_endpoint_bytes(
    raw_row: bytes,
    locator: _GrRowLocator,
    record: _EpisodeRecord,
) -> bytes:
    """Revalidate a whole row and slice only grvalue after stage authorization."""

    if len(raw_row) != locator.row_length:
        _stop("GR_ROW_RANGE_READ_FAILED")
    spans = _line_field_spans(raw_row)
    if len(spans) != len(_GR_HEADER):
        _stop("GR_ROW_WIDTH_CHANGED_AT_ENDPOINT_READ")
    try:
        cell = _strict_identity_text(
            _decode_gr_metadata(raw_row, spans, 0),
            "GR_CELL_INVALID",
            nfkc=True,
            maximum=80,
        )
        batch = _canonical_batch_gr(_decode_gr_metadata(raw_row, spans, 2))
        direct_id = _strict_identity_text(
            _decode_gr_metadata(raw_row, spans, 4),
            "GR_DIRECT_ID_INVALID",
            nfkc=False,
            maximum=100,
        )
        dose = _canonical_dose_um(
            _decode_gr_metadata(raw_row, spans, 5), explicit_unit=False
        )
        replicate = _strict_identity_text(
            _decode_gr_metadata(raw_row, spans, 8),
            "GR_REPLICATE_TOKEN_INVALID",
            nfkc=False,
            maximum=100,
        )
    except Gate1SafeError:
        raise
    if (
        (batch, cell, direct_id, dose)
        != (
            record.key.batch,
            record.key.cell,
            record.key.direct_id,
            record.key.dose_um,
        )
        or replicate != locator.replicate_token
    ):
        _stop("GR_ROW_IDENTITY_CHANGED_AT_ENDPOINT_READ")
    start, end = _stage_gr_endpoint_span(spans)
    return raw_row[start:end]


def decode_partition_gr_values(
    frame: PrivateRetainedFrame,
    capability: PartitionEndpointCapability,
) -> PartitionEndpointBatch:
    """Decode only primary GR values in the capability's exact partition."""
    if type(capability) is not PartitionEndpointCapability:
        _stop("PARTITION_ENDPOINT_CAPABILITY_INVALID")
    if capability._seal is not _CAPABILITY_SEAL:
        _stop("PARTITION_ENDPOINT_CAPABILITY_INVALID")
    if capability._consumed:
        _stop("PARTITION_ENDPOINT_CAPABILITY_REPLAYED")
    # Consume before opening or decoding, including all error paths.
    object.__setattr__(capability, "_consumed", True)
    if (
        capability._frame_sha256 != frame.retained_frame_sha256
        or capability._source_sha256 != frame.source_manifest_sha256
    ):
        _stop("PARTITION_ENDPOINT_CAPABILITY_FRAME_MISMATCH")
    expected_stage = {
        "LEARN": "DEVELOPMENT",
        "CALIBRATION": "DEVELOPMENT",
        "CERTIFICATION": "CERTIFICATION",
        "FINAL_LOCK": "FINAL",
    }
    if expected_stage.get(capability.partition) != capability.stage:
        _stop("PARTITION_ENDPOINT_STAGE_NOT_AUTHORIZED")
    selected = {
        episode: record
        for episode, record in frame.records.items()
        if record.partition == capability.partition
    }
    locators = [
        locator
        for record in selected.values()
        for locator in record.gr_row_locators
    ]
    raw_by_locator = frame._gr_reader.read_many(locators)
    observations: dict[bytes, EndpointObservation] = {}
    unevaluable = 0
    for episode in sorted(selected):
        record = selected[episode]
        try:
            values = [
                _decode_gr_value(
                    _stage_gr_endpoint_bytes(
                        raw_by_locator[locator], locator, record
                    )
                )
                for locator in record.gr_row_locators
            ]
        except (Gate1SafeError, ArithmeticError, ValueError):
            if capability.stage == "DEVELOPMENT":
                _stop("STOP_DEVELOPMENT_M_FRAME_DRIFT")
            observations[episode] = EndpointObservation(False, None)
            unevaluable += 1
            continue
        if len(values) != 3 or any(value is None for value in values):
            if capability.stage == "DEVELOPMENT":
                _stop("STOP_DEVELOPMENT_M_FRAME_DRIFT")
            observations[episode] = EndpointObservation(False, None)
            unevaluable += 1
            continue
        finite_values = [value for value in values if value is not None]
        try:
            mean = math.fsum(finite_values) / 3.0
            valid_mean = math.isfinite(mean)
        except (ArithmeticError, ValueError):
            mean = 0.0
            valid_mean = False
        if not valid_mean:
            if capability.stage == "DEVELOPMENT":
                _stop("STOP_DEVELOPMENT_M_FRAME_DRIFT")
            observations[episode] = EndpointObservation(False, None)
            unevaluable += 1
            continue
        observations[episode] = EndpointObservation(True, min(1.0, max(-1.0, mean)))
    return _make_partition_endpoint_batch(
        partition=capability.partition,
        stage=capability.stage,
        observations=observations,
        decoded_episode_count=len(observations),
        unevaluable_episode_count=unevaluable,
        frame_sha256=frame.retained_frame_sha256,
        source_sha256=frame.source_manifest_sha256,
    )


def read_partition_gr_values(
    frame: PrivateRetainedFrame,
    grant: object,
) -> PartitionEndpointBatch:
    """Consume one state grant and return the exact partition GR reduction.

    The intermediate endpoint capability never crosses this public wrapper.
    It is minted and consumed within the same call, including on error paths.
    """

    capability = _issue_partition_endpoint_capability(frame, grant)
    return decode_partition_gr_values(frame, capability)


def _validate_model_row_frame(frame: PrivateRetainedFrame) -> None:
    if type(frame) is not PrivateRetainedFrame or frame._seal is not _FRAME_SEAL:
        _stop("PRIVATE_RETAINED_FRAME_TOKEN_INVALID")
    frame.__post_init__()
    _assert_frame_signature_runtime_integrity(frame)


def _expected_partition_episodes(
    frame: PrivateRetainedFrame,
    partition: str,
) -> tuple[bytes, ...]:
    if partition not in PARTITIONS:
        _stop("PARTITION_MODEL_ROW_FRAME_INVALID")
    selected = tuple(
        sorted(
            episode
            for episode, record in frame.records.items()
            if record.partition == partition
        )
    )
    if not selected:
        _stop("PARTITION_MODEL_ROW_FRAME_INVALID")
    return selected


def _validate_partition_numeric_batch(
    frame: PrivateRetainedFrame,
    batch: PartitionGctxBatch,
    *,
    partition: str,
    timepoint: str,
) -> Mapping[bytes, np.ndarray]:
    if (
        type(batch) is not PartitionGctxBatch
        or batch._seal is not _GCTX_BATCH_SEAL
        or batch.partition != partition
        or batch.timepoint != timepoint
        or batch.frame_sha256 != frame.retained_frame_sha256
        or batch.source_sha256 != frame.source_manifest_sha256
        or batch.episode_bytes
        != _expected_partition_episodes(frame, partition)
        or type(batch.matrix) is not np.ndarray
        or batch.matrix.dtype != np.dtype(np.float64)
        or batch.matrix.shape != (len(batch.episode_bytes), 978)
        or not batch.matrix.flags.c_contiguous
        or batch.matrix.flags.writeable
        or not np.isfinite(batch.matrix).all()
    ):
        _stop("PARTITION_MODEL_NUMERIC_BATCH_INVALID")
    batch.__post_init__()
    return MappingProxyType(
        {
            episode: batch.matrix[index]
            for index, episode in enumerate(batch.episode_bytes)
        }
    )


def _owned_read_only_vector(value: np.ndarray) -> np.ndarray:
    result = np.array(value, dtype=np.float64, order="C", copy=True)
    if result.shape != (978,) or not np.isfinite(result).all():
        _stop("PARTITION_MODEL_NUMERIC_BATCH_INVALID")
    result.setflags(write=False)
    return result


def _private_episode(
    frame: PrivateRetainedFrame,
    episode: bytes,
    x: np.ndarray,
    *,
    z: np.ndarray | None,
    m_raw: float | None,
    structurally_evaluable: bool,
) -> object:
    try:
        from gate1model.features import validate_episode_row_identity
        from gate1model.private_types import PrivateEpisode

        record = frame.records[episode]
        dose = float(record.key.dose_um)
        if not math.isfinite(dose) or dose <= 0.0:
            _stop("PARTITION_MODEL_ROW_DOSE_INVALID")
        row = PrivateEpisode(
            episode_bytes=episode,
            component_bytes=record.component_bytes,
            batch=record.key.batch.encode("utf-8", errors="strict"),
            cell=record.key.cell.encode("utf-8", errors="strict"),
            dose_um=dose,
            x=_owned_read_only_vector(x),
            z=None if z is None else _owned_read_only_vector(z),
            m_raw=m_raw,
            structurally_evaluable=structurally_evaluable,
        )
        validate_episode_row_identity(row)
        return row
    except Gate1SafeError:
        raise
    except Exception as exc:
        code = getattr(getattr(exc, "code", None), "value", None)
        _stop(code if type(code) is str else "PARTITION_MODEL_ROW_INVALID")


def assemble_partition_x_only_rows(
    frame: PrivateRetainedFrame,
    x_batch: PartitionGctxBatch,
    *,
    partition: str,
) -> tuple[object, ...]:
    """Join one authenticated X batch to exact primary-frame identities."""

    _validate_model_row_frame(frame)
    if partition in {"LEARN", "CALIBRATION"}:
        timepoint = "X_3H_OUTCOME"
    elif partition in {"CERTIFICATION", "FINAL_LOCK"}:
        timepoint = "X_3H_DECISION"
    else:
        _stop("PARTITION_MODEL_ROW_FRAME_INVALID")
    x_by_episode = _validate_partition_numeric_batch(
        frame,
        x_batch,
        partition=partition,
        timepoint=timepoint,
    )
    episodes = _expected_partition_episodes(frame, partition)
    if not set(episodes).issubset(x_by_episode):
        _stop("PARTITION_MODEL_ROW_FRAME_INVALID")
    return tuple(
        _private_episode(
            frame,
            episode,
            x_by_episode[episode],
            z=None,
            m_raw=None,
            structurally_evaluable=True,
        )
        for episode in episodes
    )


def assemble_partition_outcome_rows(
    frame: PrivateRetainedFrame,
    x_batch: PartitionGctxBatch,
    z_batch: PartitionGctxBatch,
    endpoint_batch: PartitionEndpointBatch,
    *,
    partition: str,
) -> tuple[object, ...]:
    """Join the exact primary X/Z/M batches."""

    _validate_model_row_frame(frame)
    x_timepoint = (
        "X_3H_OUTCOME"
        if partition in {"LEARN", "CALIBRATION"}
        else "X_3H_DECISION"
    )
    x_by_episode = _validate_partition_numeric_batch(
        frame,
        x_batch,
        partition=partition,
        timepoint=x_timepoint,
    )
    z_by_episode = _validate_partition_numeric_batch(
        frame,
        z_batch,
        partition=partition,
        timepoint="Z_24H_OUTCOME",
    )
    primary = _expected_partition_episodes(frame, partition)
    expected_stage = {
        "LEARN": "DEVELOPMENT",
        "CALIBRATION": "DEVELOPMENT",
        "CERTIFICATION": "CERTIFICATION",
        "FINAL_LOCK": "FINAL",
    }.get(partition)
    if (
        type(endpoint_batch) is not PartitionEndpointBatch
        or endpoint_batch._seal is not _ENDPOINT_BATCH_SEAL
        or endpoint_batch.partition != partition
        or endpoint_batch.stage != expected_stage
        or endpoint_batch.frame_sha256 != frame.retained_frame_sha256
        or endpoint_batch.source_sha256 != frame.source_manifest_sha256
        or set(endpoint_batch.observations) != set(primary)
        or endpoint_batch.decoded_episode_count != len(primary)
    ):
        _stop("PARTITION_MODEL_ENDPOINT_BATCH_INVALID")
    endpoint_batch.__post_init__()
    unevaluable = 0
    for episode in primary:
        observation = endpoint_batch.observations[episode]
        if (
            type(observation) is not EndpointObservation
            or type(observation.m_is_finite_valid) is not bool
            or (
                observation.m_is_finite_valid
                and (
                    type(observation.m_star) is not float
                    or not math.isfinite(observation.m_star)
                    or not -1.0 <= observation.m_star <= 1.0
                )
            )
            or (not observation.m_is_finite_valid and observation.m_star is not None)
        ):
            _stop("PARTITION_MODEL_ENDPOINT_BATCH_INVALID")
        unevaluable += int(not observation.m_is_finite_valid)
    if endpoint_batch.unevaluable_episode_count != unevaluable:
        _stop("PARTITION_MODEL_ENDPOINT_BATCH_INVALID")
    if partition in {"LEARN", "CALIBRATION"} and unevaluable:
        _stop("STOP_DEVELOPMENT_M_FRAME_DRIFT")
    return tuple(
        _private_episode(
            frame,
            episode,
            x_by_episode[episode],
            z=z_by_episode[episode],
            m_raw=endpoint_batch.observations[episode].m_star,
            structurally_evaluable=endpoint_batch.observations[
                episode
            ].m_is_finite_valid,
        )
        for episode in primary
    )


def build_official_feature_manifest_from_frame(
    structure: object,
    frame: PrivateRetainedFrame,
    *,
    verified: VerifiedSourceSet | None = None,
) -> object:
    """Build the frozen model manifest from sealed structure/frame identities."""

    _validate_model_row_frame(frame)
    _validate_gctx_frame_binding(structure, frame, verified)
    try:
        from gate1model import build_official_feature_manifest

        features = tuple(
            identifier.encode("ascii", errors="strict")
            for identifier in structure.landmark_ids_in_numeric_order
        )
        cells = {
            record.key.cell.encode("utf-8", errors="strict")
            for record in frame.records.values()
        }
        batches = {
            record.key.batch.encode("utf-8", errors="strict")
            for record in frame.records.values()
        }
        if (
            len(features) != 978
            or cells != {value.encode("ascii") for value in TARGET_CELLS}
            or batches != {value.encode("ascii") for value in TARGET_BATCHES}
        ):
            _stop("OFFICIAL_FEATURE_MANIFEST_FRAME_INVALID")
        return build_official_feature_manifest(features, cells, batches)
    except Gate1SafeError:
        raise
    except Exception as exc:
        code = getattr(getattr(exc, "code", None), "value", None)
        _stop(code if type(code) is str else "OFFICIAL_FEATURE_MANIFEST_FRAME_INVALID")


__all__ = [
    "EndpointObservation",
    "GctxStructuralScan",
    "PartitionEndpointBatch",
    "PartitionGctxBatch",
    "PrivateRetainedFrame",
    "RequiredSignaturePlan",
    "build_official_retained_frame",
    "build_official_feature_manifest_from_frame",
    "assemble_partition_outcome_rows",
    "assemble_partition_x_only_rows",
    "consume_partition_decision_metadata_access",
    "issue_model_binding_pair",
    "issue_partition_value_grant",
    "read_partition_gr_values",
    "read_partition_gctx_values",
    "scan_partition_gctx_finiteness",
]
