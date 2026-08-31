"""Private decompression, structural inspection and narrow GCTX extraction."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence

import h5py
import numpy as np

from .source_verifier import (
    Gate1SafeError,
    ROLE_GENE,
    ROLE_MATRIX,
    ROLE_SIG,
    SourceSpec,
    VerifiedSourceSet,
    _absolute_lexical_path,
    _assert_current_source_set,
    _assert_directory_path_identity,
    _assert_file_path_identity,
    _assert_open_source_unchanged,
    _assert_verified_source_role_current,
    _descriptor_fingerprint,
    _open_directory_no_symlink_chain,
    _open_verified_source_descriptor,
    _regular_file_descriptor,
    _verify_open_source,
)


MATRIX_PATH = "/0/DATA/0/matrix"
ROW_ID_PATH = "/0/META/ROW/id"
COL_ID_PATH = "/0/META/COL/id"
OFFICIAL_GENE_COUNT = 12_328
OFFICIAL_SIGNATURE_COUNT = 118_050
OFFICIAL_LANDMARK_COUNT = 978
_COPY_CHUNK = 8 * 1024 * 1024
_ASCII_INTEGER = re.compile(r"^[0-9]+$")
_GCTX_RECEIPT_SEAL = object()
_GCTX_STRUCTURE_SEAL = object()
_RETAINED_FRAME_PLAN_SEAL = object()

OFFICIAL_SINGLETON_COMPONENT_COUNT = 105
OFFICIAL_PRIMARY_EPISODE_COUNT = 4_049
OFFICIAL_PARTITION_COMPONENT_COUNTS = MappingProxyType(
    {"LEARN": 42, "CALIBRATION": 21, "CERTIFICATION": 21, "FINAL_LOCK": 21}
)


def _safe_regular_path(path: Path, code: str) -> None:
    try:
        with _regular_file_descriptor(path):
            pass
    except Gate1SafeError:
        raise Gate1SafeError(code) from None


def _safe_directory(path: Path, code: str) -> None:
    _, descriptor = _open_directory_no_symlink_chain(path, code)
    os.close(descriptor)


@dataclass(frozen=True)
class DecompressedGctx:
    path: Path = field(repr=False)
    byte_size: int
    sha256: str
    file_identity: tuple[int, int, int, int, int] = field(repr=False)
    source_manifest_sha256: str = field(repr=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._seal is not _GCTX_RECEIPT_SEAL:
            raise Gate1SafeError("GCTX_RECEIPT_TOKEN_INVALID")
        if type(self.byte_size) is not int or self.byte_size <= 0:
            raise Gate1SafeError("GCTX_RECEIPT_SIZE_INVALID")
        if len(self.sha256) != 64 or any(ch not in "0123456789abcdef" for ch in self.sha256):
            raise Gate1SafeError("GCTX_RECEIPT_HASH_INVALID")
        if len(self.source_manifest_sha256) != 64 or any(
            ch not in "0123456789abcdef" for ch in self.source_manifest_sha256
        ):
            raise Gate1SafeError("GCTX_RECEIPT_SOURCE_MANIFEST_INVALID")
        if (
            type(self.file_identity) is not tuple
            or len(self.file_identity) != 5
            or not all(type(item) is int for item in self.file_identity)
            or self.file_identity[2] != self.byte_size
        ):
            raise Gate1SafeError("GCTX_RECEIPT_IDENTITY_INVALID")

    def private_internal_summary(self) -> dict[str, Any]:
        """Private runner metadata; this is not an outbox schema."""
        return {
            "decompression_status": "PASS",
            "private_decompressed_byte_size": self.byte_size,
            "private_decompressed_sha256": self.sha256,
        }


def _require_sha256(value: Any, code: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise Gate1SafeError(code)
    return value


def _canonical_signature_ids(values: Sequence[str], code: str) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise Gate1SafeError(code)
    identifiers = tuple(values)
    if not identifiers:
        raise Gate1SafeError(code)
    if not all(
        type(identifier) is str
        and identifier
        and identifier == identifier.strip()
        and "\n" not in identifier
        and "\r" not in identifier
        for identifier in identifiers
    ):
        raise Gate1SafeError(code)
    if len(identifiers) != len(set(identifiers)):
        raise Gate1SafeError("RETAINED_FRAME_SIGNATURE_DUPLICATE")
    return tuple(sorted(identifiers, key=lambda identifier: identifier.encode("utf-8")))


def _retained_frame_plan_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class RetainedFramePlanBinding:
    """Sealed primary-frame binding to the exact required X/Z reads."""

    data_contract_sha256: str
    source_manifest_sha256: str
    singleton_component_count: int
    singleton_component_set_sha256: str
    primary_episode_count: int
    primary_episode_set_sha256: str
    retained_frame_sha256: str
    partition_component_counts: Mapping[str, int]
    required_x_signature_ids: tuple[str, ...] = field(repr=False)
    required_z_signature_ids: tuple[str, ...] = field(repr=False)
    plan_sha256: str
    provenance: str
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._seal is not _RETAINED_FRAME_PLAN_SEAL:
            raise Gate1SafeError("RETAINED_FRAME_PLAN_TOKEN_INVALID")
        for digest, code in (
            (self.data_contract_sha256, "RETAINED_FRAME_CONTRACT_HASH_INVALID"),
            (self.source_manifest_sha256, "RETAINED_FRAME_SOURCE_HASH_INVALID"),
            (self.singleton_component_set_sha256, "RETAINED_FRAME_COMPONENT_HASH_INVALID"),
            (self.primary_episode_set_sha256, "RETAINED_FRAME_PRIMARY_HASH_INVALID"),
            (self.retained_frame_sha256, "RETAINED_FRAME_HASH_INVALID"),
            (self.plan_sha256, "RETAINED_FRAME_PLAN_HASH_INVALID"),
        ):
            _require_sha256(digest, code)
        if self.singleton_component_count != OFFICIAL_SINGLETON_COMPONENT_COUNT:
            raise Gate1SafeError("RETAINED_FRAME_COMPONENT_COUNT_MISMATCH")
        if self.primary_episode_count != OFFICIAL_PRIMARY_EPISODE_COUNT:
            raise Gate1SafeError("RETAINED_FRAME_PRIMARY_COUNT_MISMATCH")
        partitions = dict(self.partition_component_counts)
        if partitions != dict(OFFICIAL_PARTITION_COMPONENT_COUNTS):
            raise Gate1SafeError("RETAINED_FRAME_PARTITION_COUNTS_MISMATCH")
        x_ids = _canonical_signature_ids(
            self.required_x_signature_ids,
            "RETAINED_FRAME_X_SIGNATURES_INVALID",
        )
        z_ids = _canonical_signature_ids(
            self.required_z_signature_ids,
            "RETAINED_FRAME_Z_SIGNATURES_INVALID",
        )
        if x_ids != self.required_x_signature_ids or z_ids != self.required_z_signature_ids:
            raise Gate1SafeError("RETAINED_FRAME_SIGNATURE_ORDER_INVALID")
        if set(x_ids) & set(z_ids):
            raise Gate1SafeError("RETAINED_FRAME_XZ_SIGNATURE_OVERLAP")
        if self.provenance not in {"OFFICIAL", "SYNTHETIC_TEST_ONLY"}:
            raise Gate1SafeError("RETAINED_FRAME_PROVENANCE_INVALID")
        if self.provenance == "OFFICIAL" and (
            len(x_ids) != self.primary_episode_count
            or len(z_ids) != self.primary_episode_count
            or len(x_ids) != OFFICIAL_PRIMARY_EPISODE_COUNT
        ):
            raise Gate1SafeError("RETAINED_FRAME_OFFICIAL_SIGNATURE_COUNT_MISMATCH")
        canonical_payload = {
            "data_contract_sha256": self.data_contract_sha256,
            "partition_component_counts": partitions,
            "primary_episode_count": self.primary_episode_count,
            "primary_episode_set_sha256": self.primary_episode_set_sha256,
            "required_x_signature_ids": list(x_ids),
            "required_z_signature_ids": list(z_ids),
            "retained_frame_sha256": self.retained_frame_sha256,
            "singleton_component_count": self.singleton_component_count,
            "singleton_component_set_sha256": self.singleton_component_set_sha256,
            "source_manifest_sha256": self.source_manifest_sha256,
        }
        if _retained_frame_plan_digest(canonical_payload) != self.plan_sha256:
            raise Gate1SafeError("RETAINED_FRAME_PLAN_DIGEST_MISMATCH")
        object.__setattr__(self, "partition_component_counts", MappingProxyType(partitions))

    def private_internal_summary(self) -> dict[str, Any]:
        """Private runner metadata; this is not an outbox schema."""
        return {
            "partition_component_counts": dict(self.partition_component_counts),
            "plan_sha256": self.plan_sha256,
            "primary_episode_count": self.primary_episode_count,
            "required_x_signature_count": len(self.required_x_signature_ids),
            "required_z_signature_count": len(self.required_z_signature_ids),
            "singleton_component_count": self.singleton_component_count,
        }


def _seal_retained_frame_plan(
    verified: VerifiedSourceSet,
    *,
    singleton_component_set_sha256: str,
    primary_episode_set_sha256: str,
    retained_frame_sha256: str,
    required_x_signature_ids: Sequence[str],
    required_z_signature_ids: Sequence[str],
    required_provenance: str,
) -> RetainedFramePlanBinding:
    if verified.provenance != required_provenance:
        raise Gate1SafeError("RETAINED_FRAME_SOURCE_PROVENANCE_MISMATCH")
    x_ids = _canonical_signature_ids(
        required_x_signature_ids,
        "RETAINED_FRAME_X_SIGNATURES_INVALID",
    )
    z_ids = _canonical_signature_ids(
        required_z_signature_ids,
        "RETAINED_FRAME_Z_SIGNATURES_INVALID",
    )
    if set(x_ids) & set(z_ids):
        raise Gate1SafeError("RETAINED_FRAME_XZ_SIGNATURE_OVERLAP")
    if required_provenance == "OFFICIAL" and (
        len(x_ids) != OFFICIAL_PRIMARY_EPISODE_COUNT
        or len(z_ids) != OFFICIAL_PRIMARY_EPISODE_COUNT
    ):
        raise Gate1SafeError("RETAINED_FRAME_OFFICIAL_SIGNATURE_COUNT_MISMATCH")
    payload: dict[str, Any] = {
        "data_contract_sha256": verified.contract.contract_sha256,
        "partition_component_counts": dict(OFFICIAL_PARTITION_COMPONENT_COUNTS),
        "primary_episode_count": OFFICIAL_PRIMARY_EPISODE_COUNT,
        "primary_episode_set_sha256": _require_sha256(
            primary_episode_set_sha256,
            "RETAINED_FRAME_PRIMARY_HASH_INVALID",
        ),
        "required_x_signature_ids": list(x_ids),
        "required_z_signature_ids": list(z_ids),
        "retained_frame_sha256": _require_sha256(
            retained_frame_sha256,
            "RETAINED_FRAME_HASH_INVALID",
        ),
        "singleton_component_count": OFFICIAL_SINGLETON_COMPONENT_COUNT,
        "singleton_component_set_sha256": _require_sha256(
            singleton_component_set_sha256,
            "RETAINED_FRAME_COMPONENT_HASH_INVALID",
        ),
        "source_manifest_sha256": verified.private_manifest_sha256,
    }
    return RetainedFramePlanBinding(
        data_contract_sha256=payload["data_contract_sha256"],
        source_manifest_sha256=payload["source_manifest_sha256"],
        singleton_component_count=payload["singleton_component_count"],
        singleton_component_set_sha256=payload["singleton_component_set_sha256"],
        primary_episode_count=payload["primary_episode_count"],
        primary_episode_set_sha256=payload["primary_episode_set_sha256"],
        retained_frame_sha256=payload["retained_frame_sha256"],
        partition_component_counts=payload["partition_component_counts"],
        required_x_signature_ids=x_ids,
        required_z_signature_ids=z_ids,
        plan_sha256=_retained_frame_plan_digest(payload),
        provenance=required_provenance,
        _seal=_RETAINED_FRAME_PLAN_SEAL,
    )


def _seal_official_retained_frame_plan(
    verified: VerifiedSourceSet,
    **fields: Any,
) -> RetainedFramePlanBinding:
    """Private integration factory for the future exact-join/frame builder."""
    if verified.provenance != "OFFICIAL" or not verified.contract.is_official:
        raise Gate1SafeError("OFFICIAL_VERIFIED_SOURCE_REQUIRED")
    return _seal_retained_frame_plan(verified, required_provenance="OFFICIAL", **fields)


def _seal_synthetic_retained_frame_plan(
    verified: VerifiedSourceSet,
    **fields: Any,
) -> RetainedFramePlanBinding:
    """Private test seam; it cannot issue an official plan token."""
    if verified.provenance != "SYNTHETIC_TEST_ONLY" or verified.contract.is_official:
        raise Gate1SafeError("SYNTHETIC_VERIFIED_SOURCE_REQUIRED")
    return _seal_retained_frame_plan(
        verified,
        required_provenance="SYNTHETIC_TEST_ONLY",
        **fields,
    )


def _decompress_bound_gctx(verified: VerifiedSourceSet, destination: Path) -> DecompressedGctx:
    source = verified.path_for_role(ROLE_MATRIX)
    source_spec = verified.contract.specs_by_role[ROLE_MATRIX]
    destination = _absolute_lexical_path(destination)
    if source.name.endswith(".gctx.gz") is False or destination.name.endswith(".gctx") is False:
        raise Gate1SafeError("GCTX_DECOMPRESSION_SUFFIX_INVALID")
    if destination.name in {"", ".", ".."} or Path(destination.name).name != destination.name:
        raise Gate1SafeError("GCTX_PRIVATE_DESTINATION_NAME_INVALID")
    parent_path, parent_fd = _open_directory_no_symlink_chain(
        destination.parent,
        "GCTX_PRIVATE_DESTINATION_PARENT_INVALID",
    )
    try:
        parent_metadata = os.fstat(parent_fd)
    except OSError:
        os.close(parent_fd)
        raise Gate1SafeError("GCTX_PRIVATE_DESTINATION_PARENT_INVALID") from None
    parent_identity = (parent_metadata.st_dev, parent_metadata.st_ino)
    if (
        not stat.S_ISDIR(parent_metadata.st_mode)
        or parent_metadata.st_uid != os.geteuid()
        or parent_metadata.st_mode & 0o077
    ):
        os.close(parent_fd)
        raise Gate1SafeError("GCTX_PRIVATE_DESTINATION_PARENT_NOT_PRIVATE")

    if parent_path != destination.parent:
        os.close(parent_fd)
        raise Gate1SafeError("GCTX_PRIVATE_DESTINATION_PARENT_INVALID")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        output_fd = os.open(destination.name, flags, 0o600, dir_fd=parent_fd)
    except OSError:
        os.close(parent_fd)
        raise Gate1SafeError("GCTX_PRIVATE_DESTINATION_EXISTS") from None

    total = 0
    digest = hashlib.sha256()
    completed = False
    output_identity: tuple[int, int, int, int, int] | None = None
    try:
        with _open_verified_source_descriptor(verified, ROLE_MATRIX) as raw_input:
            source_fingerprint = _verify_open_source(
                raw_input,
                source_spec,
                "GCTX_COMPRESSED_SOURCE_BINDING_MISMATCH",
            )
            with gzip.GzipFile(fileobj=raw_input, mode="rb") as compressed:
                with os.fdopen(output_fd, "wb", closefd=True) as output:
                    output_fd = -1
                    while True:
                        block = compressed.read(_COPY_CHUNK)
                        if not block:
                            break
                        output.write(block)
                        digest.update(block)
                        total += len(block)
                    output.flush()
                    os.fsync(output.fileno())
                    os.fchmod(output.fileno(), 0o400)
                    output_identity = _descriptor_fingerprint(output)
            _assert_open_source_unchanged(raw_input, source_fingerprint)
        _assert_verified_source_role_current(verified, ROLE_MATRIX)
        if total <= 0:
            raise Gate1SafeError("GCTX_DECOMPRESSED_EMPTY")
        if output_identity is None or output_identity[2] != total:
            raise Gate1SafeError("GCTX_PRIVATE_DESTINATION_IDENTITY_INVALID")
        try:
            output_metadata = os.stat(
                destination.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except OSError:
            raise Gate1SafeError("GCTX_PRIVATE_DESTINATION_IDENTITY_INVALID") from None
        if (
            not stat.S_ISREG(output_metadata.st_mode)
            or output_metadata.st_uid != os.geteuid()
            or output_metadata.st_mode & 0o077
            or output_metadata.st_nlink != 1
            or (output_metadata.st_dev, output_metadata.st_ino, output_metadata.st_size)
            != (output_identity[0], output_identity[1], output_identity[2])
        ):
            raise Gate1SafeError("GCTX_PRIVATE_DESTINATION_IDENTITY_INVALID")
        _assert_directory_path_identity(
            destination.parent,
            parent_identity,
            "GCTX_PRIVATE_DESTINATION_PARENT_CHANGED",
        )
        _assert_file_path_identity(
            destination,
            output_identity,
            "GCTX_PRIVATE_DESTINATION_PATH_CHANGED",
        )
        completed = True
    except Gate1SafeError:
        raise
    except (OSError, EOFError, gzip.BadGzipFile):
        raise Gate1SafeError("GCTX_DECOMPRESSION_FAILED") from None
    finally:
        if output_fd >= 0:
            os.close(output_fd)
        if not completed:
            try:
                os.unlink(destination.name, dir_fd=parent_fd)
            except OSError:
                pass
        os.close(parent_fd)
    if output_identity is None:
        raise Gate1SafeError("GCTX_PRIVATE_DESTINATION_IDENTITY_INVALID")
    return DecompressedGctx(
        path=destination,
        byte_size=total,
        sha256=digest.hexdigest(),
        file_identity=output_identity,
        source_manifest_sha256=verified.private_manifest_sha256,
        _seal=_GCTX_RECEIPT_SEAL,
    )


def decompress_verified_gctx(verified: VerifiedSourceSet, destination: Path) -> DecompressedGctx:
    """Decompress the exact official matrix to a new private file."""
    if verified.provenance != "OFFICIAL" or not verified.contract.is_official:
        raise Gate1SafeError("OFFICIAL_VERIFIED_SOURCE_REQUIRED")
    _assert_current_source_set(verified, roles_reverified_elsewhere=frozenset({ROLE_MATRIX}))
    return _decompress_bound_gctx(verified, destination)


def _decompress_synthetic_verified_gctx(
    verified: VerifiedSourceSet,
    destination: Path,
) -> DecompressedGctx:
    """Private test seam; it cannot accept an official source token."""
    if verified.provenance != "SYNTHETIC_TEST_ONLY" or verified.contract.is_official:
        raise Gate1SafeError("SYNTHETIC_VERIFIED_SOURCE_REQUIRED")
    _assert_current_source_set(verified, roles_reverified_elsewhere=frozenset({ROLE_MATRIX}))
    return _decompress_bound_gctx(verified, destination)


def _gzip_text_rows(
    path: Path,
    expected_spec: SourceSpec | None = None,
    *,
    verified: VerifiedSourceSet | None = None,
    verified_role: str | None = None,
) -> Iterator[list[str]]:
    raw_handle = None
    compressed = None
    text = None
    try:
        if (verified is None) != (verified_role is None):
            raise Gate1SafeError("METADATA_VERIFIED_BINDING_INVALID")
        raw_handle = (
            _open_verified_source_descriptor(verified, verified_role)
            if verified is not None and verified_role is not None
            else _regular_file_descriptor(path)
        )
        fingerprint = (
            _verify_open_source(raw_handle, expected_spec, "METADATA_SOURCE_BINDING_MISMATCH")
            if expected_spec is not None
            else _descriptor_fingerprint(raw_handle)
        )
        compressed = gzip.GzipFile(fileobj=raw_handle, mode="rb")
        text = io.TextIOWrapper(compressed, encoding="utf-8-sig", errors="strict", newline="")
    except Gate1SafeError:
        if text is not None:
            text.close()
        elif compressed is not None:
            compressed.close()
        if raw_handle is not None:
            raw_handle.close()
        raise
    except (OSError, gzip.BadGzipFile, UnicodeError):
        if text is not None:
            text.close()
        elif compressed is not None:
            compressed.close()
        if raw_handle is not None:
            raw_handle.close()
        raise Gate1SafeError("METADATA_GZIP_OPEN_FAILED") from None
    try:
        yield from csv.reader(text, delimiter="\t")
        _assert_open_source_unchanged(raw_handle, fingerprint)
        if verified is not None and verified_role is not None:
            _assert_verified_source_role_current(verified, verified_role)
        else:
            _assert_file_path_identity(
                path,
                fingerprint,
                "METADATA_PATH_CHANGED_DURING_PARSE",
            )
    except Gate1SafeError:
        raise
    except (OSError, EOFError, gzip.BadGzipFile, UnicodeError, csv.Error):
        raise Gate1SafeError("METADATA_GZIP_PARSE_FAILED") from None
    finally:
        if text is not None:
            text.close()
        elif compressed is not None:
            compressed.close()
        if raw_handle is not None:
            raw_handle.close()


def _canonical_entrez(raw: str) -> tuple[int, str]:
    value = raw.strip()
    if _ASCII_INTEGER.fullmatch(value) is None:
        raise Gate1SafeError("GENE_ID_NOT_INTEGER")
    number = int(value)
    if number <= 0:
        raise Gate1SafeError("GENE_ID_NOT_POSITIVE")
    return number, str(number)


def _load_gene_metadata(
    path: Path,
    expected_gene_count: int,
    expected_landmark_count: int,
    expected_spec: SourceSpec | None = None,
    verified: VerifiedSourceSet | None = None,
) -> tuple[frozenset[str], tuple[str, ...], str]:
    rows = _gzip_text_rows(
        path,
        expected_spec,
        verified=verified,
        verified_role=ROLE_GENE if verified is not None else None,
    )
    try:
        header = next(rows)
    except StopIteration:
        raise Gate1SafeError("GENE_METADATA_EMPTY") from None
    if len(header) != len(set(header)) or "pr_gene_id" not in header or "pr_is_lm" not in header:
        raise Gate1SafeError("GENE_METADATA_HEADER_INVALID")
    gene_column = header.index("pr_gene_id")
    landmark_column = header.index("pr_is_lm")
    all_ids: set[str] = set()
    landmark_rows: list[tuple[int, str]] = []
    row_count = 0
    for row in rows:
        if len(row) != len(header):
            raise Gate1SafeError("GENE_METADATA_ROW_WIDTH_INVALID")
        row_count += 1
        numeric, canonical = _canonical_entrez(row[gene_column])
        if canonical in all_ids:
            raise Gate1SafeError("GENE_METADATA_DUPLICATE_ID")
        all_ids.add(canonical)
        flag = row[landmark_column].strip()
        if flag not in {"0", "1"}:
            raise Gate1SafeError("GENE_METADATA_LANDMARK_FLAG_INVALID")
        if flag == "1":
            landmark_rows.append((numeric, canonical))
    if row_count != expected_gene_count or len(all_ids) != expected_gene_count:
        raise Gate1SafeError("GENE_METADATA_COUNT_MISMATCH")
    if len(landmark_rows) != expected_landmark_count:
        raise Gate1SafeError("LANDMARK_COUNT_MISMATCH")
    landmark_rows.sort(key=lambda pair: pair[0])
    landmark_ids = tuple(canonical for _, canonical in landmark_rows)
    payload = ("\n".join(landmark_ids) + "\n").encode("ascii")
    return frozenset(all_ids), landmark_ids, hashlib.sha256(payload).hexdigest()


def _load_signature_metadata(
    path: Path,
    expected_fields: tuple[str, ...],
    expected_signature_count: int,
    expected_spec: SourceSpec | None = None,
    verified: VerifiedSourceSet | None = None,
) -> frozenset[str]:
    rows = _gzip_text_rows(
        path,
        expected_spec,
        verified=verified,
        verified_role=ROLE_SIG if verified is not None else None,
    )
    try:
        header = next(rows)
    except StopIteration:
        raise Gate1SafeError("SIGNATURE_METADATA_EMPTY") from None
    if tuple(header) != expected_fields:
        raise Gate1SafeError("SIGNATURE_METADATA_HEADER_INVALID")
    sig_column = header.index("sig_id")
    signature_ids: set[str] = set()
    row_count = 0
    for row in rows:
        if len(row) != len(header):
            raise Gate1SafeError("SIGNATURE_METADATA_ROW_WIDTH_INVALID")
        row_count += 1
        signature_id = row[sig_column]
        if not signature_id or signature_id != signature_id.strip() or "\n" in signature_id or "\r" in signature_id:
            raise Gate1SafeError("SIGNATURE_METADATA_ID_INVALID")
        if signature_id in signature_ids:
            raise Gate1SafeError("SIGNATURE_METADATA_DUPLICATE_ID")
        signature_ids.add(signature_id)
    if row_count != expected_signature_count or len(signature_ids) != expected_signature_count:
        raise Gate1SafeError("SIGNATURE_METADATA_COUNT_MISMATCH")
    return frozenset(signature_ids)


def _decode_hdf5_ids(dataset: h5py.Dataset, expected_count: int, axis_code: str) -> tuple[str, ...]:
    if dataset.ndim != 1 or dataset.shape[0] != expected_count:
        raise Gate1SafeError(f"GCTX_{axis_code}_ID_SHAPE_MISMATCH")
    try:
        raw_values = dataset[...]
    except Exception:
        raise Gate1SafeError(f"GCTX_{axis_code}_ID_READ_FAILED") from None
    result: list[str] = []
    for raw in raw_values:
        if isinstance(raw, bytes):
            try:
                value = raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                raise Gate1SafeError(f"GCTX_{axis_code}_ID_ENCODING_INVALID") from None
        elif isinstance(raw, str):
            value = raw
        elif isinstance(raw, np.bytes_):
            try:
                value = bytes(raw).decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                raise Gate1SafeError(f"GCTX_{axis_code}_ID_ENCODING_INVALID") from None
        else:
            raise Gate1SafeError(f"GCTX_{axis_code}_ID_TYPE_INVALID")
        if not value or value != value.strip() or "\n" in value or "\r" in value:
            raise Gate1SafeError(f"GCTX_{axis_code}_ID_INVALID")
        result.append(value)
    if len(result) != len(set(result)):
        raise Gate1SafeError(f"GCTX_{axis_code}_ID_DUPLICATE")
    return tuple(result)


@dataclass(frozen=True)
class GctxStructure:
    path: Path = field(repr=False)
    # Logical orientation is defined by /META/ROW and /META/COL.  cmapPy stores
    # the numeric dataset transposed relative to those metadata axes.
    orientation: str
    physical_matrix_shape: tuple[int, int]
    landmark_ids_in_numeric_order: tuple[str, ...] = field(repr=False)
    landmark_positions_sorted: tuple[int, ...] = field(repr=False)
    landmark_desired_indices_for_sorted: tuple[int, ...] = field(repr=False)
    signature_positions: dict[str, int] = field(repr=False)
    ordered_feature_ids_sha256: str
    file_sha256: str = field(repr=False)
    file_identity: tuple[int, int, int, int, int] = field(repr=False)
    data_contract_sha256: str = field(repr=False)
    source_manifest_sha256: str = field(repr=False)
    provenance: str
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._seal is not _GCTX_STRUCTURE_SEAL:
            raise Gate1SafeError("GCTX_STRUCTURE_TOKEN_INVALID")
        if self.orientation not in {"GENES_ON_ROWS", "GENES_ON_COLUMNS"}:
            raise Gate1SafeError("GCTX_ORIENTATION_INVALID")
        if (
            type(self.physical_matrix_shape) is not tuple
            or len(self.physical_matrix_shape) != 2
            or not all(type(item) is int and item > 0 for item in self.physical_matrix_shape)
        ):
            raise Gate1SafeError("GCTX_STRUCTURE_SHAPE_INVALID")
        if len(self.file_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in self.file_sha256):
            raise Gate1SafeError("GCTX_STRUCTURE_HASH_INVALID")
        _require_sha256(self.data_contract_sha256, "GCTX_STRUCTURE_CONTRACT_HASH_INVALID")
        _require_sha256(self.source_manifest_sha256, "GCTX_STRUCTURE_SOURCE_HASH_INVALID")
        if (
            type(self.file_identity) is not tuple
            or len(self.file_identity) != 5
            or not all(type(item) is int for item in self.file_identity)
        ):
            raise Gate1SafeError("GCTX_STRUCTURE_IDENTITY_INVALID")
        if self.provenance not in {"OFFICIAL", "SYNTHETIC_TEST_ONLY", "SYNTHETIC_TEST_UNBOUND"}:
            raise Gate1SafeError("GCTX_STRUCTURE_PROVENANCE_INVALID")
        object.__setattr__(self, "signature_positions", MappingProxyType(dict(self.signature_positions)))

    @property
    def matrix_shape(self) -> tuple[int, int]:
        """Physical HDF5 dataset shape; retained for structural commitments."""
        return self.physical_matrix_shape

    def private_internal_summary(self) -> dict[str, Any]:
        """Private runner metadata; this is not an outbox schema."""
        return {
            "landmark_count": len(self.landmark_ids_in_numeric_order),
            "matrix_dimensions": list(self.physical_matrix_shape),
            "ordered_feature_ids_sha256": self.ordered_feature_ids_sha256,
            "orientation": self.orientation,
            "structural_status": "PASS",
        }


def _inspect_gctx(
    gctx_path: Path,
    gene_info_path: Path,
    sig_info_path: Path,
    l1000_fields: tuple[str, ...],
    *,
    expected_gene_count: int,
    expected_signature_count: int,
    expected_landmark_count: int,
    gctx_receipt: DecompressedGctx | None = None,
    gene_spec: SourceSpec | None = None,
    sig_spec: SourceSpec | None = None,
    verified: VerifiedSourceSet | None = None,
) -> GctxStructure:
    gctx_path = _absolute_lexical_path(gctx_path)
    _safe_regular_path(gctx_path, "GCTX_PRIVATE_FILE_INVALID")
    if verified is not None:
        if gene_info_path != verified.path_for_role(ROLE_GENE) or sig_info_path != verified.path_for_role(ROLE_SIG):
            raise Gate1SafeError("GCTX_METADATA_SOURCE_BINDING_INVALID")
        data_contract_sha256 = verified.contract.contract_sha256
        source_manifest_sha256 = verified.private_manifest_sha256
        provenance = verified.provenance
    else:
        data_contract_sha256 = "0" * 64
        source_manifest_sha256 = "0" * 64
        provenance = "SYNTHETIC_TEST_UNBOUND"
    all_gene_ids, landmark_ids, landmark_digest = _load_gene_metadata(
        gene_info_path,
        expected_gene_count,
        expected_landmark_count,
        gene_spec,
        verified,
    )
    all_signature_ids = _load_signature_metadata(
        sig_info_path,
        l1000_fields,
        expected_signature_count,
        sig_spec,
        verified,
    )

    raw_handle = _regular_file_descriptor(gctx_path)
    file_identity = _descriptor_fingerprint(raw_handle)
    if gctx_receipt is not None:
        if gctx_path != gctx_receipt.path or file_identity != gctx_receipt.file_identity:
            raw_handle.close()
            raise Gate1SafeError("GCTX_RECEIPT_BINDING_MISMATCH")
        file_sha256 = gctx_receipt.sha256
    else:
        digest = hashlib.sha256()
        while True:
            block = raw_handle.read(_COPY_CHUNK)
            if not block:
                break
            digest.update(block)
        if _descriptor_fingerprint(raw_handle) != file_identity:
            raw_handle.close()
            raise Gate1SafeError("GCTX_CHANGED_DURING_INSPECTION")
        file_sha256 = digest.hexdigest()
        raw_handle.seek(0)

    try:
        with raw_handle:
            with h5py.File(raw_handle, "r") as handle:
                for required_path in (MATRIX_PATH, ROW_ID_PATH, COL_ID_PATH):
                    if required_path not in handle:
                        raise Gate1SafeError("GCTX_REQUIRED_PATH_MISSING")
                    if not isinstance(handle.get(required_path, getlink=True), h5py.HardLink):
                        raise Gate1SafeError("GCTX_REQUIRED_PATH_NOT_HARDLINK")
                matrix = handle[MATRIX_PATH]
                row_dataset = handle[ROW_ID_PATH]
                col_dataset = handle[COL_ID_PATH]
                if not isinstance(matrix, h5py.Dataset) or not isinstance(row_dataset, h5py.Dataset) or not isinstance(col_dataset, h5py.Dataset):
                    raise Gate1SafeError("GCTX_REQUIRED_PATH_NOT_DATASET")
                for dataset in (matrix, row_dataset, col_dataset):
                    if dataset.is_virtual or dataset.external:
                        raise Gate1SafeError("GCTX_EXTERNAL_OR_VIRTUAL_STORAGE_FORBIDDEN")
                if matrix.ndim != 2 or not (
                    np.issubdtype(matrix.dtype, np.integer) or np.issubdtype(matrix.dtype, np.floating)
                ):
                    raise Gate1SafeError("GCTX_MATRIX_TYPE_INVALID")
                row_count = row_dataset.shape[0] if row_dataset.ndim == 1 else -1
                col_count = col_dataset.shape[0] if col_dataset.ndim == 1 else -1
                if {row_count, col_count} != {expected_gene_count, expected_signature_count}:
                    raise Gate1SafeError("GCTX_AXIS_COUNTS_MISMATCH")
                row_ids = _decode_hdf5_ids(row_dataset, row_count, "ROW")
                col_ids = _decode_hdf5_ids(col_dataset, col_count, "COL")
                # cmapPy's GCTX writer persists the numeric dataset transposed
                # relative to the logical /META/ROW and /META/COL axes.
                if matrix.shape != (col_count, row_count):
                    raise Gate1SafeError("GCTX_MATRIX_METADATA_SHAPE_MISMATCH")
                physical_matrix_shape = (int(matrix.shape[0]), int(matrix.shape[1]))

                row_set = frozenset(row_ids)
                col_set = frozenset(col_ids)
                possibilities: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
                if row_set == all_gene_ids and col_set == all_signature_ids:
                    possibilities.append(("GENES_ON_ROWS", row_ids, col_ids))
                if row_set == all_signature_ids and col_set == all_gene_ids:
                    possibilities.append(("GENES_ON_COLUMNS", col_ids, row_ids))
                if len(possibilities) != 1:
                    raise Gate1SafeError("GCTX_ORIENTATION_NOT_UNIQUE")
                orientation, matrix_gene_ids, matrix_signature_ids = possibilities[0]
            if _descriptor_fingerprint(raw_handle) != file_identity:
                raise Gate1SafeError("GCTX_CHANGED_DURING_INSPECTION")
        _assert_file_path_identity(
            gctx_path,
            file_identity,
            "GCTX_PATH_CHANGED_DURING_INSPECTION",
        )
    except Gate1SafeError:
        raise
    except Exception:
        raise Gate1SafeError("GCTX_OPEN_OR_STRUCTURE_FAILED") from None

    gene_position = {identifier: index for index, identifier in enumerate(matrix_gene_ids)}
    try:
        desired_positions = [gene_position[identifier] for identifier in landmark_ids]
    except KeyError:
        raise Gate1SafeError("GCTX_LANDMARK_MISSING") from None
    sorted_pairs = sorted((position, desired_index) for desired_index, position in enumerate(desired_positions))
    sorted_positions = tuple(position for position, _ in sorted_pairs)
    desired_indices_for_sorted = tuple(desired_index for _, desired_index in sorted_pairs)
    signature_positions = {identifier: index for index, identifier in enumerate(matrix_signature_ids)}
    return GctxStructure(
        path=gctx_path,
        orientation=orientation,
        physical_matrix_shape=physical_matrix_shape,
        landmark_ids_in_numeric_order=landmark_ids,
        landmark_positions_sorted=sorted_positions,
        landmark_desired_indices_for_sorted=desired_indices_for_sorted,
        signature_positions=signature_positions,
        ordered_feature_ids_sha256=landmark_digest,
        file_sha256=file_sha256,
        file_identity=file_identity,
        data_contract_sha256=data_contract_sha256,
        source_manifest_sha256=source_manifest_sha256,
        provenance=provenance,
        _seal=_GCTX_STRUCTURE_SEAL,
    )


def inspect_official_gctx(decompressed: DecompressedGctx, verified: VerifiedSourceSet) -> GctxStructure:
    """Inspect the official GCTX against the exact frozen metadata axes."""
    if verified.provenance != "OFFICIAL" or not verified.contract.is_official:
        raise Gate1SafeError("OFFICIAL_VERIFIED_SOURCE_REQUIRED")
    if decompressed.source_manifest_sha256 != verified.private_manifest_sha256:
        raise Gate1SafeError("GCTX_SOURCE_MANIFEST_BINDING_MISMATCH")
    _assert_current_source_set(
        verified,
        roles_reverified_elsewhere=frozenset({ROLE_MATRIX, ROLE_GENE, ROLE_SIG}),
    )
    return _inspect_gctx(
        decompressed.path,
        verified.path_for_role(ROLE_GENE),
        verified.path_for_role(ROLE_SIG),
        verified.contract.l1000_fields,
        expected_gene_count=OFFICIAL_GENE_COUNT,
        expected_signature_count=OFFICIAL_SIGNATURE_COUNT,
        expected_landmark_count=OFFICIAL_LANDMARK_COUNT,
        gctx_receipt=decompressed,
        gene_spec=verified.contract.specs_by_role[ROLE_GENE],
        sig_spec=verified.contract.specs_by_role[ROLE_SIG],
        verified=verified,
    )


def _read_landmark_submatrix(
    structure: GctxStructure,
    requested_signature_ids: Sequence[str],
    *,
    chunk_size: int = 128,
) -> np.ndarray:
    """Private core; production entry points must supply a sealed retained-frame plan."""
    if type(chunk_size) is not int or chunk_size < 1:
        raise Gate1SafeError("GCTX_CHUNK_SIZE_INVALID")
    if not isinstance(requested_signature_ids, Sequence) or isinstance(requested_signature_ids, (str, bytes)):
        raise Gate1SafeError("GCTX_SIGNATURE_REQUEST_INVALID")
    requested = tuple(requested_signature_ids)
    if not requested or not all(type(identifier) is str and identifier for identifier in requested):
        raise Gate1SafeError("GCTX_SIGNATURE_REQUEST_INVALID")
    if len(requested) != len(set(requested)):
        raise Gate1SafeError("GCTX_SIGNATURE_REQUEST_DUPLICATE")
    try:
        positioned = [
            (structure.signature_positions[identifier], output_index)
            for output_index, identifier in enumerate(requested)
        ]
    except KeyError:
        raise Gate1SafeError("GCTX_SIGNATURE_REQUEST_MISSING") from None
    positioned.sort(key=lambda pair: pair[0])

    feature_count = len(structure.landmark_positions_sorted)
    output = np.empty((len(requested), feature_count), dtype=np.float64)
    feature_positions = list(structure.landmark_positions_sorted)
    desired_indices = np.asarray(structure.landmark_desired_indices_for_sorted, dtype=np.intp)
    raw_handle = _regular_file_descriptor(structure.path)
    if _descriptor_fingerprint(raw_handle) != structure.file_identity:
        raw_handle.close()
        raise Gate1SafeError("GCTX_CHANGED_AFTER_INSPECTION")
    try:
        with raw_handle:
            with h5py.File(raw_handle, "r") as handle:
                if not isinstance(handle.get(MATRIX_PATH, getlink=True), h5py.HardLink):
                    raise Gate1SafeError("GCTX_MATRIX_LINK_CHANGED_AFTER_INSPECTION")
                matrix = handle[MATRIX_PATH]
                if not isinstance(matrix, h5py.Dataset) or matrix.is_virtual or matrix.external:
                    raise Gate1SafeError("GCTX_MATRIX_STORAGE_CHANGED_AFTER_INSPECTION")
                if matrix.shape != structure.physical_matrix_shape:
                    raise Gate1SafeError("GCTX_MATRIX_CHANGED_AFTER_INSPECTION")
                for start in range(0, len(positioned), chunk_size):
                    for signature_position, output_index in positioned[start : start + chunk_size]:
                        if structure.orientation == "GENES_ON_ROWS":
                            vector = np.asarray(matrix[signature_position, feature_positions], dtype=np.float64)
                        elif structure.orientation == "GENES_ON_COLUMNS":
                            vector = np.asarray(matrix[feature_positions, signature_position], dtype=np.float64)
                        else:
                            raise Gate1SafeError("GCTX_ORIENTATION_INVALID")
                        if vector.shape != (feature_count,):
                            raise Gate1SafeError("GCTX_VECTOR_SHAPE_INVALID")
                        if not np.isfinite(vector).all():
                            raise Gate1SafeError("GCTX_SELECTED_VALUE_NONFINITE")
                        output[output_index, desired_indices] = vector
            if _descriptor_fingerprint(raw_handle) != structure.file_identity:
                raise Gate1SafeError("GCTX_CHANGED_DURING_SUBMATRIX_READ")
        _assert_file_path_identity(
            structure.path,
            structure.file_identity,
            "GCTX_PATH_CHANGED_DURING_SUBMATRIX_READ",
        )
    except Gate1SafeError:
        raise
    except Exception:
        raise Gate1SafeError("GCTX_SUBMATRIX_READ_FAILED") from None
    return output


def _scan_landmark_submatrix_finiteness(
    structure: GctxStructure,
    requested_signature_ids: Sequence[str],
) -> tuple[int, int, int]:
    """Read values privately and return counts only, never a numeric array."""

    if not isinstance(requested_signature_ids, Sequence) or isinstance(
        requested_signature_ids, (str, bytes)
    ):
        raise Gate1SafeError("GCTX_SIGNATURE_REQUEST_INVALID")
    requested = tuple(requested_signature_ids)
    if not requested or not all(
        type(identifier) is str and identifier for identifier in requested
    ):
        raise Gate1SafeError("GCTX_SIGNATURE_REQUEST_INVALID")
    if len(requested) != len(set(requested)):
        raise Gate1SafeError("GCTX_SIGNATURE_REQUEST_DUPLICATE")
    try:
        positions = sorted(structure.signature_positions[item] for item in requested)
    except KeyError:
        raise Gate1SafeError("GCTX_SIGNATURE_REQUEST_MISSING") from None
    feature_positions = list(structure.landmark_positions_sorted)
    feature_count = len(feature_positions)
    finite_signatures = 0
    nonfinite_values = 0
    raw_handle = _regular_file_descriptor(structure.path)
    if _descriptor_fingerprint(raw_handle) != structure.file_identity:
        raw_handle.close()
        raise Gate1SafeError("GCTX_CHANGED_AFTER_INSPECTION")
    try:
        with raw_handle:
            with h5py.File(raw_handle, "r") as handle:
                if not isinstance(handle.get(MATRIX_PATH, getlink=True), h5py.HardLink):
                    raise Gate1SafeError("GCTX_MATRIX_LINK_CHANGED_AFTER_INSPECTION")
                matrix = handle[MATRIX_PATH]
                if (
                    not isinstance(matrix, h5py.Dataset)
                    or matrix.is_virtual
                    or matrix.external
                    or matrix.shape != structure.physical_matrix_shape
                ):
                    raise Gate1SafeError("GCTX_MATRIX_STORAGE_CHANGED_AFTER_INSPECTION")
                for signature_position in positions:
                    if structure.orientation == "GENES_ON_ROWS":
                        vector = np.asarray(
                            matrix[signature_position, feature_positions],
                            dtype=np.float64,
                        )
                    elif structure.orientation == "GENES_ON_COLUMNS":
                        vector = np.asarray(
                            matrix[feature_positions, signature_position],
                            dtype=np.float64,
                        )
                    else:
                        raise Gate1SafeError("GCTX_ORIENTATION_INVALID")
                    if vector.shape != (feature_count,):
                        raise Gate1SafeError("GCTX_VECTOR_SHAPE_INVALID")
                    finite_mask = np.isfinite(vector)
                    missing = int(vector.size - np.count_nonzero(finite_mask))
                    nonfinite_values += missing
                    if missing == 0:
                        finite_signatures += 1
            if _descriptor_fingerprint(raw_handle) != structure.file_identity:
                raise Gate1SafeError("GCTX_CHANGED_DURING_SUBMATRIX_READ")
        _assert_file_path_identity(
            structure.path,
            structure.file_identity,
            "GCTX_PATH_CHANGED_DURING_SUBMATRIX_READ",
        )
    except Gate1SafeError:
        raise
    except Exception:
        raise Gate1SafeError("GCTX_SUBMATRIX_READ_FAILED") from None
    return len(requested), finite_signatures, nonfinite_values


def _read_required_xz_landmark_matrix_for_test(
    structure: GctxStructure,
    plan: RetainedFramePlanBinding,
    *,
    chunk_size: int = 128,
) -> np.ndarray:
    """Private synthetic seam exercising the same all-required read."""
    if plan.provenance != "SYNTHETIC_TEST_ONLY":
        raise Gate1SafeError("SYNTHETIC_RETAINED_FRAME_PLAN_REQUIRED")
    if structure.provenance == "SYNTHETIC_TEST_ONLY":
        if (
            structure.data_contract_sha256 != plan.data_contract_sha256
            or structure.source_manifest_sha256 != plan.source_manifest_sha256
        ):
            raise Gate1SafeError("RETAINED_FRAME_SOURCE_BINDING_MISMATCH")
    elif structure.provenance != "SYNTHETIC_TEST_UNBOUND":
        raise Gate1SafeError("SYNTHETIC_GCTX_STRUCTURE_REQUIRED")
    required = plan.required_x_signature_ids + plan.required_z_signature_ids
    if len(required) != len(set(required)):
        raise Gate1SafeError("RETAINED_FRAME_SIGNATURE_DUPLICATE")
    return _read_landmark_submatrix(structure, required, chunk_size=chunk_size)


def _read_landmark_submatrix_for_test(
    structure: GctxStructure,
    requested_signature_ids: Sequence[str],
    *,
    chunk_size: int = 128,
) -> np.ndarray:
    """Private arbitrary-subset seam for low-level orientation tests only."""
    if structure.provenance not in {"SYNTHETIC_TEST_ONLY", "SYNTHETIC_TEST_UNBOUND"}:
        raise Gate1SafeError("SYNTHETIC_GCTX_STRUCTURE_REQUIRED")
    return _read_landmark_submatrix(
        structure,
        requested_signature_ids,
        chunk_size=chunk_size,
    )
