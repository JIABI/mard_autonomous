"""Strict binding and streaming verification for the six frozen Gate 1 sources."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, BinaryIO, Mapping


OFFICIAL_DATA_CONTRACT_BASENAME = "OFFICIAL_PAYLOAD_LOCK.json"
OFFICIAL_DATA_CONTRACT_PARENT = "DATA_CONTRACT"
OFFICIAL_DATA_CONTRACT_SHA256 = (
    "c345a8f2866b2121be3187df05d160838b80b111039d90cfb6482a6dc63d1c0f"
)
OFFICIAL_DATA_CONTRACT_PROTOCOL = "LINCS_LJP_GATE1_XZ_REPRESENTATION_V1_20260818"

ROLE_MATRIX = "LEVEL5_MATRIX"
ROLE_GENE = "GENE_ANNOTATION"
ROLE_SIG = "SIGNATURE_METADATA"
ROLE_PERT = "PERTURBAGEN_METADATA"
ROLE_CELL = "CELL_METADATA"
ROLE_GR = "GR_DATA2"
EXPECTED_ROLES = (ROLE_MATRIX, ROLE_GENE, ROLE_SIG, ROLE_PERT, ROLE_CELL, ROLE_GR)

_READ_CHUNK_BYTES = 8 * 1024 * 1024
_OFFICIAL_CONTRACT_SEAL = object()
_SYNTHETIC_CONTRACT_SEAL = object()
_VERIFIED_SOURCE_SEAL = object()


def _absolute_lexical_path(path: Path) -> Path:
    """Return an absolute path without following any component."""
    try:
        return Path(os.path.abspath(os.fspath(path)))
    except (OSError, TypeError, ValueError):
        raise Gate1SafeError("PATH_INVALID") from None


def _directory_open_flags() -> int:
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise Gate1SafeError("PATH_NOFOLLOW_UNAVAILABLE")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    return flags


def _file_open_flags() -> int:
    if not hasattr(os, "O_NOFOLLOW"):
        raise Gate1SafeError("PATH_NOFOLLOW_UNAVAILABLE")
    flags = os.O_RDONLY | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    return flags


def _open_directory_no_symlink_chain(path: Path, code: str) -> tuple[Path, int]:
    """Open every directory component with openat/O_NOFOLLOW.

    The returned descriptor anchors later operations to the directory that was
    actually checked. Callers must close it and, for long operations, re-open
    the lexical path afterwards to detect a path replacement.
    """
    absolute = _absolute_lexical_path(path)
    flags = _directory_open_flags()
    try:
        current_fd = os.open(os.sep, flags)
    except OSError:
        raise Gate1SafeError(code) from None
    try:
        for component in absolute.parts[1:]:
            if component in {"", ".", ".."}:
                raise Gate1SafeError(code)
            try:
                next_fd = os.open(component, flags, dir_fd=current_fd)
            except OSError:
                raise Gate1SafeError(code) from None
            os.close(current_fd)
            current_fd = next_fd
        metadata = os.fstat(current_fd)
        if not stat.S_ISDIR(metadata.st_mode):
            raise Gate1SafeError(code)
        return absolute, current_fd
    except Exception:
        try:
            os.close(current_fd)
        except OSError:
            pass
        raise


def _assert_owned_not_shared_writable(metadata: os.stat_result, code: str) -> None:
    """Require custodian ownership and reject shared writers.

    Owner-write is permitted because supplied payloads commonly arrive 0600 or
    0644; every consumer still opens read-only and binds hash plus descriptor
    identity before and after use.
    """
    if metadata.st_uid != os.geteuid() or metadata.st_mode & 0o022:
        raise Gate1SafeError(code)


def _assert_directory_path_identity(
    path: Path,
    expected_identity: tuple[int, int],
    code: str,
) -> None:
    _, descriptor = _open_directory_no_symlink_chain(path, code)
    try:
        metadata = os.fstat(descriptor)
        if (metadata.st_dev, metadata.st_ino) != expected_identity:
            raise Gate1SafeError(code)
    finally:
        os.close(descriptor)


def _regular_file_descriptor_at(
    parent_fd: int,
    basename: str,
    open_code: str,
    invalid_code: str,
) -> BinaryIO:
    if Path(basename).name != basename or basename in {"", ".", ".."}:
        raise Gate1SafeError(invalid_code)
    try:
        entry_metadata = os.stat(basename, dir_fd=parent_fd, follow_symlinks=False)
    except OSError:
        raise Gate1SafeError(open_code) from None
    if stat.S_ISLNK(entry_metadata.st_mode) or not stat.S_ISREG(entry_metadata.st_mode):
        raise Gate1SafeError(invalid_code)
    try:
        descriptor = os.open(basename, _file_open_flags(), dir_fd=parent_fd)
    except OSError:
        raise Gate1SafeError(open_code) from None
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise Gate1SafeError(invalid_code)
        return os.fdopen(descriptor, "rb", closefd=True)
    except Gate1SafeError:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise Gate1SafeError(invalid_code) from None


class Gate1SafeError(ValueError):
    """Fail-closed error containing an enum-like code and no private identifier."""

    def __init__(self, code: str):
        if (
            not isinstance(code, str)
            or not code
            or any(ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for ch in code)
        ):
            code = "INTERNAL_SAFE_ERROR"
        self.code = code
        super().__init__(code)


class Gate1SourceCheckError(Gate1SafeError):
    """A source-verification failure carrying only one allowlisted role.

    The role is a public contract label, never a filename or source value.  It
    lets the production backend project an honest per-source FAIL without
    revealing the private path and without guessing which source failed.
    """

    def __init__(self, code: str, role: str):
        if role not in EXPECTED_ROLES:
            raise Gate1SafeError("SOURCE_REVERIFY_ROLE_INVALID")
        self.role = role
        super().__init__(code)


class Gate1SourceUnavailableError(Gate1SafeError):
    """A source-availability HOLD carrying only one allowlisted role.

    This is deliberately distinct from :class:`Gate1SourceCheckError`: an
    unreadable expected file has not contradicted its frozen hash or role.  The
    backend may therefore report only the already-completed preceding checks
    and leave this role and every later role unassessed.
    """

    def __init__(self, code: str, role: str):
        if role not in EXPECTED_ROLES:
            raise Gate1SafeError("SOURCE_REVERIFY_ROLE_INVALID")
        self.role = role
        super().__init__(code)


_STABLE_SOURCE_CONTRADICTION_CODES = frozenset(
    {
        "SOURCE_FILE_LINK_COUNT_INVALID",
        "SOURCE_FILE_NOT_REGULAR",
        "SOURCE_FILE_PERMISSIONS_INVALID",
        "SOURCE_HASH_OR_SIZE_MISMATCH",
    }
)
_SOURCE_AVAILABILITY_CODES = frozenset({"SOURCE_FILE_UNREADABLE"})


def _strict_json_loads(raw: bytes) -> dict[str, Any]:
    def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise Gate1SafeError("DATA_CONTRACT_DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    try:
        decoded = raw.decode("utf-8")
        value = json.loads(decoded, object_pairs_hook=no_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise Gate1SafeError("DATA_CONTRACT_INVALID_JSON") from None
    if not isinstance(value, dict):
        raise Gate1SafeError("DATA_CONTRACT_ROOT_NOT_OBJECT")
    return value


def _regular_file_descriptor(path: Path) -> BinaryIO:
    absolute = _absolute_lexical_path(path)
    parent_path, parent_fd = _open_directory_no_symlink_chain(
        absolute.parent,
        "SOURCE_PATH_ANCESTRY_INVALID",
    )
    try:
        if parent_path != absolute.parent:
            raise Gate1SafeError("SOURCE_PATH_ANCESTRY_INVALID")
        return _regular_file_descriptor_at(
            parent_fd,
            absolute.name,
            "SOURCE_FILE_OPEN_FAILED",
            "SOURCE_NOT_REGULAR_FILE",
        )
    finally:
        os.close(parent_fd)


def _assert_file_path_identity(
    path: Path,
    expected_fingerprint: tuple[int, int, int, int, int],
    code: str,
) -> None:
    absolute = _absolute_lexical_path(path)
    _, parent_fd = _open_directory_no_symlink_chain(absolute.parent, code)
    try:
        with _regular_file_descriptor_at(
            parent_fd, absolute.name, code, code
        ) as handle:
            if _descriptor_fingerprint(handle) != expected_fingerprint:
                raise Gate1SafeError(code)
    finally:
        os.close(parent_fd)


def _read_small_bound_file(path: Path, maximum_bytes: int = 2 * 1024 * 1024) -> bytes:
    absolute = _absolute_lexical_path(path)
    try:
        with _regular_file_descriptor(absolute) as handle:
            metadata = os.fstat(handle.fileno())
            _assert_owned_not_shared_writable(
                metadata, "DATA_CONTRACT_PERMISSIONS_INVALID"
            )
            fingerprint = _descriptor_fingerprint(handle)
            raw = handle.read(maximum_bytes + 1)
    except Gate1SafeError:
        raise
    except OSError:
        raise Gate1SafeError("DATA_CONTRACT_READ_FAILED") from None
    _assert_file_path_identity(absolute, fingerprint, "DATA_CONTRACT_PATH_CHANGED")
    if len(raw) > maximum_bytes:
        raise Gate1SafeError("DATA_CONTRACT_TOO_LARGE")
    return raw


def _descriptor_fingerprint(handle: BinaryIO) -> tuple[int, int, int, int, int]:
    try:
        metadata = os.fstat(handle.fileno())
    except OSError:
        raise Gate1SafeError("SOURCE_DESCRIPTOR_STAT_FAILED") from None
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _verify_open_source(
    handle: BinaryIO,
    spec: "SourceSpec",
    mismatch_code: str,
) -> tuple[int, int, int, int, int]:
    """Verify then rewind the same descriptor that the caller will consume."""
    before = _descriptor_fingerprint(handle)
    try:
        hashers = {algorithm: hashlib.new(algorithm) for algorithm in spec.hashes}
    except ValueError:
        raise Gate1SafeError("HASH_ALGORITHM_UNAVAILABLE") from None
    total = 0
    try:
        while True:
            block = handle.read(_READ_CHUNK_BYTES)
            if not block:
                break
            total += len(block)
            for hasher in hashers.values():
                hasher.update(block)
    except OSError:
        raise Gate1SafeError("SOURCE_HASH_READ_FAILED") from None
    after = _descriptor_fingerprint(handle)
    if before != after:
        raise Gate1SafeError("SOURCE_CHANGED_DURING_VERIFICATION")
    actual = {algorithm: hasher.hexdigest() for algorithm, hasher in hashers.items()}
    if spec.byte_size is not None and total != spec.byte_size:
        raise Gate1SafeError(mismatch_code)
    if actual != dict(spec.hashes):
        raise Gate1SafeError(mismatch_code)
    try:
        handle.seek(0)
    except OSError:
        raise Gate1SafeError("SOURCE_REWIND_FAILED") from None
    return before


def _assert_open_source_unchanged(
    handle: BinaryIO,
    fingerprint: tuple[int, int, int, int, int],
) -> None:
    if _descriptor_fingerprint(handle) != fingerprint:
        raise Gate1SafeError("SOURCE_CHANGED_DURING_CONSUMPTION")


def _require_text(value: Any, code: str) -> str:
    if type(value) is not str or not value:
        raise Gate1SafeError(code)
    return value


def _require_positive_int_or_none(value: Any, code: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value <= 0:
        raise Gate1SafeError(code)
    return value


def _require_hex(value: Any, length: int, code: str) -> str:
    text = _require_text(value, code)
    if len(text) != length or any(ch not in "0123456789abcdef" for ch in text):
        raise Gate1SafeError(code)
    return text


@dataclass(frozen=True)
class SourceSpec:
    role: str
    basename: str
    byte_size: int | None
    hashes: Mapping[str, str] = field(repr=False)

    def __post_init__(self) -> None:
        if self.role not in EXPECTED_ROLES:
            raise Gate1SafeError("DATA_CONTRACT_ROLE_INVALID")
        if Path(self.basename).name != self.basename or self.basename in {".", ".."}:
            raise Gate1SafeError("DATA_CONTRACT_BASENAME_INVALID")
        if not self.hashes:
            raise Gate1SafeError("DATA_CONTRACT_HASH_MISSING")
        if self.byte_size is not None and (
            type(self.byte_size) is not int or self.byte_size <= 0
        ):
            raise Gate1SafeError("DATA_CONTRACT_SOURCE_SIZE_INVALID")
        copied = dict(self.hashes)
        if set(copied) - {"sha256", "sha512"}:
            raise Gate1SafeError("DATA_CONTRACT_HASH_ALGORITHM_INVALID")
        for algorithm, digest in copied.items():
            expected_length = 64 if algorithm == "sha256" else 128
            _require_hex(digest, expected_length, "DATA_CONTRACT_HASH_INVALID")
        object.__setattr__(self, "hashes", MappingProxyType(copied))


@dataclass(frozen=True)
class BoundSourceContract:
    protocol_id: str
    specs_by_role: Mapping[str, SourceSpec] = field(repr=False)
    expected_feature_count: int
    l1000_fields: tuple[str, ...]
    contract_sha256: str
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._seal not in {_OFFICIAL_CONTRACT_SEAL, _SYNTHETIC_CONTRACT_SEAL}:
            raise Gate1SafeError("DATA_CONTRACT_TOKEN_INVALID")
        if set(self.specs_by_role) != set(EXPECTED_ROLES):
            raise Gate1SafeError("DATA_CONTRACT_EXACT_SIX_REQUIRED")
        if any(key != spec.role for key, spec in self.specs_by_role.items()):
            raise Gate1SafeError("DATA_CONTRACT_ROLE_KEY_MISMATCH")
        names = [spec.basename for spec in self.specs_by_role.values()]
        if len(names) != len(set(names)):
            raise Gate1SafeError("DATA_CONTRACT_DUPLICATE_BASENAME")
        _require_hex(self.contract_sha256, 64, "DATA_CONTRACT_BOUND_HASH_INVALID")
        if (
            type(self.expected_feature_count) is not int
            or self.expected_feature_count != 978
        ):
            raise Gate1SafeError("DATA_CONTRACT_FEATURE_COUNT_INVALID")
        if (
            type(self.l1000_fields) is not tuple
            or len(self.l1000_fields) != 8
            or len(set(self.l1000_fields)) != 8
            or not all(type(item) is str and item for item in self.l1000_fields)
        ):
            raise Gate1SafeError("DATA_CONTRACT_L1000_FIELDS_INVALID")
        object.__setattr__(
            self, "specs_by_role", MappingProxyType(dict(self.specs_by_role))
        )

    @property
    def is_official(self) -> bool:
        return self._seal is _OFFICIAL_CONTRACT_SEAL


@dataclass(frozen=True)
class VerifiedSourceSet:
    contract: BoundSourceContract = field(repr=False)
    source_paths_by_role: Mapping[str, Path] = field(repr=False)
    source_file_identities_by_role: Mapping[str, tuple[int, int, int, int, int]] = (
        field(repr=False)
    )
    source_directory: Path = field(repr=False)
    source_directory_identity: tuple[int, int] = field(repr=False)
    private_manifest_sha256: str
    provenance: str
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._seal is not _VERIFIED_SOURCE_SEAL:
            raise Gate1SafeError("VERIFIED_SOURCE_TOKEN_INVALID")
        if set(self.source_paths_by_role) != set(EXPECTED_ROLES):
            raise Gate1SafeError("VERIFIED_SOURCE_ROLE_SET_INVALID")
        _require_hex(
            self.private_manifest_sha256, 64, "VERIFIED_SOURCE_MANIFEST_HASH_INVALID"
        )
        if self.provenance not in {"OFFICIAL", "SYNTHETIC_TEST_ONLY"}:
            raise Gate1SafeError("VERIFIED_SOURCE_PROVENANCE_INVALID")
        if (self.provenance == "OFFICIAL") != self.contract.is_official:
            raise Gate1SafeError("VERIFIED_SOURCE_PROVENANCE_MISMATCH")
        paths = {role: Path(path) for role, path in self.source_paths_by_role.items()}
        identities = dict(self.source_file_identities_by_role)
        if set(identities) != set(EXPECTED_ROLES):
            raise Gate1SafeError("VERIFIED_SOURCE_FILE_IDENTITY_SET_INVALID")
        if (
            type(self.source_directory_identity) is not tuple
            or len(self.source_directory_identity) != 2
            or not all(type(item) is int for item in self.source_directory_identity)
        ):
            raise Gate1SafeError("VERIFIED_SOURCE_DIRECTORY_IDENTITY_INVALID")
        if not self.source_directory.is_absolute():
            raise Gate1SafeError("VERIFIED_SOURCE_DIRECTORY_PATH_INVALID")
        for role, path in paths.items():
            if path.name != self.contract.specs_by_role[role].basename:
                raise Gate1SafeError("VERIFIED_SOURCE_PATH_MISMATCH")
            if path.parent != self.source_directory:
                raise Gate1SafeError("VERIFIED_SOURCE_DIRECTORY_MISMATCH")
            identity = identities[role]
            if (
                type(identity) is not tuple
                or len(identity) != 5
                or not all(type(item) is int for item in identity)
            ):
                raise Gate1SafeError("VERIFIED_SOURCE_FILE_IDENTITY_INVALID")
        object.__setattr__(self, "source_paths_by_role", MappingProxyType(paths))
        object.__setattr__(
            self, "source_file_identities_by_role", MappingProxyType(identities)
        )

    def path_for_role(self, role: str) -> Path:
        try:
            return self.source_paths_by_role[role]
        except KeyError:
            raise Gate1SafeError("SOURCE_ROLE_NOT_VERIFIED") from None

    def private_internal_summary(self) -> dict[str, Any]:
        """Private runner metadata; this is not an outbox schema."""
        return {
            "all_sources_pass": True,
            "gr_access": {
                "endpoint_indexing": False,
                "whole_file_hash_access": True,
            },
            "private_manifest_sha256": self.private_manifest_sha256,
            "source_status_by_role": {role: "PASS" for role in sorted(EXPECTED_ROLES)},
        }


def _parse_source_contract(
    lock: dict[str, Any],
    contract_sha256: str,
    contract_seal: object,
) -> BoundSourceContract:
    if lock.get("schema_version") != "1.0":
        raise Gate1SafeError("DATA_CONTRACT_SCHEMA_MISMATCH")
    protocol_id = _require_text(
        lock.get("protocol_id"), "DATA_CONTRACT_PROTOCOL_INVALID"
    )

    try:
        matrix = lock["matrix"]
        gene = lock["gene_annotation"]
        gate0_sources = lock["gate0_join_sources"]
        gr = lock["gr_outcome"]
        feature = lock["feature_contract"]
        join = lock["join_contract"]
    except KeyError:
        raise Gate1SafeError("DATA_CONTRACT_REQUIRED_FIELD_MISSING") from None
    if not all(isinstance(obj, dict) for obj in (matrix, gene, gr, feature, join)):
        raise Gate1SafeError("DATA_CONTRACT_REQUIRED_OBJECT_INVALID")
    if not isinstance(gate0_sources, list) or len(gate0_sources) != 3:
        raise Gate1SafeError("DATA_CONTRACT_GATE0_SOURCE_COUNT_INVALID")

    specs: dict[str, SourceSpec] = {}
    specs[ROLE_MATRIX] = SourceSpec(
        role=ROLE_MATRIX,
        basename=_require_text(matrix.get("filename"), "MATRIX_BASENAME_INVALID"),
        byte_size=None,
        hashes={
            "sha512": _require_hex(matrix.get("sha512"), 128, "MATRIX_SHA512_INVALID")
        },
    )
    specs[ROLE_GENE] = SourceSpec(
        role=ROLE_GENE,
        basename=_require_text(gene.get("filename"), "GENE_BASENAME_INVALID"),
        byte_size=None,
        hashes={"sha512": _require_hex(gene.get("sha512"), 128, "GENE_SHA512_INVALID")},
    )

    expected_gate_roles = {ROLE_SIG, ROLE_PERT, ROLE_CELL}
    seen_gate_roles: set[str] = set()
    for row in gate0_sources:
        if not isinstance(row, dict):
            raise Gate1SafeError("DATA_CONTRACT_GATE0_SOURCE_INVALID")
        role = _require_text(row.get("role"), "DATA_CONTRACT_GATE0_ROLE_INVALID")
        if role not in expected_gate_roles or role in seen_gate_roles:
            raise Gate1SafeError("DATA_CONTRACT_GATE0_ROLE_INVALID")
        seen_gate_roles.add(role)
        specs[role] = SourceSpec(
            role=role,
            basename=_require_text(
                row.get("filename"), "DATA_CONTRACT_GATE0_BASENAME_INVALID"
            ),
            byte_size=_require_positive_int_or_none(
                row.get("byte_size"), "DATA_CONTRACT_GATE0_SIZE_INVALID"
            ),
            hashes={
                "sha256": _require_hex(
                    row.get("sha256"), 64, "DATA_CONTRACT_GATE0_SHA256_INVALID"
                ),
                "sha512": _require_hex(
                    row.get("sha512"), 128, "DATA_CONTRACT_GATE0_SHA512_INVALID"
                ),
            },
        )
    if seen_gate_roles != expected_gate_roles:
        raise Gate1SafeError("DATA_CONTRACT_GATE0_ROLE_INVALID")

    specs[ROLE_GR] = SourceSpec(
        role=ROLE_GR,
        basename=_require_text(gr.get("filename"), "GR_BASENAME_INVALID"),
        byte_size=_require_positive_int_or_none(gr.get("byte_size"), "GR_SIZE_INVALID"),
        hashes={"sha256": _require_hex(gr.get("sha256"), 64, "GR_SHA256_INVALID")},
    )

    feature_count = feature.get("feature_count")
    if type(feature_count) is not int or feature_count != 978:
        raise Gate1SafeError("DATA_CONTRACT_FEATURE_COUNT_INVALID")
    fields = join.get("l1000_fields")
    if (
        not isinstance(fields, list)
        or len(fields) != 8
        or not all(type(item) is str and item for item in fields)
    ):
        raise Gate1SafeError("DATA_CONTRACT_L1000_FIELDS_INVALID")
    if len(set(fields)) != len(fields):
        raise Gate1SafeError("DATA_CONTRACT_L1000_FIELDS_INVALID")
    return BoundSourceContract(
        protocol_id=protocol_id,
        specs_by_role=specs,
        expected_feature_count=feature_count,
        l1000_fields=tuple(fields),
        contract_sha256=contract_sha256,
        _seal=contract_seal,
    )


def _load_bound_source_contract(
    path: Path,
    expected_sha256: str,
    *,
    require_official_relative_name: bool,
) -> BoundSourceContract:
    if require_official_relative_name:
        if (
            path.name != OFFICIAL_DATA_CONTRACT_BASENAME
            or path.parent.name != OFFICIAL_DATA_CONTRACT_PARENT
        ):
            raise Gate1SafeError("DATA_CONTRACT_BOUND_PATH_MISMATCH")
        if expected_sha256 != OFFICIAL_DATA_CONTRACT_SHA256:
            raise Gate1SafeError("DATA_CONTRACT_BOUND_HASH_MISMATCH")
    raw = _read_small_bound_file(path)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise Gate1SafeError("DATA_CONTRACT_HASH_MISMATCH")
    seal = (
        _OFFICIAL_CONTRACT_SEAL
        if require_official_relative_name
        else _SYNTHETIC_CONTRACT_SEAL
    )
    return _parse_source_contract(_strict_json_loads(raw), expected_sha256, seal)


def load_official_source_contract(path: Path) -> BoundSourceContract:
    """Load the exact frozen data contract by basename, parent directory and digest."""
    contract = _load_bound_source_contract(
        path,
        OFFICIAL_DATA_CONTRACT_SHA256,
        require_official_relative_name=True,
    )
    if contract.protocol_id != OFFICIAL_DATA_CONTRACT_PROTOCOL:
        raise Gate1SafeError("DATA_CONTRACT_PROTOCOL_MISMATCH")
    return contract


def _private_manifest_digest(rows: list[dict[str, Any]], contract_sha256: str) -> str:
    canonical = json.dumps(
        {
            "contract_sha256": contract_sha256,
            "sources": sorted(rows, key=lambda row: row["basename"].encode("utf-8")),
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _verify_source_directory(
    source_directory: Path,
    contract: BoundSourceContract,
    provenance: str,
) -> VerifiedSourceSet:
    source_directory, directory_fd = _open_directory_no_symlink_chain(
        source_directory,
        "SOURCE_DIRECTORY_NOT_PRIVATE_DIRECTORY",
    )
    try:
        directory_metadata = os.fstat(directory_fd)
        _assert_owned_not_shared_writable(
            directory_metadata,
            "SOURCE_DIRECTORY_PERMISSIONS_INVALID",
        )
        directory_identity = (directory_metadata.st_dev, directory_metadata.st_ino)
        try:
            names = os.listdir(directory_fd)
        except OSError:
            raise Gate1SafeError("SOURCE_DIRECTORY_UNREADABLE") from None
        expected_names = {spec.basename for spec in contract.specs_by_role.values()}
        observed_names = set(names)
        if observed_names != expected_names:
            if observed_names < expected_names:
                raise Gate1SafeError("SOURCE_SET_INCOMPLETE")
            raise Gate1SafeError("SOURCE_SET_CONTRADICTION")

        paths: dict[str, Path] = {}
        identities: dict[str, tuple[int, int, int, int, int]] = {}
        manifest_rows: list[dict[str, Any]] = []
        for role in EXPECTED_ROLES:
            spec = contract.specs_by_role[role]
            try:
                with _regular_file_descriptor_at(
                    directory_fd,
                    spec.basename,
                    "SOURCE_FILE_UNREADABLE",
                    "SOURCE_FILE_NOT_REGULAR",
                ) as handle:
                    metadata = os.fstat(handle.fileno())
                    _assert_owned_not_shared_writable(
                        metadata, "SOURCE_FILE_PERMISSIONS_INVALID"
                    )
                    if metadata.st_nlink != 1:
                        raise Gate1SafeError("SOURCE_FILE_LINK_COUNT_INVALID")
                    fingerprint = _verify_open_source(
                        handle, spec, "SOURCE_HASH_OR_SIZE_MISMATCH"
                    )
            except Gate1SafeError as exc:
                # Only the first, stable per-role verification pass is
                # projectable.  Later re-verification/mutation failures remain
                # generic fail-closed events below.
                if exc.code in _SOURCE_AVAILABILITY_CODES:
                    raise Gate1SourceUnavailableError(exc.code, role) from None
                if exc.code in _STABLE_SOURCE_CONTRADICTION_CODES:
                    raise Gate1SourceCheckError(exc.code, role) from None
                raise
            paths[role] = source_directory / spec.basename
            identities[role] = fingerprint
            manifest_rows.append(
                {
                    "basename": spec.basename,
                    "byte_size": fingerprint[2],
                    "hashes": dict(spec.hashes),
                    "role": role,
                }
            )

        try:
            final_metadata = os.fstat(directory_fd)
            final_names = os.listdir(directory_fd)
        except OSError:
            raise Gate1SafeError(
                "SOURCE_DIRECTORY_CHANGED_DURING_VERIFICATION"
            ) from None
        if (
            (final_metadata.st_dev, final_metadata.st_ino) != directory_identity
            or len(final_names) != 6
            or set(final_names) != expected_names
        ):
            raise Gate1SafeError("SOURCE_DIRECTORY_CHANGED_DURING_VERIFICATION")
        for role in EXPECTED_ROLES:
            spec = contract.specs_by_role[role]
            with _regular_file_descriptor_at(
                directory_fd,
                spec.basename,
                "SOURCE_FILE_CHANGED_DURING_VERIFICATION",
                "SOURCE_FILE_CHANGED_DURING_VERIFICATION",
            ) as handle:
                metadata = os.fstat(handle.fileno())
                _assert_owned_not_shared_writable(
                    metadata, "SOURCE_FILE_PERMISSIONS_INVALID"
                )
                if (
                    metadata.st_nlink != 1
                    or _descriptor_fingerprint(handle) != identities[role]
                ):
                    raise Gate1SafeError("SOURCE_FILE_CHANGED_DURING_VERIFICATION")
        _assert_directory_path_identity(
            source_directory,
            directory_identity,
            "SOURCE_DIRECTORY_CHANGED_DURING_VERIFICATION",
        )
    finally:
        os.close(directory_fd)

    return VerifiedSourceSet(
        contract=contract,
        source_paths_by_role=paths,
        source_file_identities_by_role=identities,
        source_directory=source_directory,
        source_directory_identity=directory_identity,
        private_manifest_sha256=_private_manifest_digest(
            manifest_rows, contract.contract_sha256
        ),
        provenance=provenance,
        _seal=_VERIFIED_SOURCE_SEAL,
    )


def _assert_current_source_set(
    verified: VerifiedSourceSet,
    *,
    roles_reverified_elsewhere: frozenset[str] = frozenset(),
) -> None:
    if not roles_reverified_elsewhere.issubset(EXPECTED_ROLES):
        raise Gate1SafeError("SOURCE_REVERIFY_ROLE_INVALID")
    _, directory_fd = _open_directory_no_symlink_chain(
        verified.source_directory,
        "SOURCE_DIRECTORY_REVERIFY_FAILED",
    )
    try:
        directory_metadata = os.fstat(directory_fd)
        _assert_owned_not_shared_writable(
            directory_metadata,
            "SOURCE_DIRECTORY_PERMISSIONS_INVALID",
        )
        if (
            directory_metadata.st_dev,
            directory_metadata.st_ino,
        ) != verified.source_directory_identity:
            raise Gate1SafeError("SOURCE_DIRECTORY_CHANGED_AFTER_VERIFICATION")
        expected_names = {
            spec.basename for spec in verified.contract.specs_by_role.values()
        }
        try:
            names = os.listdir(directory_fd)
        except OSError:
            raise Gate1SafeError("SOURCE_DIRECTORY_REVERIFY_FAILED") from None
        if len(names) != 6 or set(names) != expected_names:
            raise Gate1SafeError("SOURCE_SET_CHANGED_AFTER_VERIFICATION")
        for role in EXPECTED_ROLES:
            spec = verified.contract.specs_by_role[role]
            with _regular_file_descriptor_at(
                directory_fd,
                spec.basename,
                "SOURCE_FILE_UNREADABLE",
                "SOURCE_FILE_NOT_REGULAR",
            ) as handle:
                metadata = os.fstat(handle.fileno())
                _assert_owned_not_shared_writable(
                    metadata, "SOURCE_FILE_PERMISSIONS_INVALID"
                )
                if metadata.st_nlink != 1:
                    raise Gate1SafeError("SOURCE_FILE_LINK_COUNT_INVALID")
                if role in roles_reverified_elsewhere:
                    fingerprint = _descriptor_fingerprint(handle)
                else:
                    fingerprint = _verify_open_source(
                        handle,
                        spec,
                        "SOURCE_CHANGED_AFTER_VERIFICATION",
                    )
                if fingerprint != verified.source_file_identities_by_role[role]:
                    raise Gate1SafeError("SOURCE_CHANGED_AFTER_VERIFICATION")
        try:
            final_names = os.listdir(directory_fd)
        except OSError:
            raise Gate1SafeError("SOURCE_DIRECTORY_CHANGED_DURING_REVERIFY") from None
        if len(final_names) != 6 or set(final_names) != expected_names:
            raise Gate1SafeError("SOURCE_DIRECTORY_CHANGED_DURING_REVERIFY")
        _assert_directory_path_identity(
            verified.source_directory,
            verified.source_directory_identity,
            "SOURCE_DIRECTORY_CHANGED_DURING_REVERIFY",
        )
    finally:
        os.close(directory_fd)


def _open_verified_source_descriptor(
    verified: VerifiedSourceSet, role: str
) -> BinaryIO:
    """Open one verified role through its bound directory descriptor."""
    if role not in EXPECTED_ROLES:
        raise Gate1SafeError("SOURCE_ROLE_NOT_VERIFIED")
    _, directory_fd = _open_directory_no_symlink_chain(
        verified.source_directory,
        "SOURCE_DIRECTORY_REVERIFY_FAILED",
    )
    try:
        directory_metadata = os.fstat(directory_fd)
        _assert_owned_not_shared_writable(
            directory_metadata,
            "SOURCE_DIRECTORY_PERMISSIONS_INVALID",
        )
        if (
            directory_metadata.st_dev,
            directory_metadata.st_ino,
        ) != verified.source_directory_identity:
            raise Gate1SafeError("SOURCE_DIRECTORY_CHANGED_AFTER_VERIFICATION")
        spec = verified.contract.specs_by_role[role]
        handle = _regular_file_descriptor_at(
            directory_fd,
            spec.basename,
            "SOURCE_FILE_UNREADABLE",
            "SOURCE_FILE_NOT_REGULAR",
        )
        try:
            metadata = os.fstat(handle.fileno())
            _assert_owned_not_shared_writable(
                metadata, "SOURCE_FILE_PERMISSIONS_INVALID"
            )
            if metadata.st_nlink != 1:
                raise Gate1SafeError("SOURCE_FILE_LINK_COUNT_INVALID")
            if (
                _descriptor_fingerprint(handle)
                != verified.source_file_identities_by_role[role]
            ):
                raise Gate1SafeError("SOURCE_CHANGED_AFTER_VERIFICATION")
            return handle
        except Exception:
            handle.close()
            raise
    finally:
        os.close(directory_fd)


def _assert_verified_source_role_current(
    verified: VerifiedSourceSet, role: str
) -> None:
    if role not in EXPECTED_ROLES:
        raise Gate1SafeError("SOURCE_ROLE_NOT_VERIFIED")
    _assert_current_source_set(
        verified,
        roles_reverified_elsewhere=frozenset(set(EXPECTED_ROLES) - {role}),
    )


def verify_exact_source_directory(
    source_directory: Path, contract: BoundSourceContract
) -> VerifiedSourceSet:
    """Verify the exact six official sources against the bound official contract."""
    if (
        not contract.is_official
        or contract.contract_sha256 != OFFICIAL_DATA_CONTRACT_SHA256
        or contract.protocol_id != OFFICIAL_DATA_CONTRACT_PROTOCOL
    ):
        raise Gate1SafeError("OFFICIAL_DATA_CONTRACT_REQUIRED")
    return _verify_source_directory(source_directory, contract, "OFFICIAL")


def _verify_synthetic_source_directory(
    source_directory: Path,
    contract: BoundSourceContract,
) -> VerifiedSourceSet:
    """Private test seam; production callers must use the official verifier."""
    if contract.is_official:
        raise Gate1SafeError("SYNTHETIC_DATA_CONTRACT_REQUIRED")
    return _verify_source_directory(source_directory, contract, "SYNTHETIC_TEST_ONLY")
