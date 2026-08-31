#!/usr/bin/env python3
"""Verify an extracted Gate 1 package against its internal static-file manifest.

This verifier is copied to ``EXECUTION/verify_package_freeze.py`` by the
external projector. The manifest excludes only itself. Full issuance/runtime
verification enforces the exact issuance allowlist, package authorization,
module-local fail-closed SIGN boundary, and complete pinned cross-contract and
runtime binding set. A separate numerical-preflight API directly validates
only the signed dependency closure and never walks the package tree or touches
the dynamic INPUTS, private-state, or OUTBOX roots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping

try:
    from .package_spec import (
        COMPLETE_CASE_EXCLUSION_CONTRACT_SHA256,
        DESIGN_HUMAN_ADDENDUM_SHA256,
        EXECUTION_CLARIFICATION_V2_SHA256,
        GOVERNANCE_EXECUTION_CLARIFICATION_SHA256,
        MANIFEST_ALGORITHM,
        MANIFEST_PROTOCOL_ID,
        MODEL_CONTRACT_SHA256,
        MODEL_MODULE_MANIFEST_SHA256,
        MODEL_SIGN_FILE_RELATIVES,
        NUMERICAL_PREFLIGHT_MODEL_SIGN_RELATIVES,
        NUMERICAL_PREFLIGHT_STATIC_RELATIVES,
        PACKAGE_ISSUANCE_RELATIVE,
        PACKAGE_MANIFEST_RELATIVE,
        PINNED_ARTIFACTS,
        PROJECTED_STATIC_FILES,
        REVISION_CHAIN_RELATIVE,
        RUNTIME_COMPONENT_RELATIVES,
        SAFE_RETURN_CONTRACT_SHA256,
        STATISTICS_NUMERIC_FREEZE_SHA256,
        V1_2_SAFE_RETURN_SHA256,
        IssuanceSpecError,
        canonical_json_bytes as issuance_canonical_json_bytes,
        make_revision_chain_document,
        validate_issuance_document,
    )
except ImportError:  # Direct script execution from EXECUTION/ or draft dir.
    # ``-I`` deliberately omits the script directory from ``sys.path``.  Add
    # only this verifier's resolved sibling directory so the frozen local
    # specification remains importable without enabling cwd, user site, or
    # global site-packages.
    _local_module_dir = Path(__file__).resolve(strict=True).parent
    sys.path.insert(0, str(_local_module_dir))
    from package_spec import (  # type: ignore[no-redef]
        COMPLETE_CASE_EXCLUSION_CONTRACT_SHA256,
        DESIGN_HUMAN_ADDENDUM_SHA256,
        EXECUTION_CLARIFICATION_V2_SHA256,
        GOVERNANCE_EXECUTION_CLARIFICATION_SHA256,
        MANIFEST_ALGORITHM,
        MANIFEST_PROTOCOL_ID,
        MODEL_CONTRACT_SHA256,
        MODEL_MODULE_MANIFEST_SHA256,
        MODEL_SIGN_FILE_RELATIVES,
        NUMERICAL_PREFLIGHT_MODEL_SIGN_RELATIVES,
        NUMERICAL_PREFLIGHT_STATIC_RELATIVES,
        PACKAGE_ISSUANCE_RELATIVE,
        PACKAGE_MANIFEST_RELATIVE,
        PINNED_ARTIFACTS,
        PROJECTED_STATIC_FILES,
        REVISION_CHAIN_RELATIVE,
        RUNTIME_COMPONENT_RELATIVES,
        SAFE_RETURN_CONTRACT_SHA256,
        STATISTICS_NUMERIC_FREEZE_SHA256,
        V1_2_SAFE_RETURN_SHA256,
        IssuanceSpecError,
        canonical_json_bytes as issuance_canonical_json_bytes,
        make_revision_chain_document,
        validate_issuance_document,
    )


MANIFEST_RELATIVE = PACKAGE_MANIFEST_RELATIVE
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_STATIC_FILE_BYTES = 64 * 1024 * 1024

_SHA256 = re.compile(r"[0-9a-f]{64}")
_WINDOWS_DRIVE = re.compile(r"[A-Za-z]:")
_FORBIDDEN_CACHE_PARTS = frozenset(
    {
        ".cache",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
    }
)
_FORBIDDEN_FILE_NAMES = frozenset({".ds_store"})
_FORBIDDEN_FILE_SUFFIXES = frozenset({".pyc", ".pyo"})
_FORBIDDEN_RUNTIME_ROOTS = frozenset({".gate1_runtime", "outbox"})


class PackageFreezeError(RuntimeError):
    """Closed package-freeze failure carrying only an allowlisted code."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class PackageFreezeResult:
    file_count: int
    canonical_root_sha256: str


@dataclass(frozen=True, slots=True)
class StaticInventory:
    root: Path
    files: Mapping[str, Path]
    directories: tuple[str, ...]


def _fail(code: str) -> None:
    raise PackageFreezeError(code)


def _is_sha256(value: object) -> bool:
    return bool(
        type(value) is str
        and value != "0" * 64
        and _SHA256.fullmatch(value) is not None
    )


def _canonical_json_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError):
        _fail("MANIFEST_CANONICALIZATION_FAILED")


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("MANIFEST_DUPLICATE_KEY")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    del value
    _fail("MANIFEST_JSON_CONSTANT_INVALID")


def _strict_json_bytes(raw: bytes, *, failure: str) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8", errors="strict")
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_json_constant,
        )
    except PackageFreezeError:
        raise
    except (UnicodeError, json.JSONDecodeError):
        _fail(failure)
    if type(value) is not dict:
        _fail(failure)
    return value


def _safe_root(package_root: Path | str) -> Path:
    candidate = Path(package_root)
    try:
        metadata = candidate.lstat()
    except OSError:
        _fail("PACKAGE_ROOT_UNAVAILABLE")
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
        _fail("PACKAGE_ROOT_UNSAFE")
    try:
        return candidate.resolve(strict=True)
    except OSError:
        _fail("PACKAGE_ROOT_UNAVAILABLE")


def _validate_relative_path(raw: object) -> str:
    if type(raw) is not str or not raw:
        _fail("MANIFEST_PATH_INVALID")
    try:
        encoded = raw.encode("utf-8", errors="strict")
    except UnicodeError:
        _fail("MANIFEST_PATH_UTF8_INVALID")
    if encoded.decode("utf-8") != raw or unicodedata.normalize("NFC", raw) != raw:
        _fail("MANIFEST_PATH_NFC_INVALID")
    if "\\" in raw or raw.startswith("/") or raw.endswith("/"):
        _fail("MANIFEST_PATH_INVALID")
    parts = raw.split("/")
    if (
        any(part in {"", ".", ".."} for part in parts)
        or _WINDOWS_DRIVE.fullmatch(parts[0]) is not None
        or any(
            any(unicodedata.category(character).startswith("C") for character in part)
            for part in parts
        )
    ):
        _fail("MANIFEST_PATH_INVALID")
    lowered = tuple(part.casefold() for part in parts)
    if (
        any(part in _FORBIDDEN_CACHE_PARTS for part in lowered)
        or lowered[-1] in _FORBIDDEN_FILE_NAMES
        or PurePosixPath(raw).suffix.casefold() in _FORBIDDEN_FILE_SUFFIXES
    ):
        _fail("PACKAGE_CACHE_ENTRY_FORBIDDEN")
    if lowered[0] in _FORBIDDEN_RUNTIME_ROOTS:
        _fail("PACKAGE_RUNTIME_ENTRY_FORBIDDEN")
    return raw


def _entry_relative(parent: str, name: str) -> str:
    return _validate_relative_path(f"{parent}/{name}" if parent else name)


def _stable_regular_bytes(path: Path, *, maximum_bytes: int) -> bytes:
    """Read one stable, single-link regular file without following a symlink."""

    try:
        before = path.lstat()
    except OSError:
        _fail("PACKAGE_FILE_UNAVAILABLE")
    if (
        stat.S_ISLNK(before.st_mode)
        or not stat.S_ISREG(before.st_mode)
        or before.st_nlink != 1
        or before.st_size < 0
        or before.st_size > maximum_bytes
    ):
        _fail("PACKAGE_FILE_UNSAFE")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = -1
    try:
        descriptor = os.open(path, flags)
        opened = os.fstat(descriptor)
        identity = (before.st_dev, before.st_ino)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or (opened.st_dev, opened.st_ino) != identity
        ):
            _fail("PACKAGE_FILE_IDENTITY_CHANGED")
        chunks: list[bytes] = []
        total = 0
        while True:
            block = os.read(descriptor, min(1024 * 1024, maximum_bytes + 1 - total))
            if not block:
                break
            total += len(block)
            if total > maximum_bytes:
                _fail("PACKAGE_FILE_TOO_LARGE")
            chunks.append(block)
        after_open = os.fstat(descriptor)
    except PackageFreezeError:
        raise
    except OSError:
        _fail("PACKAGE_FILE_READ_FAILED")
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    try:
        after_path = path.lstat()
    except OSError:
        _fail("PACKAGE_FILE_IDENTITY_CHANGED")
    stable_fields = (
        "st_dev",
        "st_ino",
        "st_mode",
        "st_nlink",
        "st_size",
        "st_mtime_ns",
        "st_ctime_ns",
    )
    if any(
        getattr(candidate, field) != getattr(before, field)
        for candidate in (opened, after_open, after_path)
        for field in stable_fields
    ):
        _fail("PACKAGE_FILE_CHANGED_DURING_READ")
    return b"".join(chunks)


def inventory_static_tree(
    package_root: Path | str,
    *,
    manifest_requirement: str,
    inputs_policy: str = "EMPTY",
) -> StaticInventory:
    """Return a strict static inventory without opening scientific input bytes.

    ``EMPTY`` is the issuance/pre-input policy and confirms the directory has
    no entries. ``OPAQUE_DIRECTORY`` is the runtime policy: it validates only
    the INPUTS directory metadata and never enumerates or opens its contents.
    """

    if manifest_requirement not in {"ABSENT", "REQUIRED"}:
        _fail("MANIFEST_REQUIREMENT_INVALID")
    if inputs_policy not in {"EMPTY", "OPAQUE_DIRECTORY"}:
        _fail("INPUTS_POLICY_INVALID")
    root = _safe_root(package_root)
    inputs = root / "INPUTS"
    try:
        inputs_metadata = inputs.lstat()
    except OSError:
        _fail("INPUTS_DIRECTORY_MISSING")
    if stat.S_ISLNK(inputs_metadata.st_mode) or not stat.S_ISDIR(
        inputs_metadata.st_mode
    ):
        _fail("INPUTS_DIRECTORY_UNSAFE")
    if inputs_policy == "EMPTY":
        try:
            with os.scandir(inputs) as entries:
                if next(entries, None) is not None:
                    _fail("INPUTS_DIRECTORY_NOT_EMPTY")
        except PackageFreezeError:
            raise
        except OSError:
            _fail("INPUTS_DIRECTORY_UNAVAILABLE")

    files: dict[str, Path] = {}
    directories: set[str] = set()
    case_paths: dict[str, str] = {}

    def register_case(relative: str) -> None:
        key = relative.casefold()
        previous = case_paths.get(key)
        if previous is not None and previous != relative:
            _fail("PACKAGE_PATH_CASE_COLLISION")
        case_paths[key] = relative

    def visit(directory: Path, parent: str) -> None:
        try:
            entries = sorted(
                os.scandir(directory), key=lambda entry: entry.name.encode("utf-8")
            )
        except (OSError, UnicodeError):
            _fail("PACKAGE_DIRECTORY_READ_FAILED")
        for entry in entries:
            if parent == "" and entry.name in {".gate1_runtime", "OUTBOX"}:
                try:
                    runtime_metadata = entry.stat(follow_symlinks=False)
                except OSError:
                    _fail("PACKAGE_RUNTIME_ENTRY_UNSAFE")
                if inputs_policy != "OPAQUE_DIRECTORY":
                    _fail("PACKAGE_RUNTIME_ENTRY_FORBIDDEN")
                if stat.S_ISLNK(runtime_metadata.st_mode) or not stat.S_ISDIR(
                    runtime_metadata.st_mode
                ):
                    _fail("PACKAGE_RUNTIME_ENTRY_UNSAFE")
                # Runtime/state contents have their own private validation.
                # The package verifier validates only the two root entries and
                # never enumerates their contents.
                continue
            relative = _entry_relative(parent, entry.name)
            register_case(relative)
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError:
                _fail("PACKAGE_ENTRY_UNAVAILABLE")
            if stat.S_ISLNK(metadata.st_mode):
                _fail("PACKAGE_SYMLINK_FORBIDDEN")
            if stat.S_ISDIR(metadata.st_mode):
                directories.add(relative)
                if relative != "INPUTS":
                    visit(Path(entry.path), relative)
                continue
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                _fail("PACKAGE_FILE_UNSAFE")
            files[relative] = Path(entry.path)

    visit(root, "")
    if "INPUTS" not in directories:
        _fail("INPUTS_DIRECTORY_MISSING")
    manifest_present = MANIFEST_RELATIVE in files
    if manifest_requirement == "REQUIRED" and not manifest_present:
        _fail("MANIFEST_MISSING")
    if manifest_requirement == "ABSENT" and manifest_present:
        _fail("MANIFEST_ALREADY_EXISTS")

    for directory in directories - {"INPUTS"}:
        prefix = f"{directory}/"
        if not any(path.startswith(prefix) for path in files):
            _fail("PACKAGE_EMPTY_DIRECTORY_FORBIDDEN")
    return StaticInventory(
        root,
        MappingProxyType(
            dict(sorted(files.items(), key=lambda item: item[0].encode("utf-8")))
        ),
        tuple(sorted(directories, key=lambda value: value.encode("utf-8"))),
    )


def canonical_files_payload(file_hashes: Mapping[str, str]) -> dict[str, object]:
    checked: dict[str, str] = {}
    case_paths: dict[str, str] = {}
    for raw_path, digest in file_hashes.items():
        path = _validate_relative_path(raw_path)
        if path == MANIFEST_RELATIVE or not _is_sha256(digest):
            _fail("MANIFEST_FILE_ROW_INVALID")
        key = path.casefold()
        if path in checked or (key in case_paths and case_paths[key] != path):
            _fail("MANIFEST_PATH_DUPLICATE")
        checked[path] = digest
        case_paths[key] = path
    return {
        "algorithm": MANIFEST_ALGORITHM,
        "files": [
            {"path": path, "sha256": checked[path]}
            for path in sorted(checked, key=lambda value: value.encode("utf-8"))
        ],
    }


def canonical_files_root_sha256(file_hashes: Mapping[str, str]) -> str:
    return hashlib.sha256(
        _canonical_json_bytes(canonical_files_payload(file_hashes))
    ).hexdigest()


def build_manifest_bytes(file_hashes: Mapping[str, str]) -> bytes:
    payload = canonical_files_payload(file_hashes)
    root_sha256 = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    document = {
        "algorithm": MANIFEST_ALGORITHM,
        "canonical_root_sha256": root_sha256,
        "files": payload["files"],
        "protocol_id": MANIFEST_PROTOCOL_ID,
    }
    return _canonical_json_bytes(document) + b"\n"


def parse_manifest_bytes(raw: bytes) -> tuple[dict[str, str], str]:
    if not raw or len(raw) > MAX_MANIFEST_BYTES or not raw.endswith(b"\n"):
        _fail("MANIFEST_FORMAT_INVALID")
    try:
        text = raw.decode("ascii", errors="strict")
        document = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_json_constant,
        )
    except PackageFreezeError:
        raise
    except (UnicodeError, json.JSONDecodeError):
        _fail("MANIFEST_FORMAT_INVALID")
    if type(document) is not dict or set(document) != {
        "algorithm",
        "canonical_root_sha256",
        "files",
        "protocol_id",
    }:
        _fail("MANIFEST_SCHEMA_INVALID")
    if (
        document["algorithm"] != MANIFEST_ALGORITHM
        or document["protocol_id"] != MANIFEST_PROTOCOL_ID
        or not _is_sha256(document["canonical_root_sha256"])
        or type(document["files"]) is not list
    ):
        _fail("MANIFEST_SCHEMA_INVALID")
    rows = document["files"]
    hashes: dict[str, str] = {}
    case_paths: dict[str, str] = {}
    observed_order: list[str] = []
    for row in rows:
        if type(row) is not dict or set(row) != {"path", "sha256"}:
            _fail("MANIFEST_FILE_ROW_INVALID")
        path = _validate_relative_path(row["path"])
        digest = row["sha256"]
        key = path.casefold()
        if (
            path == MANIFEST_RELATIVE
            or not _is_sha256(digest)
            or path in hashes
            or (key in case_paths and case_paths[key] != path)
        ):
            _fail("MANIFEST_FILE_ROW_INVALID")
        hashes[path] = digest
        case_paths[key] = path
        observed_order.append(path)
    expected_order = sorted(hashes, key=lambda value: value.encode("utf-8"))
    if observed_order != expected_order:
        _fail("MANIFEST_FILE_ORDER_INVALID")
    expected_root = canonical_files_root_sha256(hashes)
    if document["canonical_root_sha256"] != expected_root:
        _fail("MANIFEST_ROOT_MISMATCH")
    if raw != build_manifest_bytes(hashes):
        _fail("MANIFEST_NOT_CANONICAL")
    return hashes, expected_root


def _direct_static_file_bytes(
    root: Path, relative: str, *, maximum_bytes: int
) -> bytes:
    """Read one named static file without discovering sibling paths.

    Every ancestor below ``root`` is validated directly. No directory is
    enumerated, and the three dynamic top-level roots are rejected before any
    filesystem operation can target them.
    """

    checked = _validate_relative_path(relative)
    parts = PurePosixPath(checked).parts
    if not parts or parts[0] in {"INPUTS", ".gate1_runtime", "OUTBOX"}:
        _fail("NUMERICAL_PREFLIGHT_STATIC_PATH_INVALID")
    current = root
    for component in parts[:-1]:
        current = current / component
        try:
            metadata = current.lstat()
        except OSError:
            _fail("PACKAGE_DIRECTORY_READ_FAILED")
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            _fail("PACKAGE_DIRECTORY_READ_FAILED")
    return _stable_regular_bytes(
        current / parts[-1], maximum_bytes=maximum_bytes
    )


def _verify_numerical_preflight_outer_issuance(
    issuance_bytes: bytes, manifest_hashes: Mapping[str, str]
) -> None:
    issuance = _strict_json_bytes(
        issuance_bytes, failure="ISSUANCE_JSON_INVALID"
    )
    try:
        declared_runtime_hashes = {
            relative: manifest_hashes[relative]
            for relative in RUNTIME_COMPONENT_RELATIVES
        }
    except KeyError:
        _fail("ISSUANCE_DOCUMENT_MISMATCH")
    try:
        validate_issuance_document(
            issuance, observed_runtime_hashes=declared_runtime_hashes
        )
    except IssuanceSpecError:
        _fail("ISSUANCE_DOCUMENT_MISMATCH")
    if issuance_bytes != issuance_canonical_json_bytes(issuance) + b"\n":
        _fail("ISSUANCE_DOCUMENT_NOT_CANONICAL")


def _verify_numerical_preflight_model_sign(
    sign_bytes: bytes,
    manifest_hashes: Mapping[str, str],
    observed_hashes: Mapping[str, str],
) -> None:
    declared = _validated_model_sign_file_hashes(sign_bytes)
    try:
        manifest_declared = {
            relative: manifest_hashes[f"EXECUTION/gate1model/{relative}"]
            for relative in MODEL_SIGN_FILE_RELATIVES
        }
    except KeyError:
        _fail("MODEL_SIGN_FILE_SET_MISMATCH")
    if declared != manifest_declared:
        _fail("MODEL_SIGN_FILE_HASH_MISMATCH")
    for relative in NUMERICAL_PREFLIGHT_MODEL_SIGN_RELATIVES:
        package_relative = f"EXECUTION/gate1model/{relative}"
        if observed_hashes.get(package_relative) != declared.get(relative):
            _fail("MODEL_SIGN_FILE_HASH_MISMATCH")


def verify_package_numerical_preflight_static(
    package_root: Path | str,
) -> PackageFreezeResult:
    """Validate only the signed, no-data numerical-preflight dependency set.

    This API performs no package-root walk. It directly reads the canonical
    manifest, then only the exact named dependency closure. In particular it
    never stats, enumerates, or opens ``INPUTS``, ``.gate1_runtime``, or
    ``OUTBOX`` and never opens backend, state-machine, source-preparation, or
    RETURN files. Full runtime verification remains the runner-mode boundary.
    """

    root = _safe_root(package_root)
    manifest_bytes = _direct_static_file_bytes(
        root, MANIFEST_RELATIVE, maximum_bytes=MAX_MANIFEST_BYTES
    )
    expected, root_sha256 = parse_manifest_bytes(manifest_bytes)
    if set(expected) != set(PROJECTED_STATIC_FILES):
        _fail("MANIFEST_FILE_SET_MISMATCH")
    for relative, pinned_sha256 in PINNED_ARTIFACTS.items():
        if expected.get(relative) != pinned_sha256:
            _fail("PINNED_ARTIFACT_HASH_MISMATCH")

    required = set(NUMERICAL_PREFLIGHT_STATIC_RELATIVES)
    if MANIFEST_RELATIVE not in required:
        _fail("NUMERICAL_PREFLIGHT_STATIC_SET_INVALID")
    required.remove(MANIFEST_RELATIVE)
    if not required.issubset(expected):
        _fail("NUMERICAL_PREFLIGHT_STATIC_SET_INVALID")

    contents: dict[str, bytes] = {}
    observed_hashes: dict[str, str] = {}
    for relative in sorted(required, key=lambda value: value.encode("utf-8")):
        content = _direct_static_file_bytes(
            root, relative, maximum_bytes=MAX_STATIC_FILE_BYTES
        )
        observed_sha256 = hashlib.sha256(content).hexdigest()
        if observed_sha256 != expected[relative]:
            _fail("MANIFEST_HASH_MISMATCH")
        contents[relative] = content
        observed_hashes[relative] = observed_sha256

    _verify_numerical_preflight_outer_issuance(
        contents[PACKAGE_ISSUANCE_RELATIVE], expected
    )
    _verify_numerical_preflight_model_sign(
        contents["EXECUTION/gate1model/SIGN.json"],
        expected,
        observed_hashes,
    )
    return PackageFreezeResult(len(expected), root_sha256)


def _verify_package(
    package_root: Path | str, *, inputs_policy: str
) -> PackageFreezeResult:
    inventory = inventory_static_tree(
        package_root,
        manifest_requirement="REQUIRED",
        inputs_policy=inputs_policy,
    )
    manifest_path = inventory.files[MANIFEST_RELATIVE]
    manifest_bytes = _stable_regular_bytes(
        manifest_path, maximum_bytes=MAX_MANIFEST_BYTES
    )
    expected, root_sha256 = parse_manifest_bytes(manifest_bytes)
    observed_paths = set(inventory.files) - {MANIFEST_RELATIVE}
    if observed_paths != set(PROJECTED_STATIC_FILES) or set(expected) != observed_paths:
        _fail("MANIFEST_FILE_SET_MISMATCH")
    for relative in sorted(expected, key=lambda value: value.encode("utf-8")):
        content = _stable_regular_bytes(
            inventory.files[relative], maximum_bytes=MAX_STATIC_FILE_BYTES
        )
        if hashlib.sha256(content).hexdigest() != expected[relative]:
            _fail("MANIFEST_HASH_MISMATCH")
    _verify_pinned_contracts(inventory)
    _verify_model_local_sign(inventory)
    _verify_revision_chain(inventory)
    _verify_outer_issuance(inventory)
    return PackageFreezeResult(len(expected), root_sha256)


def verify_package(package_root: Path | str) -> PackageFreezeResult:
    """Issuance/pre-input verification; INPUTS must be exactly empty."""

    return _verify_package(package_root, inputs_policy="EMPTY")


def verify_package_runtime(package_root: Path | str) -> PackageFreezeResult:
    """Runtime static verification while treating populated INPUTS as opaque.

    This API does not enumerate or open any entry below ``INPUTS``. It is safe
    to call before both authorized advances and must complete before backend or
    source-verifier import/access.
    """

    return _verify_package(package_root, inputs_policy="OPAQUE_DIRECTORY")


def _file_sha256(inventory: StaticInventory, relative: str) -> str:
    content = _stable_regular_bytes(
        inventory.files[relative], maximum_bytes=MAX_STATIC_FILE_BYTES
    )
    return hashlib.sha256(content).hexdigest()


def _verify_pinned_contracts(inventory: StaticInventory) -> None:
    for relative, expected in PINNED_ARTIFACTS.items():
        if (
            relative not in inventory.files
            or _file_sha256(inventory, relative) != expected
        ):
            _fail("PINNED_ARTIFACT_HASH_MISMATCH")

    addendum = _strict_json_bytes(
        _stable_regular_bytes(
            inventory.files["MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_V2.json"],
            maximum_bytes=MAX_STATIC_FILE_BYTES,
        ),
        failure="ADDENDUM_JSON_INVALID",
    )
    if set(addendum) != {
        "bindings",
        "claim_scope",
        "excluded_xz_without_m",
        "frozen_before_gate1_outcome_access",
        "primary_frame",
        "protocol_id",
        "schema_version",
        "supersedes_conflicting_human_text",
        "terminal_success",
    }:
        _fail("ADDENDUM_FIELD_SET_MISMATCH")
    if (
        addendum.get("protocol_id")
        != "LINCS_LJP_GATE1_COMPLETE_CASE_EXECUTION_AMENDMENT_V2_20260820"
        or addendum.get("schema_version") != "2.0"
        or addendum.get("frozen_before_gate1_outcome_access") is not True
        or addendum.get("claim_scope")
        != {
            "conditional_on_m_observability": True,
            "estimand_scope": "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY",
            "missing_at_random_claim": False,
            "missing_only_generalization": "NOT_CLAIMED",
            "missingness_robustness_claim": False,
            "transport_to_excluded_ids": False,
        }
        or addendum.get("terminal_success")
        != {
            "detail": "FINAL_PRIMARY_COMPLETE_CASE_GATES_PASS",
            "route": "FINAL_PASS_COMPLETE_CASE_ONLY",
        }
    ):
        _fail("ADDENDUM_IDENTITY_MISMATCH")
    bindings = addendum.get("bindings")
    if type(bindings) is not dict or bindings != {
        "complete_case_exclusion_contract_sha256": COMPLETE_CASE_EXCLUSION_CONTRACT_SHA256,
        "design_human_addendum_sha256": DESIGN_HUMAN_ADDENDUM_SHA256,
        "governance_execution_amendment_sha256": GOVERNANCE_EXECUTION_CLARIFICATION_SHA256,
        "model_contract_sha256": MODEL_CONTRACT_SHA256,
        "statistics_numeric_freeze_sha256": STATISTICS_NUMERIC_FREEZE_SHA256,
        "terminal_v12_safe_return_sha256": V1_2_SAFE_RETURN_SHA256,
    }:
        _fail("ADDENDUM_BINDINGS_MISMATCH")
    excluded = addendum.get("excluded_xz_without_m")
    if excluded != {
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
    }:
        _fail("ADDENDUM_EXCLUSION_CONTRACT_MISMATCH")
    primary = addendum.get("primary_frame")
    if (
        type(primary) is not dict
        or primary.get("components") != 105
        or primary.get("direct_ids") != 105
        or primary.get("episodes") != 4049
        or primary.get("partition_counts")
        != {"CALIBRATION": 21, "CERTIFICATION": 21, "FINAL_LOCK": 21, "LEARN": 42}
    ):
        _fail("ADDENDUM_PRIMARY_FRAME_MISMATCH")

    exclusion = _strict_json_bytes(
        _stable_regular_bytes(
            inventory.files["DATA_CONTRACT/COMPLETE_CASE_EXCLUSION_CONTRACT_V2.json"],
            maximum_bytes=MAX_STATIC_FILE_BYTES,
        ),
        failure="EXCLUSION_CONTRACT_JSON_INVALID",
    )
    if (
        exclusion.get("protocol_id")
        != "LINCS_LJP_GATE1_COMPLETE_CASE_EXCLUSION_V2_20260820"
        or exclusion.get("estimand_scope")
        != "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY"
        or exclusion.get("missing_only_generalization") != "NOT_CLAIMED"
        or exclusion.get("primary_totals")
        != {"components": 105, "direct_ids": 105, "episodes": 4049}
        or exclusion.get("excluded_xz_without_m") != excluded
    ):
        _fail("EXCLUSION_CONTRACT_FIELDS_MISMATCH")

    data_lock = _strict_json_bytes(
        _stable_regular_bytes(
            inventory.files["DATA_CONTRACT/OFFICIAL_PAYLOAD_LOCK.json"],
            maximum_bytes=MAX_STATIC_FILE_BYTES,
        ),
        failure="DATA_CONTRACT_JSON_INVALID",
    )
    if (
        data_lock.get("protocol_id") != "LINCS_LJP_GATE1_XZ_REPRESENTATION_V1_20260818"
        or data_lock.get("schema_version") != "1.0"
        or data_lock.get("expression_values_accessed_for_lock") is not False
    ):
        _fail("DATA_CONTRACT_FIELDS_MISMATCH")

    model_contract = _strict_json_bytes(
        _stable_regular_bytes(
            inventory.files["MODEL_CONTRACT/GATE1_MODEL_CONTRACT_V1.json"],
            maximum_bytes=MAX_STATIC_FILE_BYTES,
        ),
        failure="MODEL_CONTRACT_JSON_INVALID",
    )
    access_state = model_contract.get("access_state")
    if (
        type(access_state) is not dict
        or access_state.get("outcome_access_authorized_by_this_file") is not False
        or access_state.get("l1000_matrix_content_accessed_for_contract_authoring")
        is not False
        or access_state.get("gr_source_file_bytes_accessed_for_contract_authoring")
        is not False
    ):
        _fail("MODEL_CONTRACT_ACCESS_FIELDS_MISMATCH")
    if model_contract.get("claim_boundary") != {
        "complete_case_scope": "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY",
        "conditional_on_m_observability": True,
        "missing_at_random_claim": False,
        "missingness_robustness_claim": False,
        "primary_direct_id_count": 105,
        "primary_episode_count": 4049,
        "transport_to_excluded_xz_without_m_ids": False,
        "universe_expansion_to_107": False,
    }:
        _fail("MODEL_CONTRACT_CLAIM_BOUNDARY_MISMATCH")

    design_issuance = _strict_json_bytes(
        _stable_regular_bytes(
            inventory.files["MODEL_CONTRACT/ISSUANCE_STATUS.json"],
            maximum_bytes=MAX_STATIC_FILE_BYTES,
        ),
        failure="DESIGN_ISSUANCE_JSON_INVALID",
    )
    if (
        design_issuance.get("protocol_id")
        != "LINCS_LJP_GATE1_MODEL_CONTRACT_V2_20260820"
        or design_issuance.get("estimand_scope")
        != "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY"
        or design_issuance.get("final_success_route") != "FINAL_PASS_COMPLETE_CASE_ONLY"
        or design_issuance.get("final_success_detail")
        != "FINAL_PRIMARY_COMPLETE_CASE_GATES_PASS"
        or design_issuance.get("authorization", {}).get(
            "gate1_outcome_access_authorized"
        )
        is not False
    ):
        _fail("DESIGN_ISSUANCE_FIELDS_MISMATCH")


def _validated_model_sign_file_hashes(sign_bytes: bytes) -> dict[str, str]:
    """Validate the closed module SIGN document and return its hash rows."""

    sign = _strict_json_bytes(
        sign_bytes,
        failure="MODEL_SIGN_JSON_INVALID",
    )
    if set(sign) != {
        "authorization",
        "bindings",
        "file_sha256",
        "manifest_algorithm",
        "module_manifest_sha256",
        "protocol_id",
        "review",
        "schema_version",
        "status",
    }:
        _fail("MODEL_SIGN_FIELD_SET_MISMATCH")
    if (
        sign.get("protocol_id") != "LINCS_LJP_GATE1_PRIVATE_MODEL_LAYER_V3_20260821"
        or sign.get("schema_version") != "3.0"
        or sign.get("manifest_algorithm") != MANIFEST_ALGORITHM
        or sign.get("module_manifest_sha256") != MODEL_MODULE_MANIFEST_SHA256
        or sign.get("status")
        != "SIGN_MODULE_PRIMARY_ONLY_V3_OUTER_PACKAGE_AUDIT_REQUIRED"
    ):
        _fail("MODEL_SIGN_IDENTITY_MISMATCH")
    authorization = sign.get("authorization")
    if authorization != {
        "frame_state_integration_complete": True,
        "gate1_outcome_access_authorized": False,
        "official_payload_accessed": False,
        "package_issuable": False,
        "production_authority_adapter_installed": True,
    }:
        _fail("MODEL_SIGN_LOCAL_BOUNDARY_MISMATCH")
    bindings = sign.get("bindings")
    if type(bindings) is not dict or bindings != {
        "companion_data_contract_sha256": "c345a8f2866b2121be3187df05d160838b80b111039d90cfb6482a6dc63d1c0f",
        "complete_case_exclusion_contract_sha256": COMPLETE_CASE_EXCLUSION_CONTRACT_SHA256,
        "design_execution_amendment_sha256": DESIGN_HUMAN_ADDENDUM_SHA256,
        "execution_clarification_v2_sha256": EXECUTION_CLARIFICATION_V2_SHA256,
        "governance_execution_amendment_sha256": GOVERNANCE_EXECUTION_CLARIFICATION_SHA256,
        "model_contract_sha256": MODEL_CONTRACT_SHA256,
        "numerical_contract_sha256": "5a9bfac342224a91808724970d0829de9420e2305a65c9490d42c87597ecdc91",
        "numerical_runtime_lock_sha256": "87d88c1dcce167de33780d0d1103da3e059aee2d86c1a4e4f5bb37a88923cfc0",
        "reference_implementation_sha256": "0d6e86a1c161ce779d85588f4f3186f22e4d3f24fe288ac4dbe825d69ae72c23",
        "safe_return_contract_sha256": SAFE_RETURN_CONTRACT_SHA256,
        "statistics_numeric_freeze_sha256": STATISTICS_NUMERIC_FREEZE_SHA256,
        "terminal_v12_safe_return_sha256": V1_2_SAFE_RETURN_SHA256,
    }:
        _fail("MODEL_SIGN_BINDINGS_MISMATCH")
    review = sign.get("review")
    if review != {
        "author_sign": "SIGN_MODULE",
        "blocking_integration_items": 0,
        "independent_audit": "PENDING",
        "open_module_p0": 0,
        "open_module_p1": 0,
        "production_authority": "PRIMARY_ONLY_V2_INSTALLED",
        "ruff": "PASS",
        "synthetic_adversarial_tests": 35,
        "synthetic_tests_passed": 80,
        "synthetic_tests_total": 80,
    }:
        _fail("MODEL_SIGN_REVIEW_MISMATCH")
    declared = sign.get("file_sha256")
    if type(declared) is not dict or set(declared) != set(MODEL_SIGN_FILE_RELATIVES):
        _fail("MODEL_SIGN_FILE_SET_MISMATCH")
    if any(not _is_sha256(value) for value in declared.values()):
        _fail("MODEL_SIGN_FILE_HASH_MISMATCH")
    payload = {
        "algorithm": MANIFEST_ALGORITHM,
        "files": [
            {"path": path, "sha256": declared[path]}
            for path in sorted(declared, key=lambda value: value.encode("utf-8"))
        ],
    }
    module_sha = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    if module_sha != MODEL_MODULE_MANIFEST_SHA256:
        _fail("MODEL_SIGN_MODULE_HASH_MISMATCH")
    return declared


def _verify_model_local_sign(inventory: StaticInventory) -> None:
    sign_relative = "EXECUTION/gate1model/SIGN.json"
    declared = _validated_model_sign_file_hashes(
        _stable_regular_bytes(
            inventory.files[sign_relative], maximum_bytes=MAX_STATIC_FILE_BYTES
        )
    )
    observed: dict[str, str] = {}
    for relative in sorted(
        MODEL_SIGN_FILE_RELATIVES, key=lambda value: value.encode("utf-8")
    ):
        destination = f"EXECUTION/gate1model/{relative}"
        observed[relative] = _file_sha256(inventory, destination)
    if declared != observed:
        _fail("MODEL_SIGN_FILE_HASH_MISMATCH")


def _verify_revision_chain(inventory: StaticInventory) -> None:
    chain_bytes = _stable_regular_bytes(
        inventory.files[REVISION_CHAIN_RELATIVE], maximum_bytes=MAX_STATIC_FILE_BYTES
    )
    chain = _strict_json_bytes(chain_bytes, failure="REVISION_CHAIN_JSON_INVALID")
    if chain != make_revision_chain_document():
        _fail("REVISION_CHAIN_DOCUMENT_MISMATCH")
    if chain_bytes != issuance_canonical_json_bytes(chain) + b"\n":
        _fail("REVISION_CHAIN_NOT_CANONICAL")


def _verify_outer_issuance(inventory: StaticInventory) -> None:
    issuance_bytes = _stable_regular_bytes(
        inventory.files[PACKAGE_ISSUANCE_RELATIVE], maximum_bytes=MAX_STATIC_FILE_BYTES
    )
    issuance = _strict_json_bytes(issuance_bytes, failure="ISSUANCE_JSON_INVALID")
    observed_runtime_hashes = {
        relative: _file_sha256(inventory, relative)
        for relative in RUNTIME_COMPONENT_RELATIVES
    }
    try:
        validate_issuance_document(
            issuance, observed_runtime_hashes=observed_runtime_hashes
        )
    except IssuanceSpecError:
        _fail("ISSUANCE_DOCUMENT_MISMATCH")
    expected_bytes = issuance_canonical_json_bytes(issuance) + b"\n"
    if issuance_bytes != expected_bytes:
        _fail("ISSUANCE_DOCUMENT_NOT_CANONICAL")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a frozen Gate 1 package")
    parser.add_argument("--package-root", required=True)
    parser.add_argument(
        "--runtime-static",
        action="store_true",
        help="treat populated INPUTS as opaque and verify only issued static files",
    )
    arguments = parser.parse_args(argv)
    try:
        result = (
            verify_package_runtime(arguments.package_root)
            if arguments.runtime_static
            else verify_package(arguments.package_root)
        )
    except PackageFreezeError as exc:
        print(f"PACKAGE FREEZE STOP: {exc.code}", file=sys.stderr)
        return 2
    except Exception:
        print("PACKAGE FREEZE STOP: PACKAGE_FREEZE_INTERNAL_FAILURE", file=sys.stderr)
        return 2
    print(
        "PACKAGE FREEZE PASS "
        f"files={result.file_count} canonical_root_sha256={result.canonical_root_sha256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
