"""Fail-closed orchestration for the immutable LINCS--LJP Gate 1 package.

Only value-safe, closed-schema records cross this module's outward boundary.
The scientific backend is deliberately separate and receives stage-scoped
capabilities.  This file does not contain a synthetic production path.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import stat
import sys
import tempfile
import zipfile
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Protocol

from RETURN_CONTRACT.safe_return_contract import (
    CLAIM_CEILING,
    ContractError,
    DEVELOPMENT_HASH_KEYS,
    DIAGNOSTIC_KEYS,
    ESTIMAND_SCOPE,
    METHOD_KEYS,
    MISSING_ONLY_GENERALIZATION,
    PACKABLE_FILES,
    PARTITIONS,
    PROTOCOL_ID,
    SCHEMA_VERSION,
    SCREEN_KEYS,
    SOURCE_KEYS,
    SUPPORT_FIELDS,
    SUPPORT_HASH_KEYS,
    _expected_status,
    _outcome_complete,
    _outcome_row,
    _support_pass,
    _validate_aggregate_document,
    _validate_support,
    build_manifest,
    canonical_json_bytes,
    validate_documents,
)


RUNNER_PROTOCOL_ID = "LINCS_LJP_GATE1_SEALED_RUNNER_V5_20260821"
BACKEND_PROTOCOL_ID = "LINCS_LJP_GATE1_PRODUCTION_BACKEND_V4_20260821"
MAX_ADVANCE_INVOCATIONS = 2
RUNTIME_NAME = ".gate1_runtime"
OUTBOX_NAME = "OUTBOX"
HEAD_NAME = "HEAD.json"
ARCHIVE_NAME = "LINCS_LJP_GATE1_SAFE_RETURN.zip"
SIDECAR_NAME = f"{ARCHIVE_NAME}.sha256"
RETURN_DIR_NAME = "RETURN"
MAX_SAFE_JSON_BYTES = 1_000_000

PHASES = frozenset(
    {
        "INIT",
        "STRUCTURAL_STARTED",
        "STRUCTURAL_HOLD",
        "STRUCTURAL_GO",
        "DEVELOPMENT_STARTED",
        "DEVELOPMENT_GO",
        "SUPPORT_STARTED",
        "SUPPORT_GO",
        "CERT_STARTED",
        "CERT_GO",
        "FINAL_STARTED",
        "TERMINAL",
        "FAIL_CLOSED",
    }
)

EVENTS = frozenset(
    {
        "INITIALIZED",
        "STRUCTURAL_STARTED",
        "STRUCTURAL_HOLD",
        "STRUCTURAL_STOP",
        "STRUCTURAL_GO",
        "DEVELOPMENT_STARTED",
        "DEVELOPMENT_STOP",
        "DEVELOPMENT_GO",
        "SUPPORT_STARTED",
        "SUPPORT_STOP",
        "SUPPORT_GO",
        "CERT_STARTED",
        "CERT_STOP",
        "CERT_GO",
        "FINAL_STARTED",
        "FINAL_TERMINAL",
        "FAIL_CLOSED",
    }
)

STAGES = ("STRUCTURAL", "DEVELOPMENT", "SUPPORT", "CERTIFICATION", "FINAL")

_ACCESS_POLICY: dict[str, tuple[tuple[str, str], ...]] = {
    "STRUCTURAL": tuple(
        sorted(
            {
                ("GLOBAL", "SOURCE_WHOLE_FILE_HASH"),
                ("GLOBAL", "GR_IDENTITY_METADATA"),
                ("GLOBAL", "GCTX_REPRESENTATION_METADATA"),
                ("LEARN", "X_3H_STRUCTURE"),
                ("LEARN", "Z_24H_STRUCTURE"),
                ("CALIBRATION", "X_3H_STRUCTURE"),
                ("CALIBRATION", "Z_24H_STRUCTURE"),
                ("CERTIFICATION", "X_3H_STRUCTURE"),
                ("CERTIFICATION", "Z_24H_STRUCTURE"),
                ("FINAL_LOCK", "X_3H_STRUCTURE"),
                ("FINAL_LOCK", "Z_24H_STRUCTURE"),
            }
        )
    ),
    "DEVELOPMENT": tuple(
        sorted(
            {
                ("GLOBAL", "SOURCE_WHOLE_FILE_HASH"),
                ("GLOBAL", "GR_IDENTITY_METADATA"),
                ("GLOBAL", "GCTX_REPRESENTATION_METADATA"),
                *(
                    (partition, timepoint)
                    for partition in ("LEARN", "CALIBRATION")
                    for timepoint in (
                        "X_3H_OUTCOME",
                        "Z_24H_OUTCOME",
                        "M_72H_OUTCOME",
                    )
                ),
            }
        )
    ),
    "SUPPORT": tuple(
        sorted(
            (partition, timepoint)
            for partition in ("CERTIFICATION", "FINAL_LOCK")
            for timepoint in ("X_3H_DECISION", "DECISION_METADATA")
        )
    ),
    "CERTIFICATION": (
        ("CERTIFICATION", "M_72H_OUTCOME"),
        ("CERTIFICATION", "Z_24H_OUTCOME"),
    ),
    "FINAL": (
        ("FINAL_LOCK", "M_72H_OUTCOME"),
        ("FINAL_LOCK", "Z_24H_OUTCOME"),
    ),
}

_INFLIGHT_OR_POST_OUTCOME_PHASES = frozenset(
    {
        "STRUCTURAL_STARTED",
        "DEVELOPMENT_STARTED",
        "DEVELOPMENT_GO",
        "SUPPORT_STARTED",
        "SUPPORT_GO",
        "CERT_STARTED",
        "CERT_GO",
        "FINAL_STARTED",
    }
)

_PRODUCTION_ENROLLMENT = object()
_SYNTHETIC_TEST_ENROLLMENT = object()
_STAGE_CAPABILITY_SEAL = object()
_STAGE_VALUE_GRANT_SEAL = object()


class SafeRunnerError(Exception):
    """An allowlisted error whose code is safe to print."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class _StageCallFailure(Exception):
    def __init__(self, descriptor: dict[str, Any]):
        super().__init__("STAGE_CALL_FAILED")
        self.descriptor = descriptor


@dataclass(frozen=True)
class PublicAdvanceResult:
    result: str
    code: str
    stage: str | None
    route: str | None
    terminal: bool
    return_index: int | None
    exit_code: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "runner_protocol_id": RUNNER_PROTOCOL_ID,
            "result": self.result,
            "code": self.code,
            "stage": self.stage,
            "route": self.route,
            "terminal": self.terminal,
            "return_index": self.return_index,
        }


@dataclass(frozen=True)
class StageContext:
    """Private filesystem context supplied only to an enrolled backend."""

    inputs_root: Path
    active_artifact_dir: Path
    prior_artifact_dirs: tuple[Path, ...]
    stage: str
    phase_at_call: str


@dataclass(frozen=True)
class BackendStageResult:
    """A sealed backend result; instances must be minted by the capability."""

    safe_payload: Mapping[str, Any]
    access_receipt: Mapping[str, Any]
    _token: object
    _projected_payload: object | None = None


class Gate1Backend(Protocol):
    backend_protocol_id: str
    backend_mode: str

    def structural(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult: ...

    def development(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult: ...

    def support(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult: ...

    def certification(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult: ...

    def final(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult: ...


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stream_regular_file_sha256(
    path: Path,
    before: os.stat_result,
    *,
    access_code: str,
    mutation_code: str,
) -> tuple[str, int]:
    """Hash a stable regular file without loading a scientific payload into RAM."""

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise SafeRunnerError(access_code) from exc
    digest = hashlib.sha256()
    total = 0
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or opened.st_dev != before.st_dev
            or opened.st_ino != before.st_ino
            or opened.st_size != before.st_size
            or stat.S_IMODE(opened.st_mode) != stat.S_IMODE(before.st_mode)
        ):
            raise SafeRunnerError(mutation_code)
        while True:
            chunk = os.read(descriptor, 8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
        after_open = os.fstat(descriptor)
    except OSError as exc:
        raise SafeRunnerError(access_code) from exc
    finally:
        os.close(descriptor)
    try:
        after_path = path.lstat()
    except OSError as exc:
        raise SafeRunnerError(mutation_code) from exc
    stable_fields = (
        "st_dev",
        "st_ino",
        "st_size",
        "st_mtime_ns",
        "st_mode",
        "st_nlink",
    )
    if total != before.st_size or any(
        getattr(candidate, field) != getattr(before, field)
        for candidate in (after_open, after_path)
        for field in stable_fields
    ):
        raise SafeRunnerError(mutation_code)
    return digest.hexdigest(), total


def _json_clone(value: Any) -> Any:
    try:
        encoded = canonical_json_bytes(value)
    except ContractError as exc:
        raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID") from exc
    if len(encoded) > MAX_SAFE_JSON_BYTES:
        raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID")
    return json.loads(encoded.decode("ascii"))


def _plain_safe_tree(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _plain_safe_tree(item) for key, item in value.items()}
    if type(value) is tuple:
        return [_plain_safe_tree(item) for item in value]
    return value


def _consume_safe_projected_payload(
    stage: str, projected_payload: object
) -> dict[str, Any]:
    """Revalidate one exact sealed projector envelope and copy only its safe row."""

    try:
        from EXECUTION.safe_payload_projector import (
            SafeCertificationPayload,
            SafeFinalPayload,
            SafeSupportPayload,
            validate_safe_certification_payload,
            validate_safe_final_payload,
            validate_safe_support_payload,
        )

        if stage == "SUPPORT":
            if type(projected_payload) is not SafeSupportPayload:
                raise SafeRunnerError("BACKEND_SAFE_PROJECTION_INVALID")
            validate_safe_support_payload(projected_payload)
            return {
                "support": _json_clone(
                    _plain_safe_tree(projected_payload.support)
                )
            }
        if stage == "CERTIFICATION":
            if type(projected_payload) is not SafeCertificationPayload:
                raise SafeRunnerError("BACKEND_SAFE_PROJECTION_INVALID")
            validate_safe_certification_payload(projected_payload)
            return {
                "certification": _json_clone(
                    _plain_safe_tree(projected_payload.certification)
                )
            }
        if stage == "FINAL":
            if type(projected_payload) is not SafeFinalPayload:
                raise SafeRunnerError("BACKEND_SAFE_PROJECTION_INVALID")
            validate_safe_final_payload(projected_payload)
            return {
                "final": _json_clone(_plain_safe_tree(projected_payload.final))
            }
        raise SafeRunnerError("BACKEND_SAFE_PROJECTION_FORBIDDEN")
    except SafeRunnerError:
        raise
    except Exception:
        raise SafeRunnerError("BACKEND_SAFE_PROJECTION_INVALID") from None


def _exact_keys(value: Any, keys: set[str], code: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != keys:
        raise SafeRunnerError(code)
    return value


def _regular_file(path: Path, mode: int | None = None) -> os.stat_result:
    try:
        info = path.lstat()
    except OSError as exc:
        raise SafeRunnerError("PRIVATE_STATE_ACCESS_INVALID") from exc
    if path.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise SafeRunnerError("PRIVATE_STATE_FILE_INVALID")
    if mode is not None and stat.S_IMODE(info.st_mode) != mode:
        raise SafeRunnerError("PRIVATE_STATE_PERMISSION_INVALID")
    return info


def _exact_directory(path: Path, mode: int | None = None) -> os.stat_result:
    try:
        info = path.lstat()
    except OSError as exc:
        raise SafeRunnerError("PRIVATE_STATE_ACCESS_INVALID") from exc
    if path.is_symlink() or not stat.S_ISDIR(info.st_mode):
        raise SafeRunnerError("PRIVATE_STATE_DIRECTORY_INVALID")
    if mode is not None and stat.S_IMODE(info.st_mode) != mode:
        raise SafeRunnerError("PRIVATE_STATE_PERMISSION_INVALID")
    return info


def _read_canonical_json(path: Path, *, mode: int = 0o600) -> dict[str, Any]:
    info = _regular_file(path, mode)
    if info.st_size > MAX_SAFE_JSON_BYTES:
        raise SafeRunnerError("PRIVATE_STATE_JSON_INVALID")
    try:
        data = path.read_bytes()
        value = json.loads(data.decode("ascii"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafeRunnerError("PRIVATE_STATE_JSON_INVALID") from exc
    if type(value) is not dict or canonical_json_bytes(value) != data:
        raise SafeRunnerError("PRIVATE_STATE_JSON_INVALID")
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_once(path: Path, data: bytes, mode: int) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, mode)
    try:
        total = 0
        while total < len(data):
            total += os.write(descriptor, data[total:])
        os.fsync(descriptor)
    except BaseException:
        os.close(descriptor)
        raise
    else:
        os.close(descriptor)
    _fsync_directory(path.parent)


def _atomic_replace(path: Path, data: bytes, mode: int) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        os.fchmod(descriptor, mode)
        total = 0
        while total < len(data):
            total += os.write(descriptor, data[total:])
        os.fsync(descriptor)
        os.close(descriptor)
        os.replace(temporary_path, path)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        try:
            temporary_path.unlink()
        except OSError:
            pass
        raise


def _package_tree_digest(package_root: Path) -> str:
    """Hash immutable package paths, bytes, types and permission bits."""

    _exact_directory(package_root)
    records: list[dict[str, Any]] = [
        {
            "kind": "directory",
            "mode": stat.S_IMODE(package_root.lstat().st_mode),
            "path": ".",
        }
    ]

    def visit(directory: Path, relative: Path) -> None:
        try:
            entries = sorted(
                os.scandir(directory), key=lambda entry: entry.name.encode("utf-8")
            )
        except OSError as exc:
            raise SafeRunnerError("PACKAGE_ACCESS_INVALID") from exc
        for entry in entries:
            if relative == Path(".") and entry.name in {
                RUNTIME_NAME,
                OUTBOX_NAME,
                "INPUTS",
            }:
                continue
            child = Path(entry.path)
            child_relative = (
                relative / entry.name if relative != Path(".") else Path(entry.name)
            )
            try:
                info = child.lstat()
            except OSError as exc:
                raise SafeRunnerError("PACKAGE_ACCESS_INVALID") from exc
            path_text = child_relative.as_posix()
            if stat.S_ISLNK(info.st_mode):
                raise SafeRunnerError("PACKAGE_SYMLINK_FORBIDDEN")
            if stat.S_ISDIR(info.st_mode):
                records.append(
                    {
                        "kind": "directory",
                        "mode": stat.S_IMODE(info.st_mode),
                        "path": path_text,
                    }
                )
                visit(child, child_relative)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                digest, size = _stream_regular_file_sha256(
                    child,
                    info,
                    access_code="PACKAGE_ACCESS_INVALID",
                    mutation_code="PACKAGE_MUTATED_DURING_HASH",
                )
                records.append(
                    {
                        "kind": "file",
                        "mode": stat.S_IMODE(info.st_mode),
                        "path": path_text,
                        "sha256": digest,
                        "size": size,
                    }
                )
            else:
                raise SafeRunnerError("PACKAGE_ENTRY_INVALID")

    visit(package_root, Path("."))
    return _sha256(
        canonical_json_bytes(
            {"entries": records, "runner_protocol_id": RUNNER_PROTOCOL_ID}
        )
    )


def _inputs_tree_digest(inputs_root: Path) -> str:
    """Hash the mutable-until-GO input tree without decoding source contents."""

    _exact_directory(inputs_root)
    records: list[dict[str, Any]] = []

    def visit(directory: Path, relative: Path) -> None:
        try:
            entries = sorted(
                os.scandir(directory), key=lambda entry: entry.name.encode("utf-8")
            )
        except OSError as exc:
            raise SafeRunnerError("INPUTS_ACCESS_INVALID") from exc
        for entry in entries:
            child = Path(entry.path)
            child_relative = relative / entry.name
            try:
                info = child.lstat()
            except OSError as exc:
                raise SafeRunnerError("INPUTS_ACCESS_INVALID") from exc
            path_text = child_relative.as_posix()
            if stat.S_ISLNK(info.st_mode):
                raise SafeRunnerError("INPUTS_SYMLINK_FORBIDDEN")
            if stat.S_ISDIR(info.st_mode):
                records.append(
                    {
                        "kind": "directory",
                        "mode": stat.S_IMODE(info.st_mode),
                        "path": path_text,
                    }
                )
                visit(child, child_relative)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                digest, size = _stream_regular_file_sha256(
                    child,
                    info,
                    access_code="INPUTS_ACCESS_INVALID",
                    mutation_code="INPUTS_MUTATED_DURING_HASH",
                )
                records.append(
                    {
                        "kind": "file",
                        "mode": stat.S_IMODE(info.st_mode),
                        "path": path_text,
                        "sha256": digest,
                        "size": size,
                    }
                )
            else:
                raise SafeRunnerError("INPUTS_ENTRY_INVALID")

    visit(inputs_root, Path("."))
    return _sha256(canonical_json_bytes({"entries": records}))


def _artifact_tree_digest(path: Path, *, sealed: bool) -> str:
    directory_mode = 0o500 if sealed else 0o700
    file_mode = 0o400 if sealed else 0o600
    _exact_directory(path, directory_mode)
    records: list[dict[str, Any]] = []

    def visit(directory: Path, relative: Path) -> None:
        entries = sorted(
            os.scandir(directory), key=lambda entry: entry.name.encode("utf-8")
        )
        for entry in entries:
            child = Path(entry.path)
            info = child.lstat()
            rel = (relative / entry.name).as_posix()
            if child.is_symlink():
                raise SafeRunnerError("PRIVATE_ARTIFACT_LINK_FORBIDDEN")
            if stat.S_ISDIR(info.st_mode):
                if stat.S_IMODE(info.st_mode) != directory_mode:
                    raise SafeRunnerError("PRIVATE_ARTIFACT_PERMISSION_INVALID")
                records.append(
                    {"kind": "directory", "mode": directory_mode, "path": rel}
                )
                visit(child, relative / entry.name)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                if stat.S_IMODE(info.st_mode) != file_mode:
                    raise SafeRunnerError("PRIVATE_ARTIFACT_PERMISSION_INVALID")
                digest, size = _stream_regular_file_sha256(
                    child,
                    info,
                    access_code="PRIVATE_ARTIFACT_ACCESS_INVALID",
                    mutation_code="PRIVATE_ARTIFACT_MUTATED_DURING_HASH",
                )
                records.append(
                    {
                        "kind": "file",
                        "mode": file_mode,
                        "path": rel,
                        "sha256": digest,
                        "size": size,
                    }
                )
            else:
                raise SafeRunnerError("PRIVATE_ARTIFACT_ENTRY_INVALID")

    visit(path, Path("."))
    return _sha256(canonical_json_bytes({"entries": records}))


def _seal_artifact_tree(path: Path) -> str:
    _exact_directory(path, 0o700)
    directories: list[Path] = []
    for directory, names, files in os.walk(path, topdown=True, followlinks=False):
        current = Path(directory)
        directories.append(current)
        for name in names:
            child = current / name
            info = child.lstat()
            if child.is_symlink() or not stat.S_ISDIR(info.st_mode):
                raise SafeRunnerError("PRIVATE_ARTIFACT_LINK_FORBIDDEN")
        for name in files:
            child = current / name
            info = child.lstat()
            if (
                child.is_symlink()
                or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
            ):
                raise SafeRunnerError("PRIVATE_ARTIFACT_ENTRY_INVALID")
            # Avoid a no-op chmod: on supported filesystems it still changes
            # ctime and would invalidate an already-sealed GCTX identity.
            if stat.S_IMODE(info.st_mode) != 0o400:
                os.chmod(child, 0o400)
    for directory in sorted(
        directories, key=lambda item: len(item.parts), reverse=True
    ):
        os.chmod(directory, 0o500)
    return _artifact_tree_digest(path, sealed=True)


@contextmanager
def _capture_backend_streams(active_artifact_dir: Path):
    """Keep backend stdout/stderr private and restore runner descriptors exactly."""

    stdout_path = active_artifact_dir / "BACKEND_STDOUT.bin"
    stderr_path = active_artifact_dir / "BACKEND_STDERR.bin"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    stdout_capture = os.open(stdout_path, flags, 0o600)
    try:
        stderr_capture = os.open(stderr_path, flags, 0o600)
    except BaseException:
        os.close(stdout_capture)
        raise
    saved_stdout = os.dup(1)
    saved_stderr = os.dup(2)
    try:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os.dup2(stdout_capture, 1)
        os.dup2(stderr_capture, 2)
        with (
            os.fdopen(
                os.dup(stdout_capture), "w", encoding="utf-8", closefd=True
            ) as stdout_text,
            os.fdopen(
                os.dup(stderr_capture), "w", encoding="utf-8", closefd=True
            ) as stderr_text,
            redirect_stdout(stdout_text),
            redirect_stderr(stderr_text),
        ):
            yield
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)
        os.close(stdout_capture)
        os.close(stderr_capture)


class _StageLease:
    """Mutable lifetime shared by a stage capability and every issued grant."""

    __slots__ = ("accessed", "active", "allowed", "enrollment", "issued", "token")

    def __init__(
        self,
        token: object,
        allowed: frozenset[tuple[str, str]],
        enrollment: object,
    ):
        self.active = True
        self.token = token
        self.allowed = allowed
        self.enrollment = enrollment
        self.issued: set[tuple[str, str]] = set()
        self.accessed: set[tuple[str, str]] = set()

    def issue(self, token: object, partition: str, timepoint: str) -> None:
        pair = (partition, timepoint)
        if (
            not self.active
            or token is not self.token
            or pair not in self.allowed
            or pair in self.issued
            or pair in self.accessed
        ):
            raise SafeRunnerError("STAGE_ACCESS_FORBIDDEN")
        self.issued.add(pair)

    def record_consumed(
        self, token: object, partition: str, timepoint: str
    ) -> None:
        pair = (partition, timepoint)
        if (
            not self.active
            or token is not self.token
            or pair not in self.issued
            or pair in self.accessed
        ):
            raise SafeRunnerError("STAGE_VALUE_GRANT_INVALID")
        self.accessed.add(pair)

    def mark_nonvalue(self, token: object, partition: str, timepoint: str) -> None:
        pair = (partition, timepoint)
        if (
            not self.active
            or token is not self.token
            or partition != "GLOBAL"
            or pair not in self.allowed
            or pair in self.accessed
        ):
            raise SafeRunnerError("STAGE_ACCESS_FORBIDDEN")
        self.accessed.add(pair)

    def mark_synthetic(self, token: object, partition: str, timepoint: str) -> None:
        pair = (partition, timepoint)
        if (
            self.enrollment is not _SYNTHETIC_TEST_ENROLLMENT
            or not self.active
            or token is not self.token
            or pair not in self.allowed
            or pair in self.accessed
        ):
            raise SafeRunnerError("STAGE_ACCESS_FORBIDDEN")
        self.accessed.add(pair)


class StageValueGrant:
    """Opaque one-use authority for one exact numeric partition/timepoint read."""

    __slots__ = (
        "_consumed",
        "_enrollment",
        "_frame_sha256",
        "_head_sha256",
        "_invocation",
        "_lease",
        "_package_sha256",
        "_partition",
        "_provenance",
        "_seal",
        "_source_sha256",
        "_stage",
        "_timepoint",
        "_token",
    )

    def __init__(
        self,
        *,
        stage: str,
        invocation: int,
        package_sha256: str,
        head_sha256: str,
        partition: str,
        timepoint: str,
        frame_sha256: str,
        source_sha256: str,
        provenance: str,
        enrollment: object,
        lease: _StageLease,
        token: object,
        _seal: object | None = None,
    ):
        if (
            _seal is not _STAGE_VALUE_GRANT_SEAL
            or enrollment not in {_PRODUCTION_ENROLLMENT, _SYNTHETIC_TEST_ENROLLMENT}
            or type(lease) is not _StageLease
            or lease.token is not token
            or not lease.active
        ):
            raise SafeRunnerError("STAGE_VALUE_GRANT_INVALID")
        self._stage = stage
        self._invocation = invocation
        self._package_sha256 = package_sha256
        self._head_sha256 = head_sha256
        self._partition = partition
        self._timepoint = timepoint
        self._frame_sha256 = frame_sha256
        self._source_sha256 = source_sha256
        self._provenance = provenance
        self._enrollment = enrollment
        self._lease = lease
        self._token = token
        self._seal = _seal
        self._consumed = False

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise SafeRunnerError("STAGE_VALUE_GRANT_INVALID")
        object.__setattr__(self, name, value)

    @property
    def partition(self) -> str:
        return self._partition

    @property
    def timepoint(self) -> str:
        return self._timepoint

    @property
    def stage(self) -> str:
        return self._stage

    def __repr__(self) -> str:
        return (
            "StageValueGrant("
            f"stage={self._stage!r}, partition={self._partition!r}, "
            f"timepoint={self._timepoint!r}, sealed=True)"
        )

    def _consume(
        self,
        *,
        partition: str,
        timepoint: str,
        frame_sha256: str,
        source_sha256: str,
        provenance: str,
    ) -> tuple[str, str, str]:
        if (
            self._seal is not _STAGE_VALUE_GRANT_SEAL
            or self._lease.token is not self._token
            or not self._lease.active
        ):
            raise SafeRunnerError("STAGE_VALUE_GRANT_INVALID")
        if self._consumed:
            raise SafeRunnerError("STAGE_VALUE_GRANT_REPLAYED")
        # A failed binding attempt also burns the authority; it cannot be probed.
        object.__setattr__(self, "_consumed", True)
        if (
            partition != self._partition
            or timepoint != self._timepoint
            or frame_sha256 != self._frame_sha256
            or source_sha256 != self._source_sha256
            or provenance != self._provenance
        ):
            raise SafeRunnerError("STAGE_VALUE_GRANT_BINDING_MISMATCH")
        self._lease.record_consumed(
            self._token, self._partition, self._timepoint
        )
        return self._stage, self._partition, self._timepoint


def _binding_sha256(value: Any) -> bool:
    return _is_hash(value) and value != "0" * 64


def _consume_gate1_value_grant(
    grant: object,
    *,
    partition: str,
    timepoint: str,
    frame_sha256: str,
    source_sha256: str,
    provenance: str,
) -> tuple[str, str, str]:
    """Internal verifier used lazily by gate1lib numeric readers."""

    if type(grant) is not StageValueGrant:
        raise SafeRunnerError("STAGE_VALUE_GRANT_INVALID")
    return grant._consume(
        partition=partition,
        timepoint=timepoint,
        frame_sha256=frame_sha256,
        source_sha256=source_sha256,
        provenance=provenance,
    )


class StageAccessCapability:
    """One-use capability restricted to the frozen stage access matrix."""

    __slots__ = (
        "_allowed",
        "_bound_frame_sha256",
        "_bound_source_sha256",
        "_enrollment",
        "_expected_source_sha256",
        "_head_sha256",
        "_issued_grants",
        "_invocation",
        "_lease",
        "_package_sha256",
        "_sealed",
        "_sealed_result",
        "_stage",
        "_token",
    )

    def __init__(
        self,
        stage: str,
        invocation: int,
        package_sha256: str,
        head_sha256: str,
        *,
        expected_source_sha256: str | None = None,
        _enrollment: object | None = None,
        _seal: object | None = None,
    ):
        if (
            _seal is not _STAGE_CAPABILITY_SEAL
            or _enrollment not in {_PRODUCTION_ENROLLMENT, _SYNTHETIC_TEST_ENROLLMENT}
            or stage not in _ACCESS_POLICY
            or type(invocation) is not int
            or invocation < 1
            or not _binding_sha256(package_sha256)
            or not _binding_sha256(head_sha256)
            or (
                expected_source_sha256 is not None
                and not _binding_sha256(expected_source_sha256)
            )
        ):
            raise SafeRunnerError("STAGE_ACCESS_POLICY_INVALID")
        self._stage = stage
        self._invocation = invocation
        self._package_sha256 = package_sha256
        self._head_sha256 = head_sha256
        self._enrollment = _enrollment
        self._expected_source_sha256 = expected_source_sha256
        self._bound_frame_sha256: str | None = None
        self._bound_source_sha256: str | None = None
        self._allowed = frozenset(_ACCESS_POLICY[stage])
        self._issued_grants: list[StageValueGrant] = []
        self._sealed = False
        self._sealed_result: BackendStageResult | None = None
        self._token = object()
        self._lease = _StageLease(self._token, self._allowed, self._enrollment)

    @property
    def stage(self) -> str:
        return self._stage

    @property
    def allowed_access(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self._allowed))

    def claim(self, partition: str, timepoint: str) -> None:
        del partition, timepoint
        raise SafeRunnerError("STAGE_ACCESS_DIRECT_CLAIM_FORBIDDEN")

    def mark_structural_nonvalue_access(
        self, partition: str, timepoint: str
    ) -> None:
        if self._sealed or self._stage != "STRUCTURAL":
            raise SafeRunnerError("STAGE_ACCESS_FORBIDDEN")
        self._lease.mark_nonvalue(self._token, partition, timepoint)

    def mark_nonvalue_access(self, partition: str, timepoint: str) -> None:
        """Record one policy-listed global, non-numeric access exactly once."""

        if self._sealed:
            raise SafeRunnerError("STAGE_ACCESS_FORBIDDEN")
        self._lease.mark_nonvalue(self._token, partition, timepoint)

    def _claim_for_synthetic_test(self, partition: str, timepoint: str) -> None:
        if self._sealed:
            raise SafeRunnerError("STAGE_ACCESS_FORBIDDEN")
        self._lease.mark_synthetic(self._token, partition, timepoint)

    @property
    def _private_bound_source_sha256(self) -> str | None:
        return self._bound_source_sha256

    def _bind_source_manifest_for_synthetic_test(self, digest: str) -> None:
        if (
            self._enrollment is not _SYNTHETIC_TEST_ENROLLMENT
            or self._sealed
            or not _binding_sha256(digest)
        ):
            raise SafeRunnerError("STAGE_VALUE_GRANT_PROVENANCE_MISMATCH")
        if self._expected_source_sha256 not in {None, digest}:
            raise SafeRunnerError("STAGE_VALUE_GRANT_SOURCE_MISMATCH")
        if self._bound_source_sha256 not in {None, digest}:
            raise SafeRunnerError("STAGE_VALUE_GRANT_SOURCE_MISMATCH")
        self._bound_source_sha256 = digest

    def _issue_value_grant_from_frame(
        self, frame: object, *, partition: str, timepoint: str
    ) -> StageValueGrant:
        """Derive a grant from a sealed frame; no caller-supplied digests exist."""

        if self._sealed:
            raise SafeRunnerError("STAGE_ACCESS_FORBIDDEN")
        try:
            from gate1lib import frame_builder as frame_module
        except Exception as exc:
            raise SafeRunnerError("STAGE_VALUE_GRANT_INVALID") from exc
        if (
            type(frame) is not frame_module.PrivateRetainedFrame
            or frame._seal is not frame_module._FRAME_SEAL
        ):
            raise SafeRunnerError("STAGE_VALUE_GRANT_FRAME_INVALID")
        provenance = (
            "OFFICIAL" if frame.plan_binding is not None else "SYNTHETIC_TEST_ONLY"
        )
        if (
            self._enrollment is _PRODUCTION_ENROLLMENT
            and provenance != "OFFICIAL"
        ) or (
            self._enrollment is _SYNTHETIC_TEST_ENROLLMENT
            and provenance != "SYNTHETIC_TEST_ONLY"
        ):
            raise SafeRunnerError("STAGE_VALUE_GRANT_PROVENANCE_MISMATCH")
        if not _binding_sha256(frame.retained_frame_sha256) or not _binding_sha256(
            frame.source_manifest_sha256
        ):
            raise SafeRunnerError("STAGE_VALUE_GRANT_FRAME_INVALID")
        if self._expected_source_sha256 not in {
            None,
            frame.source_manifest_sha256,
        }:
            raise SafeRunnerError("STAGE_VALUE_GRANT_SOURCE_MISMATCH")
        if self._bound_source_sha256 not in {
            None,
            frame.source_manifest_sha256,
        } or self._bound_frame_sha256 not in {
            None,
            frame.retained_frame_sha256,
        }:
            raise SafeRunnerError("STAGE_VALUE_GRANT_FRAME_MISMATCH")
        self._bound_source_sha256 = frame.source_manifest_sha256
        self._bound_frame_sha256 = frame.retained_frame_sha256
        self._lease.issue(self._token, partition, timepoint)
        grant = StageValueGrant(
            stage=self._stage,
            invocation=self._invocation,
            package_sha256=self._package_sha256,
            head_sha256=self._head_sha256,
            partition=partition,
            timepoint=timepoint,
            frame_sha256=frame.retained_frame_sha256,
            source_sha256=frame.source_manifest_sha256,
            provenance=provenance,
            enrollment=self._enrollment,
            lease=self._lease,
            token=self._token,
            _seal=_STAGE_VALUE_GRANT_SEAL,
        )
        self._issued_grants.append(grant)
        return grant

    def _mint_model_binding_pair_from_frame(
        self,
        frame: object,
        *,
        partition: str,
        frame_kind: str,
        use_scope: str,
        preoutcome_registry_sha256: str | None = None,
    ) -> object:
        """Mint model bindings only through this live engine capability.

        The concrete authority lives in ``frame_state_authority`` so the model
        layer never has a caller-controlled registration seam.  Importing it
        lazily also keeps the state engine independent of the scientific
        implementation at module load time.
        """

        if self._sealed or not self._lease.active:
            raise SafeRunnerError("STAGE_MODEL_BINDING_FORBIDDEN")
        try:
            from EXECUTION.frame_state_authority import (
                _mint_official_model_binding_pair,
            )

            return _mint_official_model_binding_pair(
                frame,
                self,
                partition=partition,
                frame_kind=frame_kind,
                use_scope=use_scope,
                preoutcome_registry_sha256=preoutcome_registry_sha256,
            )
        except SafeRunnerError:
            raise
        except Exception as exc:
            raise SafeRunnerError("STAGE_MODEL_BINDING_INVALID") from exc

    def _seal_result(
        self,
        payload: dict[str, Any],
        projected_payload: object | None,
    ) -> BackendStageResult:
        if self._sealed:
            raise SafeRunnerError("STAGE_CAPABILITY_REUSED")
        if any(not grant._consumed for grant in self._issued_grants):
            raise SafeRunnerError("STAGE_VALUE_GRANT_UNCONSUMED")
        self._sealed = True
        self._lease.active = False
        receipt = self._receipt()
        result = BackendStageResult(
            MappingProxyType(payload),
            MappingProxyType(receipt),
            self._token,
            projected_payload,
        )
        self._sealed_result = result
        return result

    def seal(self, safe_payload: Mapping[str, Any]) -> BackendStageResult:
        """Seal STRUCTURAL/DEVELOPMENT state-owned safe mappings only."""

        if self._stage not in {"STRUCTURAL", "DEVELOPMENT"}:
            self._invalidate_after_stage_failure()
            raise SafeRunnerError("BACKEND_SAFE_PROJECTION_REQUIRED")
        payload = _json_clone(dict(safe_payload))
        return self._seal_result(payload, None)

    def seal_projected_payload(
        self, projected_payload: object
    ) -> BackendStageResult:
        """Seal one exact SUPPORT/CERT/FINAL projector envelope.

        Validation happens before the result is minted and is repeated when
        the state engine consumes that exact result object.
        """

        if self._stage not in {"SUPPORT", "CERTIFICATION", "FINAL"}:
            self._invalidate_after_stage_failure()
            raise SafeRunnerError("BACKEND_SAFE_PROJECTION_FORBIDDEN")
        try:
            payload = _consume_safe_projected_payload(
                self._stage, projected_payload
            )
        except Exception:
            self._invalidate_after_stage_failure()
            raise
        return self._seal_result(payload, projected_payload)

    def _invalidate_after_stage_failure(self) -> None:
        """Revoke every grant/model token when the backend call does not commit."""

        self._sealed = True
        self._lease.active = False

    def _receipt(self) -> dict[str, Any]:
        return {
            "runner_protocol_id": RUNNER_PROTOCOL_ID,
            "stage": self._stage,
            "invocation": self._invocation,
            "package_sha256": self._package_sha256,
            "pre_stage_head_sha256": self._head_sha256,
            "allowed_access": [
                {"partition": partition, "timepoint": timepoint}
                for partition, timepoint in sorted(self._allowed)
            ],
            "accessed": [
                {"partition": partition, "timepoint": timepoint}
                for partition, timepoint in sorted(self._lease.accessed)
            ],
            "private_artifact_sha256": None,
        }

    def _verify_result(
        self, result: BackendStageResult
    ) -> tuple[dict[str, Any], dict[str, Any], object | None]:
        if (
            type(result) is not BackendStageResult
            or result is not self._sealed_result
            or result._token is not self._token
            or not self._sealed
        ):
            raise SafeRunnerError("BACKEND_CAPABILITY_TOKEN_INVALID")
        payload = _json_clone(dict(result.safe_payload))
        receipt = _json_clone(dict(result.access_receipt))
        expected = self._receipt()
        if receipt != expected:
            raise SafeRunnerError("BACKEND_ACCESS_RECEIPT_INVALID")
        if result._projected_payload is None:
            if self._stage not in {"STRUCTURAL", "DEVELOPMENT"}:
                raise SafeRunnerError("BACKEND_SAFE_PROJECTION_REQUIRED")
        else:
            projected = _consume_safe_projected_payload(
                self._stage, result._projected_payload
            )
            if projected != payload:
                raise SafeRunnerError("BACKEND_SAFE_PROJECTION_INVALID")
        return payload, receipt, result._projected_payload


def _mint_synthetic_stage_access_capability_for_test(
    stage: str,
) -> StageAccessCapability:
    """Private test seam minting the same sealed capability type as the engine."""

    return StageAccessCapability(
        stage,
        1,
        hashlib.sha256(b"synthetic-package").hexdigest(),
        hashlib.sha256(b"synthetic-ledger-head").hexdigest(),
        _enrollment=_SYNTHETIC_TEST_ENROLLMENT,
        _seal=_STAGE_CAPABILITY_SEAL,
    )


def _pristine_development() -> dict[str, Any]:
    return {
        "split_and_crossfit_check": None,
        "numerical_environment_check": None,
        "numerical_contract_check": None,
        "development_m_frame_check": None,
        "rule_freeze_status": "NOT_REACHED",
        "screen_summary": {key: None for key in SCREEN_KEYS},
        "artifact_hashes": {key: None for key in DEVELOPMENT_HASH_KEYS},
    }


def _pristine_support() -> dict[str, Any]:
    return {
        "CERTIFICATION": {key: None for key in SUPPORT_FIELDS},
        "FINAL_LOCK": {key: None for key in SUPPORT_FIELDS},
        "artifact_hashes": {key: None for key in SUPPORT_HASH_KEYS},
    }


def _pristine_outcome(partition: str) -> dict[str, Any]:
    if partition not in {"CERTIFICATION", "FINAL_LOCK"}:
        raise SafeRunnerError("PRIVATE_STATE_SCHEMA_INVALID")
    return {
        "partition": partition,
        "frame_kind": "PRIMARY",
        "committed_primary_registry_sha256": None,
        "evaluation_artifact_sha256": None,
        "evaluated_components": None,
        "activated_components": None,
        "selected_primary_episodes": None,
        "selected_unevaluable_primary_episodes": None,
        "fdp_ucb": None,
        "value_lcb": None,
        "twelve_group_diagnostics": {key: None for key in DIAGNOSTIC_KEYS},
    }


def _not_reached_registry() -> dict[str, str]:
    return {key: "NOT_REACHED" for key in METHOD_KEYS}


def _initial_aggregate() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "stage": "STRUCTURAL",
        "structural": {
            "source_checks": {key: None for key in SOURCE_KEYS},
            "representation_check": None,
            "mapping_check": None,
            "custody_check": None,
            "estimand_scope": ESTIMAND_SCOPE,
            "primary_totals": {
                "components": None,
                "direct_ids": None,
                "episodes": None,
            },
            "excluded_xz_without_m": {
                "components": None,
                "direct_ids": None,
                "episodes": None,
                "overlap_with_primary_components": None,
                "overlap_with_primary_direct_ids": None,
                "cross_source_candidate_inventory_direct_ids": None,
                "signature_only_direct_ids": None,
                "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
                "identifiers_returned": False,
                "partitioned": False,
                "action_authorized": False,
                "registry_authorized": False,
                "sensitivity_authorized": False,
            },
            "missing_only_generalization": MISSING_ONLY_GENERALIZATION,
            "partitions": {
                partition: {
                    "components": None,
                    "primary_episodes": None,
                    "nonpositive_dose_count": None,
                }
                for partition in PARTITIONS
            },
        },
        "development": _pristine_development(),
        "support": _pristine_support(),
        "certification": _pristine_outcome("CERTIFICATION"),
        "final": _pristine_outcome("FINAL_LOCK"),
        "baseline_registry": _not_reached_registry(),
        "comparator_interpretation": "DESCRIPTIVE_ONLY_NO_ALGORITHMIC_SUPERIORITY_CERTIFIED",
    }


def _initial_state(package_sha256: str) -> dict[str, Any]:
    return {
        "phase": "INIT",
        "advance_invocation_count": 0,
        "package_sha256": package_sha256,
        "source_manifest_sha256": None,
        "inputs_tree_sha256": None,
        "aggregate": _initial_aggregate(),
        "receipts": [],
        "returns": [],
        "failure_code": None,
    }


def _validate_state_shape(state: Any, package_sha256: str) -> dict[str, Any]:
    obj = _exact_keys(
        state,
        {
            "phase",
            "advance_invocation_count",
            "package_sha256",
            "source_manifest_sha256",
            "inputs_tree_sha256",
            "aggregate",
            "receipts",
            "returns",
            "failure_code",
        },
        "PRIVATE_STATE_SCHEMA_INVALID",
    )
    if obj["phase"] not in PHASES or obj["package_sha256"] != package_sha256:
        raise SafeRunnerError("PRIVATE_STATE_SCHEMA_INVALID")
    if (
        type(obj["advance_invocation_count"]) is not int
        or not 0 <= obj["advance_invocation_count"] <= MAX_ADVANCE_INVOCATIONS
    ):
        raise SafeRunnerError("PRIVATE_STATE_SCHEMA_INVALID")
    if (
        type(obj["aggregate"]) is not dict
        or type(obj["receipts"]) is not list
        or type(obj["returns"]) is not list
    ):
        raise SafeRunnerError("PRIVATE_STATE_SCHEMA_INVALID")
    source_manifest = obj["source_manifest_sha256"]
    inputs_tree = obj["inputs_tree_sha256"]
    if (source_manifest is None) != (inputs_tree is None) or (
        source_manifest is not None
        and (
            not _binding_sha256(source_manifest)
            or not _binding_sha256(inputs_tree)
        )
    ):
        raise SafeRunnerError("PRIVATE_STATE_SCHEMA_INVALID")
    if obj["failure_code"] is not None and (
        type(obj["failure_code"]) is not str
        or obj["failure_code"] not in _FAILURE_CODES
    ):
        raise SafeRunnerError("PRIVATE_STATE_SCHEMA_INVALID")
    previous_invocation = 0
    for descriptor in obj["receipts"]:
        row = _exact_keys(
            descriptor,
            {
                "invocation",
                "stage",
                "receipt_sha256",
                "artifact_dir",
                "artifact_sha256",
            },
            "PRIVATE_STATE_SCHEMA_INVALID",
        )
        if (
            type(row["invocation"]) is not int
            or row["invocation"] != previous_invocation + 1
            or row["stage"] not in STAGES
            or not _is_hash(row["receipt_sha256"])
            or not _is_hash(row["artifact_sha256"])
            or row["artifact_dir"] != f"R{row['invocation']:06d}_{row['stage']}"
        ):
            raise SafeRunnerError("PRIVATE_STATE_SCHEMA_INVALID")
        previous_invocation = row["invocation"]
    previous_return = 0
    for descriptor in obj["returns"]:
        row = _exact_keys(
            descriptor,
            {"index", "stage", "route", "bundle_sha256"},
            "PRIVATE_STATE_SCHEMA_INVALID",
        )
        if (
            type(row["index"]) is not int
            or row["index"] != previous_return + 1
            or type(row["stage"]) is not str
            or type(row["route"]) is not str
            or not _is_hash(row["bundle_sha256"])
        ):
            raise SafeRunnerError("PRIVATE_STATE_SCHEMA_INVALID")
        previous_return = row["index"]
    return obj


def _is_hash(value: Any) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


_FAILURE_CODES = frozenset(
    {
        "STRUCTURAL_EXECUTION_FAILED",
        "DEVELOPMENT_EXECUTION_FAILED",
        "SUPPORT_EXECUTION_FAILED",
        "CERTIFICATION_EXECUTION_FAILED",
        "FINAL_EXECUTION_FAILED",
        "INFLIGHT_STATE_NOT_REPLAYABLE",
        "BACKEND_RESULT_INVALID",
        "RETURN_PROJECTION_FAILED",
    }
)


_ADVANCE_CLAIM_EVENTS = frozenset(
    {"STRUCTURAL_STARTED", "DEVELOPMENT_STARTED"}
)


def _validate_advance_counter_transition(
    previous: Mapping[str, Any] | None,
    current: Mapping[str, Any],
    event: str,
) -> None:
    """Bind each accepted command invocation to one immutable ledger edge."""

    current_count = current["advance_invocation_count"]
    if previous is None:
        if event != "INITIALIZED" or current_count != 0:
            raise SafeRunnerError("PRIVATE_INVOCATION_COUNTER_INVALID")
        return

    previous_count = previous["advance_invocation_count"]
    expected_delta = 1 if event in _ADVANCE_CLAIM_EVENTS else 0
    if current_count - previous_count != expected_delta:
        raise SafeRunnerError("PRIVATE_INVOCATION_COUNTER_INVALID")
    if event == "STRUCTURAL_STARTED" and (
        previous_count != 0
        or previous["phase"] != "INIT"
        or current_count != 1
        or current["phase"] != "STRUCTURAL_STARTED"
    ):
        raise SafeRunnerError("PRIVATE_INVOCATION_COUNTER_INVALID")
    if event == "DEVELOPMENT_STARTED" and (
        previous_count != 1
        or previous["phase"] != "STRUCTURAL_GO"
        or current_count != MAX_ADVANCE_INVOCATIONS
        or current["phase"] != "DEVELOPMENT_STARTED"
    ):
        raise SafeRunnerError("PRIVATE_INVOCATION_COUNTER_INVALID")


class _PrivateStore:
    def __init__(self, package_root: Path):
        self.package_root = package_root
        self.runtime = package_root / RUNTIME_NAME
        self.ledger = self.runtime / "ledger"
        self.receipts = self.runtime / "receipts"
        self.artifacts = self.runtime / "artifacts"
        self.staging = self.runtime / "staging"
        self.outbox_guards = self.runtime / "outbox_guards"
        self.quarantine = self.runtime / "quarantine"
        self.head = self.runtime / HEAD_NAME
        self.outbox = package_root / OUTBOX_NAME
        self.package_sha256 = _package_tree_digest(package_root)
        self.sequence = 0
        self.head_sha256 = "0" * 64
        self.state: dict[str, Any] = {}

    def initialize_or_load(self) -> None:
        """Load only the invocation control plane, never source/outcome artifacts."""

        runtime_exists = self.runtime.exists() or self.runtime.is_symlink()
        outbox_exists = self.outbox.exists() or self.outbox.is_symlink()
        if not runtime_exists:
            if outbox_exists:
                raise SafeRunnerError("ORPHAN_OUTBOX_INVALID")
            self._initialize()
        else:
            self._load()

    def _initialize(self) -> None:
        try:
            self.runtime.mkdir(mode=0o700)
            self.ledger.mkdir(mode=0o700)
            self.receipts.mkdir(mode=0o700)
            self.artifacts.mkdir(mode=0o700)
            self.staging.mkdir(mode=0o700)
            self.outbox_guards.mkdir(mode=0o700)
            self.quarantine.mkdir(mode=0o700)
            self.outbox.mkdir(mode=0o755)
        except OSError as exc:
            raise SafeRunnerError("PRIVATE_STATE_INITIALIZATION_FAILED") from exc
        state = _initial_state(self.package_sha256)
        self._append("INITIALIZED", state)
        self._verify_outbox()

    def _load(self) -> None:
        # Value-bearing receipts, artifacts, INPUTS and OUTBOX are deliberately
        # deferred until Gate1Engine accepts an invocation below the durable cap.
        _exact_directory(self.runtime, 0o700)
        for path in (
            self.ledger,
            self.receipts,
            self.artifacts,
            self.staging,
            self.outbox_guards,
            self.quarantine,
        ):
            _exact_directory(path, 0o700)
        _exact_directory(self.outbox, 0o755)
        if any(os.scandir(self.staging)):
            raise SafeRunnerError("PRIVATE_STAGING_NOT_EMPTY")
        if any(os.scandir(self.outbox_guards)):
            raise SafeRunnerError("PRIVATE_OUTBOX_GUARD_NOT_EMPTY")
        head = _read_canonical_json(self.head)
        _exact_keys(
            head,
            {"runner_protocol_id", "sequence", "entry_sha256", "package_sha256"},
            "PRIVATE_HEAD_INVALID",
        )
        if (
            head["runner_protocol_id"] != RUNNER_PROTOCOL_ID
            or type(head["sequence"]) is not int
            or head["sequence"] < 1
            or not _is_hash(head["entry_sha256"])
        ):
            raise SafeRunnerError("PRIVATE_HEAD_INVALID")
        if head["package_sha256"] != self.package_sha256:
            raise SafeRunnerError("PACKAGE_DRIFT")
        try:
            names = sorted(entry.name for entry in os.scandir(self.ledger))
        except OSError as exc:
            raise SafeRunnerError("PRIVATE_LEDGER_INVALID") from exc
        expected_names = [
            f"{sequence:06d}.json" for sequence in range(1, head["sequence"] + 1)
        ]
        if names != expected_names:
            raise SafeRunnerError("PRIVATE_LEDGER_SEQUENCE_INVALID")
        previous = "0" * 64
        previous_state: dict[str, Any] | None = None
        state: dict[str, Any] | None = None
        for sequence, name in enumerate(names, start=1):
            entry = _read_canonical_json(self.ledger / name, mode=0o400)
            body = _exact_keys(
                entry,
                {
                    "runner_protocol_id",
                    "sequence",
                    "event",
                    "previous_sha256",
                    "package_sha256",
                    "state",
                    "entry_sha256",
                },
                "PRIVATE_LEDGER_INVALID",
            )
            claimed = body.pop("entry_sha256")
            computed = _sha256(canonical_json_bytes(body))
            body["entry_sha256"] = claimed
            if (
                body["runner_protocol_id"] != RUNNER_PROTOCOL_ID
                or body["sequence"] != sequence
                or body["event"] not in EVENTS
                or body["previous_sha256"] != previous
                or body["package_sha256"] != self.package_sha256
                or claimed != computed
            ):
                raise SafeRunnerError("PRIVATE_LEDGER_HASH_CHAIN_INVALID")
            state = _validate_state_shape(body["state"], self.package_sha256)
            _validate_advance_counter_transition(
                previous_state, state, body["event"]
            )
            previous_state = state
            previous = claimed
        if previous != head["entry_sha256"] or state is None:
            raise SafeRunnerError("PRIVATE_HEAD_MISMATCH")
        self.sequence = head["sequence"]
        self.head_sha256 = previous
        self.state = _json_clone(state)

    def verify_accepted_advance(self) -> None:
        """Verify value-bearing custody only after command eligibility passes."""

        self._quarantine_uncommitted_artifact_if_inflight()
        self._verify_receipts()
        self._verify_outbox()
        self._verify_bound_inputs()

    def _append(self, event: str, state: dict[str, Any]) -> None:
        if event not in EVENTS:
            raise SafeRunnerError("PRIVATE_EVENT_INVALID")
        normalized = _validate_state_shape(_json_clone(state), self.package_sha256)
        _validate_advance_counter_transition(
            self.state if self.sequence else None,
            normalized,
            event,
        )
        sequence = self.sequence + 1
        body = {
            "runner_protocol_id": RUNNER_PROTOCOL_ID,
            "sequence": sequence,
            "event": event,
            "previous_sha256": self.head_sha256,
            "package_sha256": self.package_sha256,
            "state": normalized,
        }
        entry_sha256 = _sha256(canonical_json_bytes(body))
        entry = dict(body)
        entry["entry_sha256"] = entry_sha256
        _write_once(
            self.ledger / f"{sequence:06d}.json", canonical_json_bytes(entry), 0o400
        )
        head = {
            "runner_protocol_id": RUNNER_PROTOCOL_ID,
            "sequence": sequence,
            "entry_sha256": entry_sha256,
            "package_sha256": self.package_sha256,
        }
        _atomic_replace(self.head, canonical_json_bytes(head), 0o600)
        self.sequence = sequence
        self.head_sha256 = entry_sha256
        self.state = _json_clone(normalized)

    def transition(self, event: str, phase: str, **updates: Any) -> None:
        if phase not in PHASES:
            raise SafeRunnerError("PRIVATE_PHASE_INVALID")
        state = _json_clone(self.state)
        state["phase"] = phase
        for key, value in updates.items():
            if key not in state:
                raise SafeRunnerError("PRIVATE_STATE_SCHEMA_INVALID")
            state[key] = _json_clone(value) if value is not None else None
        self._append(event, state)

    def claim_advance(
        self,
        *,
        expected_phase: str,
        event: str,
        claimed_phase: str,
    ) -> None:
        """Atomically consume one accepted command before any backend access."""

        count = self.state["advance_invocation_count"]
        if (
            self.state["phase"] != expected_phase
            or event not in _ADVANCE_CLAIM_EVENTS
            or count >= MAX_ADVANCE_INVOCATIONS
        ):
            raise SafeRunnerError("ADVANCE_INVOCATION_STATE_INVALID")
        self.transition(
            event,
            claimed_phase,
            advance_invocation_count=count + 1,
        )

    def begin_artifact_stage(self, stage: str) -> tuple[int, Path, tuple[Path, ...]]:
        invocation = len(self.state["receipts"]) + 1
        name = f"R{invocation:06d}_{stage}"
        active = self.artifacts / name
        try:
            active.mkdir(mode=0o700)
        except OSError as exc:
            raise SafeRunnerError("PRIVATE_ARTIFACT_CREATE_FAILED") from exc
        prior = tuple(
            self.artifacts / row["artifact_dir"] for row in self.state["receipts"]
        )
        return invocation, active, prior

    def commit_receipt(
        self,
        stage: str,
        invocation: int,
        active_artifact_dir: Path,
        receipt: dict[str, Any],
    ) -> dict[str, Any]:
        artifact_sha256 = _seal_artifact_tree(active_artifact_dir)
        receipt = _json_clone(receipt)
        receipt["private_artifact_sha256"] = artifact_sha256
        receipt_bytes = canonical_json_bytes(receipt)
        receipt_sha256 = _sha256(receipt_bytes)
        receipt_name = f"R{invocation:06d}_{stage}.json"
        _write_once(self.receipts / receipt_name, receipt_bytes, 0o400)
        descriptor = {
            "invocation": invocation,
            "stage": stage,
            "receipt_sha256": receipt_sha256,
            "artifact_dir": active_artifact_dir.name,
            "artifact_sha256": artifact_sha256,
        }
        return descriptor

    def _verify_receipts(self) -> None:
        expected_names: list[str] = []
        expected_artifacts: list[str] = []
        for descriptor in self.state["receipts"]:
            name = f"R{descriptor['invocation']:06d}_{descriptor['stage']}.json"
            expected_names.append(name)
            receipt_path = self.receipts / name
            receipt = _read_canonical_json(receipt_path, mode=0o400)
            if _sha256(canonical_json_bytes(receipt)) != descriptor["receipt_sha256"]:
                raise SafeRunnerError("PRIVATE_RECEIPT_HASH_INVALID")
            if receipt.get("private_artifact_sha256") != descriptor["artifact_sha256"]:
                raise SafeRunnerError("PRIVATE_RECEIPT_ARTIFACT_MISMATCH")
            artifact_name = descriptor["artifact_dir"]
            expected_artifacts.append(artifact_name)
            if (
                _artifact_tree_digest(self.artifacts / artifact_name, sealed=True)
                != descriptor["artifact_sha256"]
            ):
                raise SafeRunnerError("PRIVATE_ARTIFACT_HASH_INVALID")
        if sorted(entry.name for entry in os.scandir(self.receipts)) != sorted(
            expected_names
        ):
            raise SafeRunnerError("PRIVATE_RECEIPT_SET_INVALID")
        if sorted(entry.name for entry in os.scandir(self.artifacts)) != sorted(
            expected_artifacts
        ):
            raise SafeRunnerError("PRIVATE_ARTIFACT_SET_INVALID")

    def _quarantine_uncommitted_artifact_if_inflight(self) -> None:
        """Move the unique interrupted stage directory out of the live set."""

        expected = {row["artifact_dir"] for row in self.state["receipts"]}
        actual = {entry.name for entry in os.scandir(self.artifacts)}
        extras = actual - expected
        if not extras:
            return
        phase_to_stage = {
            "STRUCTURAL_STARTED": "STRUCTURAL",
            "DEVELOPMENT_STARTED": "DEVELOPMENT",
            "SUPPORT_STARTED": "SUPPORT",
            "CERT_STARTED": "CERTIFICATION",
            "FINAL_STARTED": "FINAL",
        }
        stage = phase_to_stage.get(self.state["phase"])
        expected_orphan = f"R{len(self.state['receipts']) + 1:06d}_{stage}"
        if stage is None or extras != {expected_orphan} or not expected.issubset(actual):
            raise SafeRunnerError("PRIVATE_ARTIFACT_SET_INVALID")
        source = self.artifacts / expected_orphan
        target = self.quarantine / f"ORPHAN_{expected_orphan}"
        if target.exists() or target.is_symlink():
            raise SafeRunnerError("PRIVATE_ARTIFACT_SET_INVALID")
        try:
            os.replace(source, target)
            _fsync_directory(self.artifacts)
            _fsync_directory(self.quarantine)
        except OSError as exc:
            raise SafeRunnerError("PRIVATE_ARTIFACT_SET_INVALID") from exc

    def _verify_prior_artifacts(self) -> None:
        """Recheck ledger-bound receipts/artifacts while one active dir may exist."""

        for descriptor in self.state["receipts"]:
            name = f"R{descriptor['invocation']:06d}_{descriptor['stage']}.json"
            receipt = _read_canonical_json(self.receipts / name, mode=0o400)
            if (
                _sha256(canonical_json_bytes(receipt))
                != descriptor["receipt_sha256"]
                or receipt.get("private_artifact_sha256")
                != descriptor["artifact_sha256"]
                or _artifact_tree_digest(
                    self.artifacts / descriptor["artifact_dir"], sealed=True
                )
                != descriptor["artifact_sha256"]
            ):
                raise SafeRunnerError("PRIVATE_ARTIFACT_HASH_INVALID")

    def _verify_bound_inputs(self) -> None:
        expected = self.state.get("inputs_tree_sha256")
        if expected is not None and _inputs_tree_digest(
            self.package_root / "INPUTS"
        ) != expected:
            raise SafeRunnerError("INPUTS_DRIFT_AFTER_STRUCTURAL_GO")

    def _verify_outbox(self) -> None:
        _exact_directory(self.outbox, 0o755)
        expected_names = [f"RETURN_{row['index']:06d}" for row in self.state["returns"]]
        names = sorted(entry.name for entry in os.scandir(self.outbox))
        if names != expected_names:
            raise SafeRunnerError("OUTBOX_SET_INVALID")
        for row, name in zip(self.state["returns"], expected_names, strict=True):
            publication = self.outbox / name
            if (
                _publication_digest(publication, verify_contract=True)
                != row["bundle_sha256"]
            ):
                raise SafeRunnerError("OUTBOX_HASH_INVALID")

    def begin_outbox_guard(self, invocation: int, stage: str) -> Path:
        """Create a private recoverable copy after validating the exact outbox."""

        self._verify_outbox()
        guard = self.outbox_guards / f"R{invocation:06d}_{stage}"
        try:
            guard.mkdir(mode=0o700)
            shutil.copytree(
                self.outbox,
                guard / "OUTBOX",
                copy_function=shutil.copy2,
                symlinks=False,
            )
        except OSError as exc:
            raise SafeRunnerError("PRIVATE_OUTBOX_GUARD_FAILED") from exc
        return guard

    def finish_outbox_guard(self, guard: Path) -> None:
        """Restore a pre-call snapshot if backend code touched any outbox byte."""

        snapshot = guard / "OUTBOX"
        changed = False
        try:
            self._verify_outbox()
        except SafeRunnerError:
            changed = True
        if changed:
            quarantine_target = self.quarantine / guard.name
            try:
                if self.outbox.exists() or self.outbox.is_symlink():
                    os.replace(self.outbox, quarantine_target)
                shutil.copytree(
                    snapshot,
                    self.outbox,
                    copy_function=shutil.copy2,
                    symlinks=False,
                )
                _fsync_directory(self.package_root)
                self._verify_outbox()
            except OSError as exc:
                raise SafeRunnerError("OUTBOX_RESTORE_FAILED") from exc
        try:
            shutil.rmtree(guard)
        except OSError as exc:
            raise SafeRunnerError("PRIVATE_OUTBOX_GUARD_FAILED") from exc
        if changed:
            raise SafeRunnerError("BACKEND_OUTBOX_MUTATION")


def _aggregate_route(aggregate: dict[str, Any]) -> tuple[str, str]:
    try:
        return _validate_aggregate_document(_json_clone(aggregate))
    except ContractError as exc:
        raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID") from exc


def _custody_document(
    stage: str, route: str, structural_accessed: set[tuple[str, str]]
) -> dict[str, Any]:
    matrix_structural_claims = {
        ("LEARN", "X_3H_STRUCTURE"),
        ("LEARN", "Z_24H_STRUCTURE"),
        ("CALIBRATION", "X_3H_STRUCTURE"),
        ("CALIBRATION", "Z_24H_STRUCTURE"),
        ("CERTIFICATION", "X_3H_STRUCTURE"),
        ("CERTIFICATION", "Z_24H_STRUCTURE"),
        ("FINAL_LOCK", "X_3H_STRUCTURE"),
        ("FINAL_LOCK", "Z_24H_STRUCTURE"),
    }
    structural_complete = matrix_structural_claims.issubset(structural_accessed)
    early = route in {
        "HOLD_STRUCTURAL_PREFLIGHT",
        "STOP_STRUCTURAL_CONTRACT",
        "GO_STRUCTURAL_PREFLIGHT",
        "STOP_SPLIT_OR_CROSSFIT_LEAKAGE",
        "STOP_NUMERICAL_ENVIRONMENT",
        "STOP_NUMERICAL_CONTRACT",
    }
    development = "UNOPENED" if early else "OPENED_ONCE"
    certification = (
        "OPENED_ONCE" if stage in {"CERT_STOP", "FINAL_TERMINAL"} else "UNOPENED"
    )
    final = "OPENED_ONCE" if stage == "FINAL_TERMINAL" else "UNOPENED"
    scope = "UNOPENED"
    if development == "OPENED_ONCE":
        scope = "LEARN_CALIBRATION_ONLY"
    if certification == "OPENED_ONCE":
        scope = "THROUGH_CERTIFICATION"
    if final == "OPENED_ONCE":
        scope = "THROUGH_FINAL"
    transition = "NOT_REACHED"
    if stage == "CERT_STOP":
        transition = "CERT_STOP_FINAL_UNOPENED"
    elif stage == "FINAL_TERMINAL":
        transition = "AUTO_CONTINUED_NO_HUMAN_PAUSE"
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "stage": stage,
        "matrix_structural_scan": (
            "AUTOMATED_STRUCTURE_INDEX_AND_FINITE_STATUS_ONLY"
            if structural_complete
            else "NOT_STARTED"
        ),
        "gr_whole_file_hash_access": (
            "AUTOMATED_WHOLE_FILE_HASH_COMPLETED"
            if ("GLOBAL", "SOURCE_WHOLE_FILE_HASH") in structural_accessed
            else "NOT_STARTED"
        ),
        "gr_identity_metadata_parse": (
            "AUTOMATED_ALLOWLISTED_IDENTITY_FIELDS_ONLY"
            if ("GLOBAL", "GR_IDENTITY_METADATA") in structural_accessed
            else "NOT_STARTED"
        ),
        "gr_endpoint_access_scope": scope,
        "matrix_outcome_access_scope": scope,
        "development_outcomes_access": development,
        "certification_outcomes_access": certification,
        "final_outcomes_access": final,
        "final_atomic_claim": "CLAIMED_BEFORE_FIRST_FINAL_READ"
        if final == "OPENED_ONCE"
        else "NOT_CLAIMED",
        "certification_to_final_transition": transition,
        "human_decision_between_certification_and_final": False,
        "final_rerun_executed": False,
        "manual_value_preview": False,
        "scientific_episode_values_returned": False,
        "private_identifiers_or_rows_returned": False,
        "source_payload_modified": False,
        "outward_regular_file_count": 4,
    }


def _structural_access_from_receipts(
    state: dict[str, Any], store: _PrivateStore
) -> set[tuple[str, str]]:
    for descriptor in reversed(state["receipts"]):
        if descriptor["stage"] != "STRUCTURAL":
            continue
        receipt = _read_canonical_json(
            store.receipts
            / f"R{descriptor['invocation']:06d}_{descriptor['stage']}.json",
            mode=0o400,
        )
        return {(row["partition"], row["timepoint"]) for row in receipt["accessed"]}
    return set()


def _project_documents(
    aggregate: dict[str, Any], structural_accessed: set[tuple[str, str]]
) -> dict[str, bytes]:
    route, detail = _aggregate_route(aggregate)
    stage = aggregate["stage"]
    terminal, scientific_gate = _expected_status(stage, route)
    status = {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "stage": stage,
        "route": route,
        "route_detail": detail,
        "terminal": terminal,
        "scientific_gate": scientific_gate,
        "estimand_scope": ESTIMAND_SCOPE,
        "claim_ceiling": CLAIM_CEILING,
        "missing_only_generalization": MISSING_ONLY_GENERALIZATION,
        "comparator_interpretation": "DESCRIPTIVE_ONLY_NO_ALGORITHMIC_SUPERIORITY_CERTIFIED",
    }
    documents = {
        "RETURN_STATUS.json": canonical_json_bytes(status),
        "SAFE_AGGREGATES.json": canonical_json_bytes(aggregate),
        "CUSTODY_SUMMARY.json": canonical_json_bytes(
            _custody_document(stage, route, structural_accessed)
        ),
    }
    documents["RETURN_MANIFEST.json"] = canonical_json_bytes(
        build_manifest(documents, stage, route)
    )
    try:
        validated = validate_documents(documents)
    except ContractError as exc:
        raise SafeRunnerError("RETURN_PROJECTION_FAILED") from exc
    if validated.stage != stage or validated.route != route:
        raise SafeRunnerError("RETURN_PROJECTION_FAILED")
    return documents


def _write_deterministic_archive(path: Path, documents: Mapping[str, bytes]) -> None:
    with zipfile.ZipFile(
        path, "x", compression=zipfile.ZIP_STORED, allowZip64=False
    ) as archive:
        for name in PACKABLE_FILES:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.compress_type = zipfile.ZIP_STORED
            info.flag_bits = 0
            info.extra = b""
            info.comment = b""
            archive.writestr(info, documents[name])


def _publication_digest(path: Path, *, verify_contract: bool) -> str:
    _exact_directory(path, 0o755)
    names = sorted(entry.name for entry in os.scandir(path))
    if names != sorted((RETURN_DIR_NAME, ARCHIVE_NAME, SIDECAR_NAME)):
        raise SafeRunnerError("OUTBOX_PUBLICATION_SET_INVALID")
    return_dir = path / RETURN_DIR_NAME
    _exact_directory(return_dir, 0o755)
    return_names = sorted(entry.name for entry in os.scandir(return_dir))
    if return_names != sorted(PACKABLE_FILES):
        raise SafeRunnerError("OUTBOX_RETURN_SET_INVALID")
    documents: dict[str, bytes] = {}
    records: list[dict[str, Any]] = []
    for name in PACKABLE_FILES:
        file_path = return_dir / name
        _regular_file(file_path, 0o644)
        data = file_path.read_bytes()
        documents[name] = data
        records.append(
            {
                "path": f"{RETURN_DIR_NAME}/{name}",
                "sha256": _sha256(data),
                "size": len(data),
            }
        )
    archive_path = path / ARCHIVE_NAME
    sidecar_path = path / SIDECAR_NAME
    _regular_file(archive_path, 0o644)
    _regular_file(sidecar_path, 0o644)
    archive_bytes = archive_path.read_bytes()
    sidecar_bytes = sidecar_path.read_bytes()
    expected_sidecar = f"{_sha256(archive_bytes)}  {ARCHIVE_NAME}\n".encode("ascii")
    if sidecar_bytes != expected_sidecar:
        raise SafeRunnerError("OUTBOX_SIDECAR_INVALID")
    records.extend(
        (
            {
                "path": ARCHIVE_NAME,
                "sha256": _sha256(archive_bytes),
                "size": len(archive_bytes),
            },
            {
                "path": SIDECAR_NAME,
                "sha256": _sha256(sidecar_bytes),
                "size": len(sidecar_bytes),
            },
        )
    )
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            members = archive.infolist()
            if archive.comment or [item.filename for item in members] != list(
                PACKABLE_FILES
            ):
                raise SafeRunnerError("OUTBOX_ARCHIVE_INVALID")
            for item in members:
                mode = (item.external_attr >> 16) & 0xFFFF
                if (
                    item.filename.startswith(("/", "\\"))
                    or "/" in item.filename
                    or "\\" in item.filename
                    or item.is_dir()
                    or item.comment
                    or item.extra
                    or item.create_system != 3
                    or not stat.S_ISREG(mode)
                    or stat.S_IMODE(mode) != 0o644
                    or item.compress_type != zipfile.ZIP_STORED
                    or item.flag_bits & 0x1
                ):
                    raise SafeRunnerError("OUTBOX_ARCHIVE_INVALID")
            archive_documents = {item.filename: archive.read(item) for item in members}
    except (OSError, zipfile.BadZipFile) as exc:
        raise SafeRunnerError("OUTBOX_ARCHIVE_INVALID") from exc
    if archive_documents != documents:
        raise SafeRunnerError("OUTBOX_ARCHIVE_INVALID")
    if verify_contract:
        try:
            validate_documents(documents)
        except ContractError as exc:
            raise SafeRunnerError("OUTBOX_RETURN_CONTRACT_INVALID") from exc
    return _sha256(canonical_json_bytes({"files": records}))


def _prepare_publication(staging: Path, documents: dict[str, bytes]) -> str:
    staging.mkdir(mode=0o755)
    return_dir = staging / RETURN_DIR_NAME
    return_dir.mkdir(mode=0o755)
    for name in PACKABLE_FILES:
        _write_once(return_dir / name, documents[name], 0o644)
    archive_path = staging / ARCHIVE_NAME
    _write_deterministic_archive(archive_path, documents)
    os.chmod(archive_path, 0o644)
    archive_digest = _sha256(archive_path.read_bytes())
    _write_once(
        staging / SIDECAR_NAME,
        f"{archive_digest}  {ARCHIVE_NAME}\n".encode("ascii"),
        0o644,
    )
    return _publication_digest(staging, verify_contract=True)


def _access_set(receipt: Mapping[str, Any]) -> set[tuple[str, str]]:
    return {(row["partition"], row["timepoint"]) for row in receipt["accessed"]}


def _require_access(stage: str, receipt: Mapping[str, Any], mode: str) -> None:
    accessed = _access_set(receipt)
    allowed = set(_ACCESS_POLICY[stage])
    if mode == "EXACT" and accessed != allowed:
        raise SafeRunnerError("BACKEND_ACCESS_RECEIPT_INVALID")
    if mode == "NONE" and accessed:
        raise SafeRunnerError("BACKEND_ACCESS_RECEIPT_INVALID")
    if mode == "SUBSET" and not accessed.issubset(allowed):
        raise SafeRunnerError("BACKEND_ACCESS_RECEIPT_INVALID")
    if mode == "RECONSTITUTION" and accessed != {
        ("GLOBAL", "SOURCE_WHOLE_FILE_HASH"),
        ("GLOBAL", "GR_IDENTITY_METADATA"),
        ("GLOBAL", "GCTX_REPRESENTATION_METADATA"),
    }:
        raise SafeRunnerError("BACKEND_ACCESS_RECEIPT_INVALID")


def _certification_passes(outcome: dict[str, Any]) -> bool:
    if type(outcome) is not dict or type(
        outcome.get("twelve_group_diagnostics")
    ) is not dict:
        raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID")
    diagnostics = outcome["twelve_group_diagnostics"]
    zero_denominator = diagnostics.get("zero_absolute_contribution_denominator")
    zero_remaining = diagnostics.get("zero_remaining_episode_component")
    if type(zero_denominator) is not bool or type(zero_remaining) is not bool:
        raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID")
    # Undefined technical extrema are an honest non-pass, not a comparison
    # error.  The RETURN contract requires their corresponding values to be
    # null, and has already validated that shape before this function is used.
    if zero_denominator or zero_remaining:
        return False

    def finite_number(value: Any) -> int | float:
        if type(value) is int:
            return value
        if type(value) is not float or not math.isfinite(value):
            raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID")
        return value

    fdp_ucb = finite_number(outcome.get("fdp_ucb"))
    value_lcb = finite_number(outcome.get("value_lcb"))
    absolute_min = finite_number(
        diagnostics.get("absolute_contribution_share_min")
    )
    absolute_max = finite_number(
        diagnostics.get("absolute_contribution_share_max")
    )
    leave_one_min = finite_number(
        diagnostics.get("leave_one_group_out_value_min")
    )
    leave_one_max = finite_number(
        diagnostics.get("leave_one_group_out_value_max")
    )
    if absolute_min > absolute_max or leave_one_min > leave_one_max:
        raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID")
    return bool(
        fdp_ucb <= 0.35
        and value_lcb > 0
        and absolute_max <= 0.50
        and leave_one_min > 0
    )


class Gate1Engine:
    """Monotone, two-invocation sealed Gate 1 runner."""

    def __init__(
        self, package_root: Path, backend: Gate1Backend, *, _enrollment: object
    ):
        if _enrollment not in {_PRODUCTION_ENROLLMENT, _SYNTHETIC_TEST_ENROLLMENT}:
            raise SafeRunnerError("BACKEND_ENROLLMENT_INVALID")
        if _enrollment is _PRODUCTION_ENROLLMENT:
            if getattr(
                backend, "backend_protocol_id", None
            ) != BACKEND_PROTOCOL_ID or getattr(backend, "backend_mode", None) not in {
                "PRODUCTION",
                "UNAVAILABLE",
            }:
                raise SafeRunnerError("PRODUCTION_BACKEND_INVALID")
        elif getattr(backend, "backend_mode", None) != "SYNTHETIC_TEST_ONLY":
            raise SafeRunnerError("SYNTHETIC_BACKEND_INVALID")
        self.package_root = package_root
        self.backend = backend
        self._enrollment = _enrollment
        self._initialization_error: str | None = None
        try:
            self.store = _PrivateStore(package_root)
        except SafeRunnerError as exc:
            self.store = None
            self._initialization_error = exc.code

    @classmethod
    def for_production(cls, package_root: Path, backend: Gate1Backend) -> Gate1Engine:
        return cls(package_root, backend, _enrollment=_PRODUCTION_ENROLLMENT)

    @classmethod
    def _for_synthetic_tests(
        cls, package_root: Path, backend: Gate1Backend
    ) -> Gate1Engine:
        return cls(package_root, backend, _enrollment=_SYNTHETIC_TEST_ENROLLMENT)

    def advance(self) -> PublicAdvanceResult:
        if self._initialization_error is not None or self.store is None:
            return _failure_result(
                self._initialization_error or "SEALED_RUNNER_FAIL_CLOSED"
            )
        try:
            self.store.initialize_or_load()
        except SafeRunnerError as exc:
            return _failure_result(exc.code)
        phase = self.store.state["phase"]
        invocation_count = self.store.state["advance_invocation_count"]
        if invocation_count >= MAX_ADVANCE_INVOCATIONS:
            return _failure_result("ADVANCE_INVOCATION_LIMIT_REACHED")
        if phase == "STRUCTURAL_HOLD":
            return _failure_result("STATE_STRUCTURAL_HOLD_NO_RERUN")
        if phase == "TERMINAL":
            return _failure_result("STATE_TERMINAL_NO_RERUN")
        if phase == "FAIL_CLOSED":
            return _failure_result("STATE_FAIL_CLOSED_NO_RERUN")
        if phase in _INFLIGHT_OR_POST_OUTCOME_PHASES:
            return _failure_result("STATE_FAIL_CLOSED_NO_RERUN")
        if phase == "INIT" and invocation_count == 0:
            try:
                self.store.claim_advance(
                    expected_phase="INIT",
                    event="STRUCTURAL_STARTED",
                    claimed_phase="STRUCTURAL_STARTED",
                )
                self.store.verify_accepted_advance()
            except SafeRunnerError as exc:
                return _failure_result(exc.code)
            return self._advance_structural()
        if phase == "STRUCTURAL_GO" and invocation_count == 1:
            try:
                self.store.claim_advance(
                    expected_phase="STRUCTURAL_GO",
                    event="DEVELOPMENT_STARTED",
                    claimed_phase="DEVELOPMENT_STARTED",
                )
                self.store.verify_accepted_advance()
            except SafeRunnerError as exc:
                return _failure_result(exc.code)
            return self._advance_post_structural()
        return _failure_result("ADVANCE_INVOCATION_STATE_INVALID")

    def _stage_call(
        self, stage: str, method_name: str
    ) -> tuple[
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        object | None,
    ]:
        method = getattr(self.backend, method_name, None)
        if not callable(method):
            raise SafeRunnerError("BACKEND_METHOD_MISSING")
        self.store._verify_receipts()
        self.store._verify_outbox()
        inputs_before = _inputs_tree_digest(self.package_root / "INPUTS")
        bound_inputs = self.store.state["inputs_tree_sha256"]
        if bound_inputs is not None and inputs_before != bound_inputs:
            raise SafeRunnerError("INPUTS_DRIFT_AFTER_STRUCTURAL_GO")
        invocation, active, prior = self.store.begin_artifact_stage(stage)
        guard = self.store.begin_outbox_guard(invocation, stage)
        capability = StageAccessCapability(
            stage,
            invocation,
            self.store.package_sha256,
            self.store.head_sha256,
            expected_source_sha256=self.store.state["source_manifest_sha256"],
            _enrollment=self._enrollment,
            _seal=_STAGE_CAPABILITY_SEAL,
        )
        context = StageContext(
            inputs_root=self.package_root / "INPUTS",
            active_artifact_dir=active,
            prior_artifact_dirs=prior,
            stage=stage,
            phase_at_call=self.store.state["phase"],
        )
        try:
            boundary_error: BaseException | None = None
            try:
                with _capture_backend_streams(active):
                    result = method(context, capability)
            finally:
                try:
                    if (
                        _package_tree_digest(self.package_root)
                        != self.store.package_sha256
                    ):
                        raise SafeRunnerError("PACKAGE_DRIFT")
                    inputs_after = _inputs_tree_digest(
                        self.package_root / "INPUTS"
                    )
                    if inputs_after != inputs_before:
                        raise SafeRunnerError("INPUTS_MUTATED_DURING_STAGE")
                    if bound_inputs is not None and inputs_after != bound_inputs:
                        raise SafeRunnerError("INPUTS_DRIFT_AFTER_STRUCTURAL_GO")
                    self.store._verify_prior_artifacts()
                except BaseException as exc:
                    boundary_error = exc
                try:
                    self.store.finish_outbox_guard(guard)
                except BaseException as exc:
                    if boundary_error is None:
                        boundary_error = exc
                if boundary_error is not None:
                    raise boundary_error
            payload, receipt, projected_payload = capability._verify_result(
                result
            )
            descriptor = self.store.commit_receipt(stage, invocation, active, receipt)
            return (
                payload,
                receipt,
                descriptor,
                {
                    "inputs_tree_sha256": inputs_before,
                    "source_manifest_sha256": capability._private_bound_source_sha256,
                },
                projected_payload,
            )
        except Exception as exc:
            capability._invalidate_after_stage_failure()
            try:
                descriptor = self.store.commit_receipt(
                    stage, invocation, active, capability._receipt()
                )
            except Exception:
                raise exc
            raise _StageCallFailure(descriptor) from exc

    def _append_receipt_and_transition(
        self,
        event: str,
        phase: str,
        descriptor: dict[str, Any],
        aggregate: dict[str, Any],
        **state_updates: Any,
    ) -> None:
        receipts = [*self.store.state["receipts"], descriptor]
        self.store.transition(
            event,
            phase,
            receipts=receipts,
            aggregate=aggregate,
            **state_updates,
        )

    def _advance_structural(self) -> PublicAdvanceResult:
        descriptor: dict[str, Any] | None = None
        try:
            payload, receipt, descriptor, evidence, _projected = self._stage_call(
                "STRUCTURAL", "structural"
            )
            _exact_keys(payload, {"structural"}, "BACKEND_SAFE_PAYLOAD_INVALID")
            aggregate = _initial_aggregate()
            aggregate["structural"] = payload["structural"]
            route, _detail = _aggregate_route(aggregate)
            _require_access(
                "STRUCTURAL",
                receipt,
                "EXACT" if route == "GO_STRUCTURAL_PREFLIGHT" else "SUBSET",
            )
            if route == "GO_STRUCTURAL_PREFLIGHT":
                if not _binding_sha256(evidence["source_manifest_sha256"]):
                    raise SafeRunnerError("STRUCTURAL_SOURCE_MANIFEST_NOT_BOUND")
                event, phase = "STRUCTURAL_GO", "STRUCTURAL_GO"
            elif route == "HOLD_STRUCTURAL_PREFLIGHT":
                event, phase = "STRUCTURAL_HOLD", "STRUCTURAL_HOLD"
            else:
                event, phase = "STRUCTURAL_STOP", "TERMINAL"
            if route == "GO_STRUCTURAL_PREFLIGHT":
                self._append_receipt_and_transition(
                    event,
                    phase,
                    descriptor,
                    aggregate,
                    source_manifest_sha256=evidence["source_manifest_sha256"],
                    inputs_tree_sha256=evidence["inputs_tree_sha256"],
                )
            else:
                self._append_receipt_and_transition(
                    event, phase, descriptor, aggregate
                )
            return self._publish_current_return()
        except Exception as exc:
            if isinstance(exc, _StageCallFailure):
                descriptor = exc.descriptor
            self._mark_fail_closed("STRUCTURAL_EXECUTION_FAILED", descriptor)
            return _failure_result("STRUCTURAL_EXECUTION_FAILED")

    def _advance_post_structural(self) -> PublicAdvanceResult:
        descriptor: dict[str, Any] | None = None
        try:
            payload, receipt, descriptor, _evidence, _projected = self._stage_call(
                "DEVELOPMENT", "development"
            )
            _exact_keys(
                payload,
                {"development", "baseline_registry"},
                "BACKEND_SAFE_PAYLOAD_INVALID",
            )
            aggregate = _json_clone(self.store.state["aggregate"])
            aggregate["stage"] = "DEVELOPMENT_RULE_FROZEN_OR_STOP"
            aggregate["development"] = payload["development"]
            aggregate["baseline_registry"] = payload["baseline_registry"]
            route, _detail = _aggregate_route(aggregate)
            if route in {
                "STOP_NUMERICAL_ENVIRONMENT",
                "STOP_NUMERICAL_CONTRACT",
            }:
                access_mode = "NONE"
            elif route == "STOP_SPLIT_OR_CROSSFIT_LEAKAGE":
                access_mode = "RECONSTITUTION"
            else:
                access_mode = "EXACT"
            _require_access("DEVELOPMENT", receipt, access_mode)
            if route != "GO_DEVELOPMENT_RULE_FROZEN":
                self._append_receipt_and_transition(
                    "DEVELOPMENT_STOP", "TERMINAL", descriptor, aggregate
                )
                return self._publish_current_return()
            self._append_receipt_and_transition(
                "DEVELOPMENT_GO", "DEVELOPMENT_GO", descriptor, aggregate
            )
        except Exception as exc:
            if isinstance(exc, _StageCallFailure):
                descriptor = exc.descriptor
            self._mark_fail_closed("DEVELOPMENT_EXECUTION_FAILED", descriptor)
            return _failure_result("DEVELOPMENT_EXECUTION_FAILED")
        return self._advance_support_cert_final()

    def _advance_support_cert_final(self) -> PublicAdvanceResult:
        self.store.transition("SUPPORT_STARTED", "SUPPORT_STARTED")
        descriptor: dict[str, Any] | None = None
        try:
            (
                payload,
                receipt,
                descriptor,
                _evidence,
                support_payload,
            ) = self._stage_call(
                "SUPPORT", "support"
            )
            if support_payload is None:
                raise SafeRunnerError("BACKEND_SAFE_PROJECTION_REQUIRED")
            _exact_keys(payload, {"support"}, "BACKEND_SAFE_PAYLOAD_INVALID")
            _require_access("SUPPORT", receipt, "EXACT")
            support = payload["support"]
            try:
                cert_support, final_support, hashes = _validate_support(
                    _json_clone(support)
                )
            except ContractError as exc:
                raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID") from exc
            if any(hashes[key] is None for key in SUPPORT_HASH_KEYS):
                raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID")
            cert_ok = _support_pass(cert_support)
            final_ok = _support_pass(final_support)
            aggregate = _json_clone(self.store.state["aggregate"])
            aggregate["support"] = support
            if not cert_ok or not final_ok:
                aggregate["stage"] = "SUPPORT_STOP"
                _aggregate_route(aggregate)
                self._append_receipt_and_transition(
                    "SUPPORT_STOP", "TERMINAL", descriptor, aggregate
                )
                return self._publish_current_return()
            self._validate_support_against_structural(aggregate)
            self._append_receipt_and_transition(
                "SUPPORT_GO", "SUPPORT_GO", descriptor, aggregate
            )
        except Exception as exc:
            if isinstance(exc, _StageCallFailure):
                descriptor = exc.descriptor
            self._mark_fail_closed("SUPPORT_EXECUTION_FAILED", descriptor)
            return _failure_result("SUPPORT_EXECUTION_FAILED")
        return self._advance_certification(support_payload)

    def _validate_support_against_structural(self, aggregate: dict[str, Any]) -> None:
        for partition in ("CERTIFICATION", "FINAL_LOCK"):
            structural = aggregate["structural"]["partitions"][partition]
            support = aggregate["support"][partition]
            if (
                support["primary_components"] != 21
                or support["primary_episodes"] != structural["primary_episodes"]
            ):
                raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID")

    def _advance_certification(self, support_payload: object) -> PublicAdvanceResult:
        self.store.transition("CERT_STARTED", "CERT_STARTED")
        descriptor: dict[str, Any] | None = None
        try:
            (
                payload,
                receipt,
                descriptor,
                _evidence,
                certification_payload,
            ) = self._stage_call(
                "CERTIFICATION", "certification"
            )
            if (
                certification_payload is None
                or getattr(certification_payload, "_support_payload", None)
                is not support_payload
            ):
                raise SafeRunnerError("BACKEND_SAFE_PROJECTION_INVALID")
            _exact_keys(payload, {"certification"}, "BACKEND_SAFE_PAYLOAD_INVALID")
            _require_access("CERTIFICATION", receipt, "EXACT")
            outcome = _json_clone(payload["certification"])
            try:
                row = _outcome_row(outcome)
                _outcome_complete(
                    row,
                    self.store.state["aggregate"]["support"]["CERTIFICATION"],
                    "CERTIFICATION",
                )
            except ContractError as exc:
                raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID") from exc
            self._validate_outcome_against_support(row, "CERTIFICATION")
            aggregate = _json_clone(self.store.state["aggregate"])
            aggregate["certification"] = outcome
            if not _certification_passes(row):
                aggregate["stage"] = "CERT_STOP"
                _aggregate_route(aggregate)
                self._append_receipt_and_transition(
                    "CERT_STOP", "TERMINAL", descriptor, aggregate
                )
                return self._publish_current_return()
            self._append_receipt_and_transition(
                "CERT_GO", "CERT_GO", descriptor, aggregate
            )
        except Exception as exc:
            if isinstance(exc, _StageCallFailure):
                descriptor = exc.descriptor
            self._mark_fail_closed("CERTIFICATION_EXECUTION_FAILED", descriptor)
            return _failure_result("CERTIFICATION_EXECUTION_FAILED")
        return self._advance_final(support_payload, certification_payload)

    def _advance_final(
        self, support_payload: object, certification_payload: object
    ) -> PublicAdvanceResult:
        # This durable transition is the final claim and precedes capability issue/read.
        self.store.transition("FINAL_STARTED", "FINAL_STARTED")
        descriptor: dict[str, Any] | None = None
        try:
            (
                payload,
                receipt,
                descriptor,
                _evidence,
                final_payload,
            ) = self._stage_call(
                "FINAL", "final"
            )
            if (
                final_payload is None
                or getattr(final_payload, "_support_payload", None)
                is not support_payload
                or getattr(final_payload, "_certification_payload", None)
                is not certification_payload
            ):
                raise SafeRunnerError("BACKEND_SAFE_PROJECTION_INVALID")
            _exact_keys(payload, {"final"}, "BACKEND_SAFE_PAYLOAD_INVALID")
            _require_access("FINAL", receipt, "EXACT")
            outcome = _json_clone(payload["final"])
            try:
                row = _outcome_row(outcome)
                _outcome_complete(
                    row,
                    self.store.state["aggregate"]["support"]["FINAL_LOCK"],
                    "FINAL_LOCK",
                )
            except ContractError as exc:
                raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID") from exc
            self._validate_outcome_against_support(row, "FINAL_LOCK")
            aggregate = _json_clone(self.store.state["aggregate"])
            aggregate["stage"] = "FINAL_TERMINAL"
            aggregate["final"] = outcome
            _aggregate_route(aggregate)
            self._append_receipt_and_transition(
                "FINAL_TERMINAL", "TERMINAL", descriptor, aggregate
            )
            return self._publish_current_return()
        except Exception as exc:
            if isinstance(exc, _StageCallFailure):
                descriptor = exc.descriptor
            self._mark_fail_closed("FINAL_EXECUTION_FAILED", descriptor)
            return _failure_result("FINAL_EXECUTION_FAILED")

    def _validate_outcome_against_support(
        self, outcome: dict[str, Any], partition: str
    ) -> None:
        support = self.store.state["aggregate"]["support"][partition]
        if (
            outcome["evaluated_components"] != 21
            or outcome["activated_components"] != support["activated_components"]
            or outcome["selected_primary_episodes"]
            != support["activated_primary_episodes"]
        ):
            raise SafeRunnerError("BACKEND_SAFE_PAYLOAD_INVALID")

    def _publish_current_return(self) -> PublicAdvanceResult:
        try:
            if _package_tree_digest(self.package_root) != self.store.package_sha256:
                raise SafeRunnerError("PACKAGE_DRIFT")
            self.store._verify_bound_inputs()
            self.store._verify_prior_artifacts()
            self.store._verify_outbox()
            structural_accessed = _structural_access_from_receipts(
                self.store.state, self.store
            )
            documents = _project_documents(
                self.store.state["aggregate"], structural_accessed
            )
            status = json.loads(documents["RETURN_STATUS.json"].decode("ascii"))
            index = len(self.store.state["returns"]) + 1
            staging = self.store.staging / f"RETURN_{index:06d}"
            digest = _prepare_publication(staging, documents)
            returns = [
                *self.store.state["returns"],
                {
                    "index": index,
                    "stage": status["stage"],
                    "route": status["route"],
                    "bundle_sha256": digest,
                },
            ]
            # Bind the publication bytes in the hash chain before exposing them.
            self.store.transition(
                self._publication_event(), self.store.state["phase"], returns=returns
            )
            target = self.store.outbox / staging.name
            os.replace(staging, target)
            _fsync_directory(self.store.outbox)
            if _publication_digest(target, verify_contract=True) != digest:
                raise SafeRunnerError("OUTBOX_HASH_INVALID")
            return PublicAdvanceResult(
                result="RETURN_READY",
                code="PASS",
                stage=status["stage"],
                route=status["route"],
                terminal=status["terminal"],
                return_index=index,
                exit_code=0,
            )
        except Exception:
            self._mark_fail_closed("RETURN_PROJECTION_FAILED")
            return _failure_result("RETURN_PROJECTION_FAILED")

    def _publication_event(self) -> str:
        phase = self.store.state["phase"]
        mapping = {
            "STRUCTURAL_HOLD": "STRUCTURAL_HOLD",
            "STRUCTURAL_GO": "STRUCTURAL_GO",
            "TERMINAL": (
                "FINAL_TERMINAL"
                if self.store.state["aggregate"]["stage"] == "FINAL_TERMINAL"
                else "CERT_STOP"
                if self.store.state["aggregate"]["stage"] == "CERT_STOP"
                else "SUPPORT_STOP"
                if self.store.state["aggregate"]["stage"] == "SUPPORT_STOP"
                else "DEVELOPMENT_STOP"
                if self.store.state["aggregate"]["stage"]
                == "DEVELOPMENT_RULE_FROZEN_OR_STOP"
                else "STRUCTURAL_STOP"
            ),
        }
        return mapping[phase]

    def _mark_fail_closed(
        self, code: str, descriptor: dict[str, Any] | None = None
    ) -> None:
        if code not in _FAILURE_CODES:
            code = "BACKEND_RESULT_INVALID"
        try:
            if self.store.state and self.store.state.get("phase") != "FAIL_CLOSED":
                updates: dict[str, Any] = {"failure_code": code}
                if descriptor is not None:
                    updates["receipts"] = [*self.store.state["receipts"], descriptor]
                self.store.transition("FAIL_CLOSED", "FAIL_CLOSED", **updates)
        except Exception:
            return


def _failure_result(code: str) -> PublicAdvanceResult:
    allowlisted = {
        "ADVANCE_INVOCATION_LIMIT_REACHED",
        "ADVANCE_INVOCATION_STATE_INVALID",
        "STATE_TERMINAL_NO_RERUN",
        "STATE_STRUCTURAL_HOLD_NO_RERUN",
        "STATE_FAIL_CLOSED_NO_RERUN",
        "STATE_TRANSITION_INVALID",
        "STRUCTURAL_EXECUTION_FAILED",
        "DEVELOPMENT_EXECUTION_FAILED",
        "SUPPORT_EXECUTION_FAILED",
        "CERTIFICATION_EXECUTION_FAILED",
        "FINAL_EXECUTION_FAILED",
        "RETURN_PROJECTION_FAILED",
        "PACKAGE_ACCESS_INVALID",
        "PACKAGE_SYMLINK_FORBIDDEN",
        "PACKAGE_ENTRY_INVALID",
        "PACKAGE_MUTATED_DURING_HASH",
        "PACKAGE_DRIFT",
        "INPUTS_ACCESS_INVALID",
        "INPUTS_SYMLINK_FORBIDDEN",
        "INPUTS_ENTRY_INVALID",
        "INPUTS_MUTATED_DURING_HASH",
        "INPUTS_DRIFT_AFTER_STRUCTURAL_GO",
        "PRIVATE_STATE_ACCESS_INVALID",
        "PRIVATE_STATE_FILE_INVALID",
        "PRIVATE_STATE_DIRECTORY_INVALID",
        "PRIVATE_STATE_PERMISSION_INVALID",
        "PRIVATE_STATE_JSON_INVALID",
        "PRIVATE_HEAD_INVALID",
        "PRIVATE_HEAD_MISMATCH",
        "PRIVATE_LEDGER_INVALID",
        "PRIVATE_LEDGER_SEQUENCE_INVALID",
        "PRIVATE_LEDGER_HASH_CHAIN_INVALID",
        "PRIVATE_INVOCATION_COUNTER_INVALID",
        "PRIVATE_RECEIPT_HASH_INVALID",
        "PRIVATE_RECEIPT_SET_INVALID",
        "PRIVATE_ARTIFACT_HASH_INVALID",
        "PRIVATE_ARTIFACT_SET_INVALID",
        "PRIVATE_STAGING_NOT_EMPTY",
        "PRIVATE_OUTBOX_GUARD_NOT_EMPTY",
        "ORPHAN_OUTBOX_INVALID",
        "OUTBOX_SET_INVALID",
        "OUTBOX_HASH_INVALID",
        "OUTBOX_PUBLICATION_SET_INVALID",
        "OUTBOX_RETURN_SET_INVALID",
        "OUTBOX_SIDECAR_INVALID",
        "OUTBOX_ARCHIVE_INVALID",
        "OUTBOX_RETURN_CONTRACT_INVALID",
    }
    safe_code = code if code in allowlisted else "SEALED_RUNNER_FAIL_CLOSED"
    return PublicAdvanceResult("FAIL_CLOSED", safe_code, None, None, True, None, 2)


class UnavailableProductionBackend:
    """Production-safe HOLD backend used only when the real backend is absent."""

    backend_protocol_id = BACKEND_PROTOCOL_ID
    backend_mode = "UNAVAILABLE"

    def structural(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult:
        del context
        return capability.seal({"structural": _initial_aggregate()["structural"]})

    def development(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult:
        del context, capability
        raise SafeRunnerError("PRODUCTION_BACKEND_UNAVAILABLE")

    support = development
    certification = development
    final = development


__all__ = (
    "BACKEND_PROTOCOL_ID",
    "BackendStageResult",
    "Gate1Backend",
    "Gate1Engine",
    "MAX_ADVANCE_INVOCATIONS",
    "PublicAdvanceResult",
    "RUNNER_PROTOCOL_ID",
    "SafeRunnerError",
    "StageAccessCapability",
    "StageContext",
    "UnavailableProductionBackend",
)
