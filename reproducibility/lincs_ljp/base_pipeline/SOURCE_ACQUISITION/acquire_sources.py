#!/usr/bin/env python3
"""Closed V1.5 acquisition of the six frozen Gate 1 source files.

The public interface deliberately accepts only an external cache directory.
URLs, filenames, sizes, identities, retry policy, destination, and curl binary
are frozen in the issued package.  Partial bytes remain outside the package;
``INPUTS`` is replaced atomically only after every source verifies.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Mapping, Sequence


ACQUISITION_PROTOCOL_ID = "LINCS_LJP_GATE1_SOURCE_ACQUISITION_V1_5_20260821"
CACHE_MANIFEST_PROTOCOL_ID = "LINCS_LJP_GATE1_SOURCE_CACHE_V1_5_20260821"
EXPECTED_PACKAGE_ROOT_DIRNAME = "LINCS_LJP_GATE1_YUFEI_V1_5_20260821"
EXPECTED_SOURCE_SPEC_SHA256 = (
    "cda123be8b2c311022c53b284d622cccb28a00ea9e82e4c20a80a8d612766eff"
)
SOURCE_SPEC_BASENAME = "SOURCE_SPEC.json"
CACHE_MANIFEST_BASENAME = "CACHE_MANIFEST.json"
CACHE_LOCK_BASENAME = ".acquisition.lock"
CACHE_TERMINAL_BASENAME = "TERMINAL.json"

CURL_PATH = "/usr/bin/curl"
CURL_ATTEMPTS_PER_INVOCATION = 3
CURL_CONNECT_TIMEOUT_SECONDS = 30
CURL_MAX_TIME_SECONDS = 21600
CURL_LOW_SPEED_LIMIT_BYTES = 1024
CURL_LOW_SPEED_TIME_SECONDS = 120
SPACE_MARGIN_BYTES = 16 * 1024 * 1024
MAX_SPEC_BYTES = 64 * 1024
MAX_MANIFEST_BYTES = 64 * 1024
COPY_BLOCK_BYTES = 1024 * 1024

EXIT_PASS = 0
EXIT_STOP = 2
EXIT_HOLD = 75
EXPECTED_PYTHON_VERSION = (3, 12, 0)

_ROLE_RE = re.compile(r"[A-Z][A-Z0-9_]{1,63}\Z")
_FILENAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}\Z")
_HEX_RE = re.compile(r"[0-9a-f]+\Z")
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NOFOLLOW


@dataclass(frozen=True)
class Source:
    role: str
    filename: str
    url: str
    byte_size: int
    hashes: Mapping[str, str]


@dataclass(frozen=True)
class SourceSet:
    acquisition_protocol_id: str
    package_root_dirname: str
    schema_version: str
    sources: tuple[Source, ...]
    spec_sha256: str

    def source_set_sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.cache_binding())).hexdigest()

    def cache_binding(self) -> dict[str, object]:
        return {
            "acquisition_protocol_id": self.acquisition_protocol_id,
            "package_root_dirname": self.package_root_dirname,
            "schema_version": self.schema_version,
            "sources": [
                {
                    "byte_size": source.byte_size,
                    "filename": source.filename,
                    "hashes": dict(sorted(source.hashes.items())),
                    "role": source.role,
                    "url": source.url,
                }
                for source in self.sources
            ],
            "spec_sha256": self.spec_sha256,
        }


@dataclass(frozen=True)
class AcquisitionResult:
    status: str
    code: str
    action: str
    terminal: bool
    source_count: int | None = None
    role: str | None = None

    @property
    def exit_code(self) -> int:
        if self.status == "PASS":
            return EXIT_PASS
        if self.status == "HOLD":
            return EXIT_HOLD
        return EXIT_STOP

    def payload(self) -> dict[str, object]:
        result: dict[str, object] = {
            "action": self.action,
            "code": self.code,
            "status": self.status,
            "terminal": self.terminal,
        }
        if self.role is not None:
            result["role"] = self.role
        if self.source_count is not None:
            result["source_count"] = self.source_count
        return result


class AcquisitionClosedError(Exception):
    def __init__(self, code: str, *, role: str | None = None, hold: bool = False):
        super().__init__(code)
        self.code = code
        self.role = role
        self.hold = hold

    def result(self) -> AcquisitionResult:
        if self.hold:
            return AcquisitionResult(
                status="HOLD",
                code=self.code,
                action="RETRY_EXACT_COMMAND",
                terminal=False,
                role=self.role,
            )
        return AcquisitionResult(
            status="STOP",
            code=self.code,
            action="FRESH_CUSTODY_AND_CACHE_REQUIRED",
            terminal=True,
            role=self.role,
        )


CurlRunner = Callable[[Sequence[str]], int]
CopyFile = Callable[[Path, Path, Source], None]


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")


def _strict_json(raw: bytes, *, code: str) -> dict[str, object]:
    def pairs(values: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in values:
            if key in result:
                raise AcquisitionClosedError(code)
            result[key] = value
        return result

    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs)
    except (UnicodeDecodeError, json.JSONDecodeError, AcquisitionClosedError) as exc:
        if isinstance(exc, AcquisitionClosedError):
            raise
        raise AcquisitionClosedError(code) from None
    if type(value) is not dict:
        raise AcquisitionClosedError(code)
    return value


def _read_small_regular(path: Path, *, maximum: int, code: str) -> bytes:
    try:
        before = path.lstat()
    except OSError:
        raise AcquisitionClosedError(code) from None
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_nlink != 1
        or before.st_uid != os.getuid()
        or before.st_size < 0
        or before.st_size > maximum
    ):
        raise AcquisitionClosedError(code)
    try:
        descriptor = os.open(path, os.O_RDONLY | _NOFOLLOW)
    except OSError:
        raise AcquisitionClosedError(code) from None
    try:
        opened = os.fstat(descriptor)
        if _identity(opened) != _identity(before):
            raise AcquisitionClosedError(code)
        chunks: list[bytes] = []
        total = 0
        while True:
            block = os.read(descriptor, min(COPY_BLOCK_BYTES, maximum + 1 - total))
            if not block:
                break
            chunks.append(block)
            total += len(block)
            if total > maximum:
                raise AcquisitionClosedError(code)
        after = os.fstat(descriptor)
        if _identity(after) != _identity(opened):
            raise AcquisitionClosedError(code)
    finally:
        os.close(descriptor)
    try:
        final = path.lstat()
    except OSError:
        raise AcquisitionClosedError(code) from None
    if _identity(final) != _identity(before):
        raise AcquisitionClosedError(code)
    return b"".join(chunks)


def _identity(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_nlink,
        metadata.st_uid,
        metadata.st_gid,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _require_exact_keys(value: Mapping[str, object], expected: set[str], code: str) -> None:
    if set(value) != expected:
        raise AcquisitionClosedError(code)


def _parse_source_spec(document: dict[str, object], *, digest: str) -> SourceSet:
    code = "STOP_SOURCE_SPEC_INVALID"
    _require_exact_keys(
        document,
        {"acquisition_protocol_id", "package_root_dirname", "schema_version", "sources"},
        code,
    )
    if document["acquisition_protocol_id"] != ACQUISITION_PROTOCOL_ID:
        raise AcquisitionClosedError(code)
    if document["package_root_dirname"] != EXPECTED_PACKAGE_ROOT_DIRNAME:
        raise AcquisitionClosedError(code)
    if document["schema_version"] != "1.5":
        raise AcquisitionClosedError(code)
    raw_sources = document["sources"]
    if type(raw_sources) is not list or len(raw_sources) != 6:
        raise AcquisitionClosedError(code)
    sources: list[Source] = []
    roles: set[str] = set()
    filenames: set[str] = set()
    urls: set[str] = set()
    for raw_source in raw_sources:
        if type(raw_source) is not dict:
            raise AcquisitionClosedError(code)
        _require_exact_keys(
            raw_source, {"byte_size", "filename", "hashes", "role", "url"}, code
        )
        role = raw_source["role"]
        filename = raw_source["filename"]
        url = raw_source["url"]
        byte_size = raw_source["byte_size"]
        hashes = raw_source["hashes"]
        if type(role) is not str or _ROLE_RE.fullmatch(role) is None or role in roles:
            raise AcquisitionClosedError(code)
        if (
            type(filename) is not str
            or _FILENAME_RE.fullmatch(filename) is None
            or filename in filenames
        ):
            raise AcquisitionClosedError(code)
        if (
            type(url) is not str
            or not url.startswith("https://")
            or url in urls
            or not (
                url.startswith("https://ftp.ncbi.nlm.nih.gov/")
                or url.startswith("https://static-content.springer.com/")
            )
        ):
            raise AcquisitionClosedError(code)
        if type(byte_size) is not int or byte_size <= 0:
            raise AcquisitionClosedError(code)
        if type(hashes) is not dict or not hashes or set(hashes) - {"sha256", "sha512"}:
            raise AcquisitionClosedError(code)
        parsed_hashes: dict[str, str] = {}
        for algorithm, expected in hashes.items():
            length = 64 if algorithm == "sha256" else 128
            if (
                type(expected) is not str
                or len(expected) != length
                or _HEX_RE.fullmatch(expected) is None
            ):
                raise AcquisitionClosedError(code)
            parsed_hashes[algorithm] = expected
        roles.add(role)
        filenames.add(filename)
        urls.add(url)
        sources.append(
            Source(
                role=role,
                filename=filename,
                url=url,
                byte_size=byte_size,
                hashes=parsed_hashes,
            )
        )
    return SourceSet(
        acquisition_protocol_id=ACQUISITION_PROTOCOL_ID,
        package_root_dirname=EXPECTED_PACKAGE_ROOT_DIRNAME,
        schema_version="1.5",
        sources=tuple(sources),
        spec_sha256=digest,
    )


def load_frozen_source_spec(source_directory: Path) -> SourceSet:
    path = source_directory / SOURCE_SPEC_BASENAME
    raw = _read_small_regular(path, maximum=MAX_SPEC_BYTES, code="STOP_SOURCE_SPEC_INVALID")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SOURCE_SPEC_SHA256:
        raise AcquisitionClosedError("STOP_SOURCE_SPEC_INVALID")
    return _parse_source_spec(
        _strict_json(raw, code="STOP_SOURCE_SPEC_INVALID"), digest=digest
    )


def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _reject_symlink_components(path: Path, *, include_leaf: bool, code: str) -> None:
    absolute = path.absolute()
    components = absolute.parts
    if not components or components[0] != os.sep:
        raise AcquisitionClosedError(code)
    current = Path(os.sep)
    limit = len(components) if include_leaf else len(components) - 1
    for component in components[1:limit]:
        current = current / component
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            raise AcquisitionClosedError(code) from None
        if stat.S_ISLNK(metadata.st_mode):
            raise AcquisitionClosedError(code)


def _validate_real_directory(
    path: Path, *, mode: int | None, code: str, require_owner: bool = True
) -> os.stat_result:
    try:
        metadata = path.lstat()
    except OSError:
        raise AcquisitionClosedError(code) from None
    if not stat.S_ISDIR(metadata.st_mode):
        raise AcquisitionClosedError(code)
    if require_owner and metadata.st_uid != os.getuid():
        raise AcquisitionClosedError(code)
    if mode is not None and stat.S_IMODE(metadata.st_mode) != mode:
        raise AcquisitionClosedError(code)
    return metadata


def _directory_names(path: Path, *, code: str) -> set[str]:
    try:
        with os.scandir(path) as iterator:
            return {entry.name for entry in iterator}
    except OSError:
        raise AcquisitionClosedError(code) from None


def _assert_package_pristine(
    package_root: Path, *, expected_root_name: str | None
) -> None:
    code = "STOP_SOURCE_DESTINATION_STATE_INVALID"
    _validate_real_directory(package_root, mode=None, code=code)
    if expected_root_name is not None and package_root.name != expected_root_name:
        raise AcquisitionClosedError(code)
    inputs = package_root / "INPUTS"
    _validate_real_directory(inputs, mode=0o700, code=code)
    if _directory_names(inputs, code=code):
        raise AcquisitionClosedError(code)
    for forbidden in (package_root / ".gate1_runtime", package_root / "OUTBOX"):
        try:
            forbidden.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            raise AcquisitionClosedError(code) from None
        raise AcquisitionClosedError(code)


def _canonical_cache_path(value: str, package_root: Path) -> Path:
    code = "STOP_SOURCE_CACHE_LOCATION_INVALID"
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts or path.name in {"", ".", ".."}:
        raise AcquisitionClosedError(code)
    _reject_symlink_components(path, include_leaf=True, code=code)
    try:
        parent = path.parent.resolve(strict=True)
    except OSError:
        raise AcquisitionClosedError(code) from None
    _validate_real_directory(parent, mode=None, code=code)
    candidate = parent / path.name
    try:
        root_real = package_root.resolve(strict=True)
    except OSError:
        raise AcquisitionClosedError(code) from None
    custody_real = root_real.parent
    if (
        _path_is_within(candidate, root_real)
        or _path_is_within(root_real, candidate)
        or _path_is_within(candidate, custody_real)
        or _path_is_within(custody_real, candidate)
    ):
        raise AcquisitionClosedError(code)
    return candidate


def _cache_manifest_bytes(source_set: SourceSet, package_root: Path) -> bytes:
    root_binding = hashlib.sha256(str(package_root.resolve()).encode("utf-8")).hexdigest()
    document = {
        "acquisition_protocol_id": source_set.acquisition_protocol_id,
        "cache_manifest_protocol_id": CACHE_MANIFEST_PROTOCOL_ID,
        "package_root_binding_sha256": root_binding,
        "package_root_dirname": source_set.package_root_dirname,
        "schema_version": "1.5",
        "source_set_sha256": source_set.source_set_sha256(),
        "source_spec_sha256": source_set.spec_sha256,
        "sources": [
            {
                "byte_size": source.byte_size,
                "filename": source.filename,
                "hashes": dict(sorted(source.hashes.items())),
                "role": source.role,
                "url": source.url,
            }
            for source in source_set.sources
        ],
    }
    return _canonical_json(document) + b"\n"


def _write_exclusive_regular(path: Path, content: bytes, *, mode: int, code: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW
    try:
        descriptor = os.open(path, flags, mode)
    except OSError:
        raise AcquisitionClosedError(code) from None
    try:
        os.fchmod(descriptor, mode)
        view = memoryview(content)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError(errno.EIO, "write failed")
            view = view[written:]
        os.fsync(descriptor)
    except OSError:
        try:
            path.unlink()
        except OSError:
            pass
        raise AcquisitionClosedError(code) from None
    finally:
        os.close(descriptor)


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, _DIRECTORY_FLAGS)
    except OSError:
        raise AcquisitionClosedError("STOP_SOURCE_FILESYSTEM_SYNC_FAILED") from None
    try:
        os.fsync(descriptor)
    except OSError:
        raise AcquisitionClosedError("STOP_SOURCE_FILESYSTEM_SYNC_FAILED") from None
    finally:
        os.close(descriptor)


def _regular_metadata(path: Path, *, mode: int, code: str) -> os.stat_result:
    try:
        metadata = path.lstat()
    except OSError:
        raise AcquisitionClosedError(code) from None
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) != mode
        or metadata.st_size < 0
    ):
        raise AcquisitionClosedError(code)
    return metadata


def _open_cache_lock(cache: Path, *, fresh: bool) -> int:
    lock_path = cache / CACHE_LOCK_BASENAME
    if fresh:
        _write_exclusive_regular(
            lock_path, b"", mode=0o600, code="STOP_SOURCE_CACHE_INITIALIZATION_FAILED"
        )
    _regular_metadata(lock_path, mode=0o600, code="STOP_SOURCE_CACHE_LOCK_INVALID")
    try:
        descriptor = os.open(lock_path, os.O_RDWR | _NOFOLLOW)
    except OSError:
        raise AcquisitionClosedError("STOP_SOURCE_CACHE_LOCK_INVALID") from None
    try:
        if _identity(os.fstat(descriptor)) != _identity(lock_path.lstat()):
            raise AcquisitionClosedError("STOP_SOURCE_CACHE_LOCK_INVALID")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        raise AcquisitionClosedError("STOP_SOURCE_CACHE_LOCKED") from None
    except (OSError, AcquisitionClosedError):
        os.close(descriptor)
        raise AcquisitionClosedError("STOP_SOURCE_CACHE_LOCK_INVALID") from None
    return descriptor


def _validate_cache_entries(cache: Path, source_set: SourceSet) -> None:
    code = "STOP_SOURCE_CACHE_CONTENT_INVALID"
    allowed = {
        CACHE_LOCK_BASENAME,
        CACHE_MANIFEST_BASENAME,
        CACHE_TERMINAL_BASENAME,
    }
    allowed.update(f"{source.filename}.part" for source in source_set.sources)
    names = _directory_names(cache, code=code)
    required = {CACHE_LOCK_BASENAME, CACHE_MANIFEST_BASENAME}
    if not required.issubset(names) or names - allowed:
        raise AcquisitionClosedError(code)
    for name in names:
        _regular_metadata(cache / name, mode=0o600, code=code)
    if CACHE_TERMINAL_BASENAME in names:
        raise AcquisitionClosedError("STOP_SOURCE_CACHE_TERMINAL")


@contextmanager
def _locked_cache(
    cache: Path, source_set: SourceSet, package_root: Path
) -> Iterator[Path]:
    fresh = False
    try:
        metadata = cache.lstat()
    except FileNotFoundError:
        try:
            os.mkdir(cache, 0o700)
            os.chmod(cache, 0o700, follow_symlinks=False)
        except OSError:
            raise AcquisitionClosedError("STOP_SOURCE_CACHE_INITIALIZATION_FAILED") from None
        fresh = True
    except OSError:
        raise AcquisitionClosedError("STOP_SOURCE_CACHE_STATE_INVALID") from None
    else:
        if not stat.S_ISDIR(metadata.st_mode):
            raise AcquisitionClosedError("STOP_SOURCE_CACHE_STATE_INVALID")
    _validate_real_directory(
        cache, mode=0o700, code="STOP_SOURCE_CACHE_PERMISSION_INVALID"
    )
    descriptor = _open_cache_lock(cache, fresh=fresh)
    try:
        expected_manifest = _cache_manifest_bytes(source_set, package_root)
        manifest_path = cache / CACHE_MANIFEST_BASENAME
        if fresh:
            _write_exclusive_regular(
                manifest_path,
                expected_manifest,
                mode=0o600,
                code="STOP_SOURCE_CACHE_INITIALIZATION_FAILED",
            )
            _fsync_directory(cache)
        else:
            actual_manifest = _read_small_regular(
                manifest_path,
                maximum=MAX_MANIFEST_BYTES,
                code="STOP_SOURCE_CACHE_MANIFEST_INVALID",
            )
            if actual_manifest != expected_manifest:
                raise AcquisitionClosedError("STOP_SOURCE_CACHE_MANIFEST_INVALID")
        _validate_cache_entries(cache, source_set)
        yield cache
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(descriptor)


def _mark_cache_terminal(cache: Path, error: AcquisitionClosedError) -> None:
    path = cache / CACHE_TERMINAL_BASENAME
    try:
        path.lstat()
    except FileNotFoundError:
        content = _canonical_json(
            {
                "code": error.code,
                "role": error.role,
                "status": "STOP",
                "terminal": True,
            }
        ) + b"\n"
        try:
            _write_exclusive_regular(
                path, content, mode=0o600, code="STOP_SOURCE_CACHE_TERMINAL_WRITE_FAILED"
            )
            _fsync_directory(cache)
        except AcquisitionClosedError:
            pass
    except OSError:
        pass


def _file_size(path: Path, source: Source, *, missing_ok: bool) -> int:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        if missing_ok:
            return 0
        raise AcquisitionClosedError(
            f"STOP_SOURCE_CACHE_ENTRY_MISSING_{source.role}", role=source.role
        ) from None
    except OSError:
        raise AcquisitionClosedError(
            f"STOP_SOURCE_CACHE_ENTRY_INVALID_{source.role}", role=source.role
        ) from None
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) != 0o600
        or metadata.st_size < 0
    ):
        raise AcquisitionClosedError(
            f"STOP_SOURCE_CACHE_ENTRY_INVALID_{source.role}", role=source.role
        )
    if metadata.st_size > source.byte_size:
        raise AcquisitionClosedError(
            f"STOP_SOURCE_CACHE_OVERSIZE_{source.role}", role=source.role
        )
    return metadata.st_size


def _hash_regular(
    path: Path,
    source: Source,
    *,
    required_size: int | None = None,
    mode: int = 0o600,
) -> dict[str, str]:
    code = f"STOP_SOURCE_FILE_INVALID_{source.role}"
    before = _regular_metadata(path, mode=mode, code=code)
    if required_size is not None and before.st_size != required_size:
        raise AcquisitionClosedError(
            f"STOP_SOURCE_SIZE_MISMATCH_{source.role}", role=source.role
        )
    algorithms = {name: hashlib.new(name) for name in source.hashes}
    try:
        descriptor = os.open(path, os.O_RDONLY | _NOFOLLOW)
    except OSError:
        raise AcquisitionClosedError(code, role=source.role) from None
    try:
        opened = os.fstat(descriptor)
        if _identity(opened) != _identity(before):
            raise AcquisitionClosedError(code, role=source.role)
        total = 0
        while True:
            block = os.read(descriptor, COPY_BLOCK_BYTES)
            if not block:
                break
            total += len(block)
            if total > source.byte_size:
                raise AcquisitionClosedError(
                    f"STOP_SOURCE_CACHE_OVERSIZE_{source.role}", role=source.role
                )
            for digest in algorithms.values():
                digest.update(block)
        after = os.fstat(descriptor)
        if _identity(after) != _identity(opened) or total != opened.st_size:
            raise AcquisitionClosedError(code, role=source.role)
    finally:
        os.close(descriptor)
    try:
        final = path.lstat()
    except OSError:
        raise AcquisitionClosedError(code, role=source.role) from None
    if _identity(final) != _identity(before):
        raise AcquisitionClosedError(code, role=source.role)
    return {name: digest.hexdigest() for name, digest in algorithms.items()}


def _verify_identity(path: Path, source: Source) -> None:
    actual = _hash_regular(path, source, required_size=source.byte_size)
    if actual != dict(source.hashes):
        raise AcquisitionClosedError(
            f"STOP_SOURCE_HASH_MISMATCH_{source.role}", role=source.role
        )


def _hash_prefix(path: Path, length: int, source: Source) -> str:
    code = f"STOP_SOURCE_RESUME_PREFIX_INVALID_{source.role}"
    _regular_metadata(path, mode=0o600, code=code)
    try:
        descriptor = os.open(path, os.O_RDONLY | _NOFOLLOW)
    except OSError:
        raise AcquisitionClosedError(code, role=source.role) from None
    digest = hashlib.sha256()
    remaining = length
    try:
        while remaining:
            block = os.read(descriptor, min(COPY_BLOCK_BYTES, remaining))
            if not block:
                raise AcquisitionClosedError(code, role=source.role)
            digest.update(block)
            remaining -= len(block)
    finally:
        os.close(descriptor)
    return digest.hexdigest()


def _clone_partial(source_path: Path, attempt_path: Path, source: Source) -> str:
    old_size = _file_size(source_path, source, missing_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW
    try:
        destination = os.open(attempt_path, flags, 0o600)
    except OSError:
        raise AcquisitionClosedError(
            f"STOP_SOURCE_ATTEMPT_INITIALIZATION_{source.role}", role=source.role
        ) from None
    digest = hashlib.sha256()
    source_descriptor: int | None = None
    try:
        os.fchmod(destination, 0o600)
        if old_size:
            source_descriptor = os.open(source_path, os.O_RDONLY | _NOFOLLOW)
            before = os.fstat(source_descriptor)
            if before.st_size != old_size:
                raise OSError(errno.EIO, "source changed")
            copied = 0
            while True:
                block = os.read(source_descriptor, COPY_BLOCK_BYTES)
                if not block:
                    break
                digest.update(block)
                view = memoryview(block)
                while view:
                    written = os.write(destination, view)
                    if written <= 0:
                        raise OSError(errno.EIO, "copy failed")
                    view = view[written:]
                copied += len(block)
            if copied != old_size or os.fstat(source_descriptor).st_size != old_size:
                raise OSError(errno.EIO, "source changed")
        os.fsync(destination)
    except OSError:
        try:
            attempt_path.unlink()
        except OSError:
            pass
        raise AcquisitionClosedError(
            f"STOP_SOURCE_ATTEMPT_INITIALIZATION_{source.role}", role=source.role
        ) from None
    finally:
        if source_descriptor is not None:
            os.close(source_descriptor)
        os.close(destination)
    return digest.hexdigest()


def _remove_attempt(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError:
        raise AcquisitionClosedError("STOP_SOURCE_ATTEMPT_CLEANUP_FAILED") from None


def _default_curl_runner(arguments: Sequence[str]) -> int:
    try:
        completed = subprocess.run(
            list(arguments),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            close_fds=True,
        )
    except OSError:
        return 127
    return completed.returncode


def _validate_fixed_curl() -> None:
    try:
        metadata = Path(CURL_PATH).lstat()
    except OSError:
        raise AcquisitionClosedError("STOP_SOURCE_CURL_RUNTIME_INVALID") from None
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != 0
        or metadata.st_nlink != 1
        or not stat.S_IMODE(metadata.st_mode) & 0o111
        or stat.S_IMODE(metadata.st_mode) & 0o022
    ):
        raise AcquisitionClosedError("STOP_SOURCE_CURL_RUNTIME_INVALID")


def _curl_arguments(attempt_path: Path, source: Source) -> tuple[str, ...]:
    return (
        CURL_PATH,
        "--disable",
        "--fail",
        "--location",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--tlsv1.2",
        "--connect-timeout",
        str(CURL_CONNECT_TIMEOUT_SECONDS),
        "--max-time",
        str(CURL_MAX_TIME_SECONDS),
        "--speed-limit",
        str(CURL_LOW_SPEED_LIMIT_BYTES),
        "--speed-time",
        str(CURL_LOW_SPEED_TIME_SECONDS),
        "--retry",
        "0",
        "-C",
        "-",
        "--output",
        str(attempt_path),
        source.url,
    )


def _adopt_attempt(attempt: Path, part: Path, cache: Path, source: Source) -> None:
    try:
        os.chmod(attempt, 0o600, follow_symlinks=False)
        descriptor = os.open(attempt, os.O_RDONLY | _NOFOLLOW)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(attempt, part)
        _fsync_directory(cache)
    except OSError:
        raise AcquisitionClosedError(
            f"STOP_SOURCE_PARTIAL_PROMOTION_{source.role}", role=source.role
        ) from None


def _download_one(
    package_root: Path,
    cache: Path,
    source: Source,
    *,
    curl_runner: CurlRunner,
    expected_root_name: str | None,
) -> None:
    part = cache / f"{source.filename}.part"
    current_size = _file_size(part, source, missing_ok=True)
    if current_size == source.byte_size:
        _verify_identity(part, source)
        return
    for _attempt_number in range(CURL_ATTEMPTS_PER_INVOCATION):
        _assert_package_pristine(package_root, expected_root_name=expected_root_name)
        current_size = _file_size(part, source, missing_ok=True)
        attempt = cache / f".{source.role}.curl-attempt"
        try:
            attempt.lstat()
        except FileNotFoundError:
            pass
        except OSError:
            raise AcquisitionClosedError(
                f"STOP_SOURCE_ATTEMPT_STATE_{source.role}", role=source.role
            ) from None
        else:
            raise AcquisitionClosedError(
                f"STOP_SOURCE_ATTEMPT_STATE_{source.role}", role=source.role
            )
        prefix_digest = _clone_partial(part, attempt, source)
        return_code = curl_runner(_curl_arguments(attempt, source))
        try:
            after_size = _file_size(attempt, source, missing_ok=False)
        except AcquisitionClosedError:
            _remove_attempt(attempt)
            raise
        if after_size < current_size:
            _remove_attempt(attempt)
            raise AcquisitionClosedError(
                f"STOP_SOURCE_PARTIAL_REGRESSION_{source.role}", role=source.role
            )
        if current_size and _hash_prefix(attempt, current_size, source) != prefix_digest:
            _remove_attempt(attempt)
            raise AcquisitionClosedError(
                f"STOP_SOURCE_RESUME_PREFIX_CHANGED_{source.role}", role=source.role
            )
        if after_size == source.byte_size:
            try:
                _verify_identity(attempt, source)
            except AcquisitionClosedError:
                _remove_attempt(attempt)
                raise
            _adopt_attempt(attempt, part, cache, source)
            return
        if return_code == 0 and after_size == current_size:
            _remove_attempt(attempt)
        elif after_size > current_size:
            _adopt_attempt(attempt, part, cache, source)
        else:
            _remove_attempt(attempt)
    _assert_package_pristine(package_root, expected_root_name=expected_root_name)
    raise AcquisitionClosedError(
        f"HOLD_SOURCE_TRANSFER_INCOMPLETE_{source.role}",
        role=source.role,
        hold=True,
    )


def _preflight_cache_space(cache: Path, source_set: SourceSet) -> None:
    remaining = 0
    largest_existing_incomplete = 0
    for source in source_set.sources:
        size = _file_size(cache / f"{source.filename}.part", source, missing_ok=True)
        if size < source.byte_size:
            remaining += source.byte_size - size
            largest_existing_incomplete = max(largest_existing_incomplete, size)
    required = remaining + largest_existing_incomplete + SPACE_MARGIN_BYTES
    try:
        free = shutil.disk_usage(cache).free
    except OSError:
        raise AcquisitionClosedError("STOP_SOURCE_CACHE_SPACE_CHECK_FAILED") from None
    if free < required:
        raise AcquisitionClosedError(
            "HOLD_SOURCE_CACHE_SPACE_INSUFFICIENT", hold=True
        )


def _verify_complete_cache(cache: Path, source_set: SourceSet) -> None:
    for source in source_set.sources:
        _verify_identity(cache / f"{source.filename}.part", source)


def _copy_verified_file(source_path: Path, destination: Path, source: Source) -> None:
    source_code = f"STOP_SOURCE_CACHE_ENTRY_INVALID_{source.role}"
    before = _regular_metadata(source_path, mode=0o600, code=source_code)
    if before.st_size != source.byte_size:
        raise AcquisitionClosedError(
            f"STOP_SOURCE_SIZE_MISMATCH_{source.role}", role=source.role
        )
    try:
        source_descriptor = os.open(source_path, os.O_RDONLY | _NOFOLLOW)
        destination_descriptor = os.open(
            destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o600
        )
    except OSError:
        try:
            os.close(source_descriptor)  # type: ignore[possibly-undefined]
        except (OSError, UnboundLocalError):
            pass
        raise AcquisitionClosedError(
            f"STOP_SOURCE_INSTALL_COPY_{source.role}", role=source.role
        ) from None
    try:
        os.fchmod(destination_descriptor, 0o600)
        opened = os.fstat(source_descriptor)
        if _identity(opened) != _identity(before):
            raise OSError(errno.EIO, "source changed")
        copied = 0
        while True:
            block = os.read(source_descriptor, COPY_BLOCK_BYTES)
            if not block:
                break
            copied += len(block)
            view = memoryview(block)
            while view:
                written = os.write(destination_descriptor, view)
                if written <= 0:
                    raise OSError(errno.EIO, "copy failed")
                view = view[written:]
        if copied != source.byte_size or _identity(os.fstat(source_descriptor)) != _identity(
            opened
        ):
            raise OSError(errno.EIO, "source changed")
        os.fsync(destination_descriptor)
    except OSError:
        raise AcquisitionClosedError(
            f"STOP_SOURCE_INSTALL_COPY_{source.role}", role=source.role
        ) from None
    finally:
        os.close(destination_descriptor)
        os.close(source_descriptor)


def _verify_destination(directory: Path, source_set: SourceSet) -> None:
    expected = {source.filename for source in source_set.sources}
    if _directory_names(directory, code="STOP_SOURCE_INSTALL_VERIFY_FAILED") != expected:
        raise AcquisitionClosedError("STOP_SOURCE_INSTALL_VERIFY_FAILED")
    for source in source_set.sources:
        path = directory / source.filename
        metadata = _regular_metadata(
            path, mode=0o600, code=f"STOP_SOURCE_INSTALL_VERIFY_{source.role}"
        )
        if metadata.st_nlink != 1:
            raise AcquisitionClosedError(
                f"STOP_SOURCE_INSTALL_VERIFY_{source.role}", role=source.role
            )
        _verify_identity(path, source)


def _safe_cleanup_staging(path: Path | None, allowed_parent: Path) -> None:
    if path is None:
        return
    try:
        if path.parent != allowed_parent or not path.name.startswith(
            ".gate1-inputs-install-"
        ):
            return
        metadata = path.lstat()
        if stat.S_ISDIR(metadata.st_mode) and not stat.S_ISLNK(metadata.st_mode):
            shutil.rmtree(path)
    except FileNotFoundError:
        return
    except OSError:
        return


def _install_all(
    package_root: Path,
    cache: Path,
    source_set: SourceSet,
    *,
    copy_file: CopyFile,
    expected_root_name: str | None,
) -> None:
    total = sum(source.byte_size for source in source_set.sources)
    try:
        free = shutil.disk_usage(package_root.parent).free
    except OSError:
        raise AcquisitionClosedError("STOP_SOURCE_DESTINATION_SPACE_CHECK_FAILED") from None
    if free < total + SPACE_MARGIN_BYTES:
        raise AcquisitionClosedError(
            "HOLD_SOURCE_DESTINATION_SPACE_INSUFFICIENT", hold=True
        )
    _assert_package_pristine(package_root, expected_root_name=expected_root_name)
    staging: Path | None = None
    try:
        staging = Path(
            tempfile.mkdtemp(prefix=".gate1-inputs-install-", dir=package_root.parent)
        )
        os.chmod(staging, 0o700, follow_symlinks=False)
        _validate_real_directory(
            staging, mode=0o700, code="STOP_SOURCE_INSTALL_STAGING_INVALID"
        )
        for source in source_set.sources:
            copy_file(
                cache / f"{source.filename}.part", staging / source.filename, source
            )
        _verify_destination(staging, source_set)
        _fsync_directory(staging)
        _assert_package_pristine(package_root, expected_root_name=expected_root_name)
        try:
            os.replace(staging, package_root / "INPUTS")
        except OSError:
            raise AcquisitionClosedError("STOP_SOURCE_INSTALL_ATOMIC_PROMOTION_FAILED") from None
        staging = None
        _fsync_directory(package_root)
        _verify_destination(package_root / "INPUTS", source_set)
        _validate_real_directory(
            package_root / "INPUTS", mode=0o700, code="STOP_SOURCE_INSTALL_VERIFY_FAILED"
        )
    except AcquisitionClosedError:
        raise
    except Exception:
        raise AcquisitionClosedError("STOP_SOURCE_INSTALL_FAILED") from None
    finally:
        _safe_cleanup_staging(staging, package_root.parent)


def run_acquisition(
    package_root: Path,
    cache_argument: str,
    source_set: SourceSet,
    *,
    curl_runner: CurlRunner = _default_curl_runner,
    copy_file: CopyFile = _copy_verified_file,
    expected_root_name: str | None = EXPECTED_PACKAGE_ROOT_DIRNAME,
) -> AcquisitionResult:
    try:
        package_root = package_root.resolve(strict=True)
    except OSError:
        raise AcquisitionClosedError("STOP_SOURCE_DESTINATION_STATE_INVALID") from None
    if curl_runner is _default_curl_runner:
        _validate_fixed_curl()
    _assert_package_pristine(package_root, expected_root_name=expected_root_name)
    cache = _canonical_cache_path(cache_argument, package_root)
    with _locked_cache(cache, source_set, package_root):
        try:
            _assert_package_pristine(package_root, expected_root_name=expected_root_name)
            _preflight_cache_space(cache, source_set)
            for source in source_set.sources:
                _download_one(
                    package_root,
                    cache,
                    source,
                    curl_runner=curl_runner,
                    expected_root_name=expected_root_name,
                )
            _verify_complete_cache(cache, source_set)
            _assert_package_pristine(package_root, expected_root_name=expected_root_name)
            _install_all(
                package_root,
                cache,
                source_set,
                copy_file=copy_file,
                expected_root_name=expected_root_name,
            )
        except AcquisitionClosedError as error:
            if not error.hold:
                _mark_cache_terminal(cache, error)
            raise
        except BaseException:
            error = AcquisitionClosedError("STOP_SOURCE_ACQUISITION_CLOSED")
            _mark_cache_terminal(cache, error)
            raise error from None
    return AcquisitionResult(
        status="PASS",
        code="SOURCE_ACQUISITION_PASS",
        action="RUN_GATE1_ADVANCE",
        terminal=False,
        source_count=len(source_set.sources),
    )


def _parse_cli(arguments: Sequence[str]) -> str:
    if len(arguments) != 2 or arguments[0] != "--cache-dir":
        raise AcquisitionClosedError("STOP_SOURCE_ARGUMENTS_INVALID")
    value = arguments[1]
    if not value or "\x00" in value:
        raise AcquisitionClosedError("STOP_SOURCE_ARGUMENTS_INVALID")
    return value


def _emit(result: AcquisitionResult) -> None:
    sys.stdout.write(_canonical_json(result.payload()).decode("ascii") + "\n")
    sys.stdout.flush()


def _closed_main(arguments: Sequence[str]) -> AcquisitionResult:
    if sys.version_info[:3] != EXPECTED_PYTHON_VERSION:
        raise AcquisitionClosedError("STOP_SOURCE_PYTHON_RUNTIME_INVALID")
    cache_argument = _parse_cli(arguments)
    source_directory = Path(__file__).absolute().parent
    package_root = source_directory.parent
    source_set = load_frozen_source_spec(source_directory)
    return run_acquisition(package_root, cache_argument, source_set)


def main(arguments: Sequence[str] | None = None) -> int:
    if arguments is None:
        arguments = sys.argv[1:]
    try:
        result = _closed_main(arguments)
    except AcquisitionClosedError as error:
        result = error.result()
    except BaseException:
        result = AcquisitionResult(
            status="STOP",
            code="STOP_SOURCE_ACQUISITION_CLOSED",
            action="FRESH_CUSTODY_AND_CACHE_REQUIRED",
            terminal=True,
        )
    _emit(result)
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ACQUISITION_PROTOCOL_ID",
    "AcquisitionClosedError",
    "AcquisitionResult",
    "EXPECTED_PACKAGE_ROOT_DIRNAME",
    "EXPECTED_SOURCE_SPEC_SHA256",
    "EXIT_HOLD",
    "EXIT_PASS",
    "EXIT_STOP",
    "Source",
    "SourceSet",
    "load_frozen_source_spec",
    "main",
    "run_acquisition",
]
