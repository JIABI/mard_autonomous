#!/usr/bin/env python3
"""Read-only adoption of a completed V1.2 external source cache.

The only accepted external value is the absolute path to the completed V1.2
cache.  The cache is locked and read through no-follow descriptors, but is
never created, repaired, renamed, chmodded, or otherwise written.  V1.5
``INPUTS`` is populated through a same-filesystem staging directory and one
atomic directory replacement only after all six frozen source identities pass.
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
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Mapping, Sequence


RESTORATION_PROTOCOL_ID = "LINCS_LJP_GATE1_SOURCE_RESTORATION_V1_5_20260821"
EXPECTED_RESTORATION_SPEC_SHA256 = (
    "e2b8af11cb545e04c4c2aa52a794a4371b40857d91c4d3abfe10e9daa77467df"
)
EXPECTED_V15_PACKAGE_ROOT_DIRNAME = "LINCS_LJP_GATE1_YUFEI_V1_5_20260821"
V12_ACQUISITION_PROTOCOL_ID = "LINCS_LJP_GATE1_SOURCE_ACQUISITION_V1_20260820"
V12_CACHE_MANIFEST_PROTOCOL_ID = "LINCS_LJP_GATE1_SOURCE_CACHE_V1_20260820"
V12_PACKAGE_ROOT_DIRNAME = "LINCS_LJP_GATE1_YUFEI_V1_2_20260820"
V13_PACKAGE_ROOT_DIRNAME = "LINCS_LJP_GATE1_YUFEI_V1_3_20260820"
V14_PACKAGE_ROOT_DIRNAME = "LINCS_LJP_GATE1_YUFEI_V1_4_20260821"
V12_SOURCE_SPEC_SHA256 = (
    "42dfbfd786d55a863ce448310009deed3c714bf4b9e741e83e812ac9d06b42f5"
)
V12_SOURCE_SET_SHA256 = (
    "ea2bde50a12cafdc820e99778f2c1c6ece5d8cc9eeaf390a5bd3a2b69d8a6539"
)

RESTORATION_SPEC_BASENAME = "RESTORATION_SPEC.json"
CACHE_MANIFEST_BASENAME = "CACHE_MANIFEST.json"
CACHE_LOCK_BASENAME = ".acquisition.lock"
CACHE_TERMINAL_BASENAME = "TERMINAL.json"
EXPECTED_ROLES = (
    "LEVEL5_MATRIX",
    "GENE_ANNOTATION",
    "SIGNATURE_METADATA",
    "PERTURBAGEN_METADATA",
    "CELL_METADATA",
    "GR_DATA2",
)

EXIT_PASS = 0
EXIT_STOP = 2
EXPECTED_PYTHON_VERSION = (3, 12, 0)
MAX_SPEC_BYTES = 64 * 1024
MAX_MANIFEST_BYTES = 64 * 1024
COPY_BLOCK_BYTES = 1024 * 1024
SPACE_MARGIN_BYTES = 16 * 1024 * 1024

_ROLE_RE = re.compile(r"[A-Z][A-Z0-9_]{1,63}\Z")
_FILENAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}\Z")
_HEX_64_RE = re.compile(r"[0-9a-f]{64}\Z")
_HEX_RE = re.compile(r"[0-9a-f]+\Z")
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NOFOLLOW
_FORBIDDEN_CACHE_PATH_COMPONENTS = frozenset(
    value.casefold()
    for value in (
        V12_PACKAGE_ROOT_DIRNAME,
        V13_PACKAGE_ROOT_DIRNAME,
        V14_PACKAGE_ROOT_DIRNAME,
        EXPECTED_V15_PACKAGE_ROOT_DIRNAME,
        "INPUTS",
        "OUTBOX",
        ".gate1_runtime",
        "environment",
        "custody_records",
    )
)


@dataclass(frozen=True)
class Source:
    role: str
    filename: str
    url: str
    byte_size: int
    hashes: Mapping[str, str]

    def document(self) -> dict[str, object]:
        return {
            "byte_size": self.byte_size,
            "filename": self.filename,
            "hashes": dict(sorted(self.hashes.items())),
            "role": self.role,
            "url": self.url,
        }


@dataclass(frozen=True)
class RestorationSpec:
    restoration_protocol_id: str
    schema_version: str
    v15_package_root_dirname: str
    v12_acquisition_protocol_id: str
    v12_cache_manifest_protocol_id: str
    v12_package_root_dirname: str
    v12_source_set_sha256: str
    v12_source_spec_sha256: str
    sources: tuple[Source, ...]
    spec_sha256: str

    def source_set_binding(self) -> dict[str, object]:
        return {
            "acquisition_protocol_id": self.v12_acquisition_protocol_id,
            "package_root_dirname": self.v12_package_root_dirname,
            "schema_version": "1.0",
            "sources": [source.document() for source in self.sources],
            "spec_sha256": self.v12_source_spec_sha256,
        }

    def computed_source_set_sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.source_set_binding())).hexdigest()


@dataclass(frozen=True)
class RestorationResult:
    status: str
    code: str
    action: str
    terminal: bool
    source_count: int | None = None
    role: str | None = None

    @property
    def exit_code(self) -> int:
        return EXIT_PASS if self.status == "PASS" else EXIT_STOP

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


class RestorationClosedError(Exception):
    def __init__(self, code: str, *, role: str | None = None):
        super().__init__(code)
        self.code = code
        self.role = role

    def result(self) -> RestorationResult:
        return RestorationResult(
            status="STOP",
            code=self.code,
            action="FRESH_V1_5_CUSTODY_REQUIRED",
            terminal=True,
            role=self.role,
        )


CopyFile = Callable[[Path, Path, Source], None]
ReplaceDirectory = Callable[[Path, Path], None]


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
                raise RestorationClosedError(code)
            result[key] = value
        return result

    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs)
    except (UnicodeDecodeError, json.JSONDecodeError, RestorationClosedError) as exc:
        if isinstance(exc, RestorationClosedError):
            raise
        raise RestorationClosedError(code) from None
    if type(value) is not dict:
        raise RestorationClosedError(code)
    return value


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


def _require_exact_keys(
    value: Mapping[str, object], expected: set[str], code: str
) -> None:
    if set(value) != expected:
        raise RestorationClosedError(code)


def _regular_metadata(
    path: Path,
    *,
    mode: int | None,
    code: str,
    exact_size: int | None = None,
) -> os.stat_result:
    try:
        metadata = path.lstat()
    except OSError:
        raise RestorationClosedError(code) from None
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or metadata.st_nlink != 1
        or (mode is not None and stat.S_IMODE(metadata.st_mode) != mode)
        or metadata.st_size < 0
        or (exact_size is not None and metadata.st_size != exact_size)
    ):
        raise RestorationClosedError(code)
    return metadata


def _read_small_regular(
    path: Path, *, maximum: int, code: str, mode: int | None = 0o600
) -> bytes:
    before = _regular_metadata(path, mode=mode, code=code)
    if before.st_size > maximum:
        raise RestorationClosedError(code)
    try:
        descriptor = os.open(path, os.O_RDONLY | _NOFOLLOW)
    except OSError:
        raise RestorationClosedError(code) from None
    try:
        opened = os.fstat(descriptor)
        if _identity(opened) != _identity(before):
            raise RestorationClosedError(code)
        chunks: list[bytes] = []
        total = 0
        while True:
            block = os.read(descriptor, min(COPY_BLOCK_BYTES, maximum + 1 - total))
            if not block:
                break
            chunks.append(block)
            total += len(block)
            if total > maximum:
                raise RestorationClosedError(code)
        after = os.fstat(descriptor)
        if _identity(after) != _identity(opened) or total != opened.st_size:
            raise RestorationClosedError(code)
    finally:
        os.close(descriptor)
    try:
        final = path.lstat()
    except OSError:
        raise RestorationClosedError(code) from None
    if _identity(final) != _identity(before):
        raise RestorationClosedError(code)
    return b"".join(chunks)


def _parse_sources(raw_sources: object, *, code: str) -> tuple[Source, ...]:
    if type(raw_sources) is not list or len(raw_sources) != len(EXPECTED_ROLES):
        raise RestorationClosedError(code)
    sources: list[Source] = []
    roles: set[str] = set()
    filenames: set[str] = set()
    urls: set[str] = set()
    for raw_source in raw_sources:
        if type(raw_source) is not dict:
            raise RestorationClosedError(code)
        _require_exact_keys(
            raw_source, {"byte_size", "filename", "hashes", "role", "url"}, code
        )
        role = raw_source["role"]
        filename = raw_source["filename"]
        url = raw_source["url"]
        byte_size = raw_source["byte_size"]
        hashes = raw_source["hashes"]
        if type(role) is not str or _ROLE_RE.fullmatch(role) is None or role in roles:
            raise RestorationClosedError(code)
        if (
            type(filename) is not str
            or _FILENAME_RE.fullmatch(filename) is None
            or filename in filenames
        ):
            raise RestorationClosedError(code)
        if (
            type(url) is not str
            or url in urls
            or not (
                url.startswith("https://ftp.ncbi.nlm.nih.gov/")
                or url.startswith("https://static-content.springer.com/")
            )
        ):
            raise RestorationClosedError(code)
        if type(byte_size) is not int or byte_size <= 0:
            raise RestorationClosedError(code)
        if type(hashes) is not dict or not hashes or set(hashes) - {"sha256", "sha512"}:
            raise RestorationClosedError(code)
        parsed_hashes: dict[str, str] = {}
        for algorithm, expected in hashes.items():
            length = 64 if algorithm == "sha256" else 128
            if (
                type(expected) is not str
                or len(expected) != length
                or _HEX_RE.fullmatch(expected) is None
            ):
                raise RestorationClosedError(code)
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
    if tuple(source.role for source in sources) != EXPECTED_ROLES:
        raise RestorationClosedError(code)
    return tuple(sources)


def _parse_restoration_spec(
    document: dict[str, object], *, digest: str
) -> RestorationSpec:
    code = "STOP_SOURCE_RESTORATION_SPEC_INVALID"
    _require_exact_keys(
        document,
        {
            "restoration_protocol_id",
            "schema_version",
            "sources",
            "v12_cache_contract",
            "v15_package_root_dirname",
        },
        code,
    )
    if document["restoration_protocol_id"] != RESTORATION_PROTOCOL_ID:
        raise RestorationClosedError(code)
    if document["schema_version"] != "1.5":
        raise RestorationClosedError(code)
    if document["v15_package_root_dirname"] != EXPECTED_V15_PACKAGE_ROOT_DIRNAME:
        raise RestorationClosedError(code)
    contract = document["v12_cache_contract"]
    if type(contract) is not dict:
        raise RestorationClosedError(code)
    _require_exact_keys(
        contract,
        {
            "acquisition_protocol_id",
            "cache_manifest_protocol_id",
            "package_root_dirname",
            "source_set_sha256",
            "source_spec_sha256",
        },
        code,
    )
    expected_contract = {
        "acquisition_protocol_id": V12_ACQUISITION_PROTOCOL_ID,
        "cache_manifest_protocol_id": V12_CACHE_MANIFEST_PROTOCOL_ID,
        "package_root_dirname": V12_PACKAGE_ROOT_DIRNAME,
        "source_set_sha256": V12_SOURCE_SET_SHA256,
        "source_spec_sha256": V12_SOURCE_SPEC_SHA256,
    }
    if contract != expected_contract:
        raise RestorationClosedError(code)
    spec = RestorationSpec(
        restoration_protocol_id=RESTORATION_PROTOCOL_ID,
        schema_version="1.5",
        v15_package_root_dirname=EXPECTED_V15_PACKAGE_ROOT_DIRNAME,
        v12_acquisition_protocol_id=V12_ACQUISITION_PROTOCOL_ID,
        v12_cache_manifest_protocol_id=V12_CACHE_MANIFEST_PROTOCOL_ID,
        v12_package_root_dirname=V12_PACKAGE_ROOT_DIRNAME,
        v12_source_set_sha256=V12_SOURCE_SET_SHA256,
        v12_source_spec_sha256=V12_SOURCE_SPEC_SHA256,
        sources=_parse_sources(document["sources"], code=code),
        spec_sha256=digest,
    )
    if spec.computed_source_set_sha256() != spec.v12_source_set_sha256:
        raise RestorationClosedError(code)
    return spec


def load_frozen_restoration_spec(source_directory: Path) -> RestorationSpec:
    path = source_directory / RESTORATION_SPEC_BASENAME
    raw = _read_small_regular(
        path,
        maximum=MAX_SPEC_BYTES,
        code="STOP_SOURCE_RESTORATION_SPEC_INVALID",
        mode=None,
    )
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_RESTORATION_SPEC_SHA256:
        raise RestorationClosedError("STOP_SOURCE_RESTORATION_SPEC_INVALID")
    return _parse_restoration_spec(
        _strict_json(raw, code="STOP_SOURCE_RESTORATION_SPEC_INVALID"),
        digest=digest,
    )


def _validate_real_directory(
    path: Path, *, mode: int | None, code: str
) -> os.stat_result:
    try:
        metadata = path.lstat()
    except OSError:
        raise RestorationClosedError(code) from None
    if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid():
        raise RestorationClosedError(code)
    if mode is not None and stat.S_IMODE(metadata.st_mode) != mode:
        raise RestorationClosedError(code)
    return metadata


def _directory_names(path: Path, *, code: str) -> set[str]:
    try:
        with os.scandir(path) as entries:
            return {entry.name for entry in entries}
    except OSError:
        raise RestorationClosedError(code) from None


def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _reject_symlink_components(path: Path, *, code: str) -> None:
    absolute = path.absolute()
    parts = absolute.parts
    if not parts or parts[0] != os.sep:
        raise RestorationClosedError(code)
    current = Path(os.sep)
    for component in parts[1:]:
        current /= component
        try:
            metadata = current.lstat()
        except OSError:
            raise RestorationClosedError(code) from None
        if stat.S_ISLNK(metadata.st_mode):
            raise RestorationClosedError(code)


def _canonical_v12_cache_path(value: str, package_root: Path) -> Path:
    code = "STOP_SOURCE_RESTORATION_CACHE_LOCATION_INVALID"
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts or path.name in {"", ".", ".."}:
        raise RestorationClosedError(code)
    _reject_symlink_components(path, code=code)
    try:
        cache_real = path.resolve(strict=True)
        package_real = package_root.resolve(strict=True)
    except OSError:
        raise RestorationClosedError(code) from None
    if any(
        component.casefold() in _FORBIDDEN_CACHE_PATH_COMPONENTS
        for component in cache_real.parts
    ):
        raise RestorationClosedError(code)
    _validate_real_directory(cache_real, mode=0o700, code=code)
    custody_real = package_real.parent
    if (
        _path_is_within(cache_real, package_real)
        or _path_is_within(package_real, cache_real)
        or _path_is_within(cache_real, custody_real)
        or _path_is_within(custody_real, cache_real)
    ):
        raise RestorationClosedError(code)
    return cache_real


def _assert_v15_pristine(package_root: Path, *, expected_root_name: str | None) -> None:
    code = "STOP_SOURCE_RESTORATION_DESTINATION_STATE_INVALID"
    _validate_real_directory(package_root, mode=None, code=code)
    if expected_root_name is not None and package_root.name != expected_root_name:
        raise RestorationClosedError(code)
    inputs = package_root / "INPUTS"
    _validate_real_directory(inputs, mode=0o700, code=code)
    if _directory_names(inputs, code=code):
        raise RestorationClosedError(code)
    for forbidden in (package_root / ".gate1_runtime", package_root / "OUTBOX"):
        try:
            forbidden.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            raise RestorationClosedError(code) from None
        raise RestorationClosedError(code)


def _expected_cache_names(spec: RestorationSpec) -> set[str]:
    return {
        CACHE_LOCK_BASENAME,
        CACHE_MANIFEST_BASENAME,
        *(f"{source.filename}.part" for source in spec.sources),
    }


def _validate_exact_cache_entries(cache: Path, spec: RestorationSpec) -> None:
    code = "STOP_SOURCE_RESTORATION_CACHE_CONTENT_INVALID"
    names = _directory_names(cache, code=code)
    if CACHE_TERMINAL_BASENAME in names:
        raise RestorationClosedError("STOP_SOURCE_RESTORATION_CACHE_TERMINAL")
    if names != _expected_cache_names(spec):
        raise RestorationClosedError(code)
    _regular_metadata(
        cache / CACHE_LOCK_BASENAME,
        mode=0o600,
        exact_size=0,
        code="STOP_SOURCE_RESTORATION_CACHE_LOCK_INVALID",
    )
    manifest = _regular_metadata(
        cache / CACHE_MANIFEST_BASENAME,
        mode=0o600,
        code="STOP_SOURCE_RESTORATION_CACHE_MANIFEST_INVALID",
    )
    if manifest.st_size > MAX_MANIFEST_BYTES:
        raise RestorationClosedError("STOP_SOURCE_RESTORATION_CACHE_MANIFEST_INVALID")
    for source in spec.sources:
        _regular_metadata(
            cache / f"{source.filename}.part",
            mode=0o600,
            exact_size=source.byte_size,
            code=f"STOP_SOURCE_RESTORATION_CACHE_ENTRY_INVALID_{source.role}",
        )


def _parse_v12_manifest(cache: Path, spec: RestorationSpec) -> None:
    code = "STOP_SOURCE_RESTORATION_CACHE_MANIFEST_INVALID"
    raw = _read_small_regular(
        cache / CACHE_MANIFEST_BASENAME, maximum=MAX_MANIFEST_BYTES, code=code
    )
    document = _strict_json(raw, code=code)
    _require_exact_keys(
        document,
        {
            "acquisition_protocol_id",
            "cache_manifest_protocol_id",
            "package_root_binding_sha256",
            "package_root_dirname",
            "schema_version",
            "source_set_sha256",
            "source_spec_sha256",
            "sources",
        },
        code,
    )
    binding = document["package_root_binding_sha256"]
    if type(binding) is not str or _HEX_64_RE.fullmatch(binding) is None:
        raise RestorationClosedError(code)
    expected = {
        "acquisition_protocol_id": spec.v12_acquisition_protocol_id,
        "cache_manifest_protocol_id": spec.v12_cache_manifest_protocol_id,
        "package_root_binding_sha256": binding,
        "package_root_dirname": spec.v12_package_root_dirname,
        "schema_version": "1.0",
        "source_set_sha256": spec.v12_source_set_sha256,
        "source_spec_sha256": spec.v12_source_spec_sha256,
        "sources": [source.document() for source in spec.sources],
    }
    if document != expected or raw != _canonical_json(expected) + b"\n":
        raise RestorationClosedError(code)


@contextmanager
def _locked_readonly_cache(
    cache: Path, spec: RestorationSpec
) -> Iterator[os.stat_result]:
    cache_before = _validate_real_directory(
        cache, mode=0o700, code="STOP_SOURCE_RESTORATION_CACHE_PERMISSION_INVALID"
    )
    lock_path = cache / CACHE_LOCK_BASENAME
    _validate_exact_cache_entries(cache, spec)
    lock_before = _regular_metadata(
        lock_path,
        mode=0o600,
        exact_size=0,
        code="STOP_SOURCE_RESTORATION_CACHE_LOCK_INVALID",
    )
    try:
        descriptor = os.open(lock_path, os.O_RDONLY | _NOFOLLOW)
    except OSError:
        raise RestorationClosedError(
            "STOP_SOURCE_RESTORATION_CACHE_LOCK_INVALID"
        ) from None
    try:
        if _identity(os.fstat(descriptor)) != _identity(lock_before):
            raise RestorationClosedError("STOP_SOURCE_RESTORATION_CACHE_LOCK_INVALID")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RestorationClosedError(
                "STOP_SOURCE_RESTORATION_CACHE_LOCKED"
            ) from None
        except OSError:
            raise RestorationClosedError(
                "STOP_SOURCE_RESTORATION_CACHE_LOCK_INVALID"
            ) from None
        if _identity(os.fstat(descriptor)) != _identity(lock_before):
            raise RestorationClosedError("STOP_SOURCE_RESTORATION_CACHE_LOCK_INVALID")
        _validate_exact_cache_entries(cache, spec)
        yield cache_before
        _validate_exact_cache_entries(cache, spec)
        cache_after = _validate_real_directory(
            cache,
            mode=0o700,
            code="STOP_SOURCE_RESTORATION_CACHE_PERMISSION_INVALID",
        )
        if _identity(cache_after) != _identity(cache_before):
            raise RestorationClosedError(
                "STOP_SOURCE_RESTORATION_CACHE_CONTENT_INVALID"
            )
        if _identity(os.fstat(descriptor)) != _identity(lock_before):
            raise RestorationClosedError("STOP_SOURCE_RESTORATION_CACHE_LOCK_INVALID")
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(descriptor)


def _hash_regular_source(path: Path, source: Source) -> dict[str, str]:
    code = f"STOP_SOURCE_RESTORATION_CACHE_ENTRY_INVALID_{source.role}"
    before = _regular_metadata(path, mode=0o600, exact_size=source.byte_size, code=code)
    try:
        descriptor = os.open(path, os.O_RDONLY | _NOFOLLOW)
    except OSError:
        raise RestorationClosedError(code, role=source.role) from None
    algorithms = {name: hashlib.new(name) for name in source.hashes}
    try:
        opened = os.fstat(descriptor)
        if _identity(opened) != _identity(before):
            raise RestorationClosedError(code, role=source.role)
        total = 0
        while True:
            block = os.read(descriptor, COPY_BLOCK_BYTES)
            if not block:
                break
            total += len(block)
            if total > source.byte_size:
                raise RestorationClosedError(code, role=source.role)
            for digest in algorithms.values():
                digest.update(block)
        after = os.fstat(descriptor)
        if (
            _identity(after) != _identity(opened)
            or total != source.byte_size
            or total != opened.st_size
        ):
            raise RestorationClosedError(code, role=source.role)
    finally:
        os.close(descriptor)
    try:
        final = path.lstat()
    except OSError:
        raise RestorationClosedError(code, role=source.role) from None
    if _identity(final) != _identity(before):
        raise RestorationClosedError(code, role=source.role)
    return {name: digest.hexdigest() for name, digest in algorithms.items()}


def _verify_source_identity(path: Path, source: Source, *, destination: bool) -> None:
    actual = _hash_regular_source(path, source)
    if actual != dict(source.hashes):
        area = "DESTINATION" if destination else "CACHE"
        raise RestorationClosedError(
            f"STOP_SOURCE_RESTORATION_{area}_HASH_MISMATCH_{source.role}",
            role=source.role,
        )


def _verify_complete_cache(cache: Path, spec: RestorationSpec) -> None:
    _parse_v12_manifest(cache, spec)
    for source in spec.sources:
        _verify_source_identity(
            cache / f"{source.filename}.part", source, destination=False
        )


def _copy_readonly_cache_file(
    source_path: Path, destination: Path, source: Source
) -> None:
    source_code = f"STOP_SOURCE_RESTORATION_CACHE_ENTRY_INVALID_{source.role}"
    before = _regular_metadata(
        source_path,
        mode=0o600,
        exact_size=source.byte_size,
        code=source_code,
    )
    source_descriptor: int | None = None
    destination_descriptor: int | None = None
    try:
        source_descriptor = os.open(source_path, os.O_RDONLY | _NOFOLLOW)
        destination_descriptor = os.open(
            destination,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW,
            0o600,
        )
        os.fchmod(destination_descriptor, 0o600)
        opened = os.fstat(source_descriptor)
        if _identity(opened) != _identity(before):
            raise OSError(errno.EIO, "cache source changed")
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
        if copied != source.byte_size or _identity(
            os.fstat(source_descriptor)
        ) != _identity(opened):
            raise OSError(errno.EIO, "cache source changed")
        os.fsync(destination_descriptor)
    except OSError:
        raise RestorationClosedError(
            f"STOP_SOURCE_RESTORATION_INSTALL_COPY_{source.role}", role=source.role
        ) from None
    finally:
        if destination_descriptor is not None:
            os.close(destination_descriptor)
        if source_descriptor is not None:
            os.close(source_descriptor)
    try:
        final = source_path.lstat()
    except OSError:
        raise RestorationClosedError(source_code, role=source.role) from None
    if _identity(final) != _identity(before):
        raise RestorationClosedError(source_code, role=source.role)


def _verify_destination(directory: Path, spec: RestorationSpec) -> None:
    code = "STOP_SOURCE_RESTORATION_INSTALL_VERIFY_FAILED"
    expected = {source.filename for source in spec.sources}
    if _directory_names(directory, code=code) != expected:
        raise RestorationClosedError(code)
    for source in spec.sources:
        path = directory / source.filename
        _regular_metadata(
            path,
            mode=0o600,
            exact_size=source.byte_size,
            code=f"STOP_SOURCE_RESTORATION_INSTALL_VERIFY_{source.role}",
        )
        _verify_source_identity(path, source, destination=True)


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, _DIRECTORY_FLAGS)
    except OSError:
        raise RestorationClosedError(
            "STOP_SOURCE_RESTORATION_FILESYSTEM_SYNC_FAILED"
        ) from None
    try:
        os.fsync(descriptor)
    except OSError:
        raise RestorationClosedError(
            "STOP_SOURCE_RESTORATION_FILESYSTEM_SYNC_FAILED"
        ) from None
    finally:
        os.close(descriptor)


def _safe_cleanup_staging(path: Path | None, allowed_parent: Path) -> None:
    if path is None:
        return
    try:
        if path.parent != allowed_parent or not path.name.startswith(
            ".gate1-v12-cache-restore-"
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
    spec: RestorationSpec,
    *,
    copy_file: CopyFile,
    replace_directory: ReplaceDirectory,
    expected_root_name: str | None,
) -> None:
    total = sum(source.byte_size for source in spec.sources)
    try:
        free = shutil.disk_usage(package_root.parent).free
    except OSError:
        raise RestorationClosedError(
            "STOP_SOURCE_RESTORATION_DESTINATION_SPACE_CHECK_FAILED"
        ) from None
    if free < total + SPACE_MARGIN_BYTES:
        raise RestorationClosedError(
            "STOP_SOURCE_RESTORATION_DESTINATION_SPACE_INSUFFICIENT"
        )
    _assert_v15_pristine(package_root, expected_root_name=expected_root_name)
    staging: Path | None = None
    try:
        staging = Path(
            tempfile.mkdtemp(
                prefix=".gate1-v12-cache-restore-", dir=package_root.parent
            )
        )
        os.chmod(staging, 0o700, follow_symlinks=False)
        staging_metadata = _validate_real_directory(
            staging,
            mode=0o700,
            code="STOP_SOURCE_RESTORATION_INSTALL_STAGING_INVALID",
        )
        parent_metadata = _validate_real_directory(
            package_root.parent,
            mode=None,
            code="STOP_SOURCE_RESTORATION_INSTALL_STAGING_INVALID",
        )
        if staging_metadata.st_dev != parent_metadata.st_dev:
            raise RestorationClosedError(
                "STOP_SOURCE_RESTORATION_INSTALL_STAGING_INVALID"
            )
        for source in spec.sources:
            copy_file(
                cache / f"{source.filename}.part",
                staging / source.filename,
                source,
            )
        _verify_destination(staging, spec)
        _fsync_directory(staging)
        _assert_v15_pristine(package_root, expected_root_name=expected_root_name)
        try:
            replace_directory(staging, package_root / "INPUTS")
        except OSError:
            raise RestorationClosedError(
                "STOP_SOURCE_RESTORATION_INSTALL_ATOMIC_PROMOTION_FAILED"
            ) from None
        staging = None
        _fsync_directory(package_root)
        _validate_real_directory(
            package_root / "INPUTS",
            mode=0o700,
            code="STOP_SOURCE_RESTORATION_INSTALL_VERIFY_FAILED",
        )
        _verify_destination(package_root / "INPUTS", spec)
    except RestorationClosedError:
        raise
    except Exception:
        raise RestorationClosedError("STOP_SOURCE_RESTORATION_INSTALL_FAILED") from None
    finally:
        _safe_cleanup_staging(staging, package_root.parent)


def run_restoration(
    package_root: Path,
    v12_cache_argument: str,
    spec: RestorationSpec,
    *,
    copy_file: CopyFile = _copy_readonly_cache_file,
    replace_directory: ReplaceDirectory = os.replace,
    expected_root_name: str | None = EXPECTED_V15_PACKAGE_ROOT_DIRNAME,
) -> RestorationResult:
    try:
        package_root = package_root.resolve(strict=True)
    except OSError:
        raise RestorationClosedError(
            "STOP_SOURCE_RESTORATION_DESTINATION_STATE_INVALID"
        ) from None
    _assert_v15_pristine(package_root, expected_root_name=expected_root_name)
    cache = _canonical_v12_cache_path(v12_cache_argument, package_root)
    with _locked_readonly_cache(cache, spec):
        _assert_v15_pristine(package_root, expected_root_name=expected_root_name)
        _verify_complete_cache(cache, spec)
        _assert_v15_pristine(package_root, expected_root_name=expected_root_name)
        _install_all(
            package_root,
            cache,
            spec,
            copy_file=copy_file,
            replace_directory=replace_directory,
            expected_root_name=expected_root_name,
        )
    return RestorationResult(
        status="PASS",
        code="SOURCE_RESTORATION_PASS",
        action="RUN_GATE1_ADVANCE",
        terminal=False,
        source_count=len(spec.sources),
    )


def _parse_cli(arguments: Sequence[str]) -> str:
    if len(arguments) != 2 or arguments[0] != "--v12-cache":
        raise RestorationClosedError("STOP_SOURCE_RESTORATION_ARGUMENTS_INVALID")
    value = arguments[1]
    if not value or "\x00" in value:
        raise RestorationClosedError("STOP_SOURCE_RESTORATION_ARGUMENTS_INVALID")
    return value


def _emit(result: RestorationResult) -> None:
    sys.stdout.write(_canonical_json(result.payload()).decode("ascii") + "\n")
    sys.stdout.flush()


def _closed_main(arguments: Sequence[str]) -> RestorationResult:
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:3] != EXPECTED_PYTHON_VERSION
    ):
        raise RestorationClosedError("STOP_SOURCE_RESTORATION_PYTHON_RUNTIME_INVALID")
    cache_argument = _parse_cli(arguments)
    restoration_directory = Path(__file__).absolute().parent
    package_root = restoration_directory.parent
    spec = load_frozen_restoration_spec(restoration_directory)
    return run_restoration(package_root, cache_argument, spec)


def main(arguments: Sequence[str] | None = None) -> int:
    if arguments is None:
        arguments = sys.argv[1:]
    try:
        result = _closed_main(arguments)
    except RestorationClosedError as error:
        result = error.result()
    except BaseException:
        result = RestorationResult(
            status="STOP",
            code="STOP_SOURCE_RESTORATION_CLOSED",
            action="FRESH_V1_5_CUSTODY_REQUIRED",
            terminal=True,
        )
    _emit(result)
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXPECTED_RESTORATION_SPEC_SHA256",
    "EXPECTED_V15_PACKAGE_ROOT_DIRNAME",
    "EXIT_PASS",
    "EXIT_STOP",
    "RESTORATION_PROTOCOL_ID",
    "RestorationClosedError",
    "RestorationResult",
    "RestorationSpec",
    "Source",
    "load_frozen_restoration_spec",
    "main",
    "run_restoration",
]
