#!/usr/bin/env python3
"""Project, freeze, and verify the fixed Gate 1 custodian package.

The packager never recursively copies a working tree. It reads only the
explicit source-to-destination map in :mod:`package_spec`, creates one fixed
top-level package root, writes the outer issuance document, seals the exact
static allowlist, creates a deterministic ZIP, and executes the verifier from a
fresh safe extraction. Scientific inputs must not be present at issuance.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import stat
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

try:
    from .package_spec import (
        PACKAGE_ARCHIVE_NAME,
        PACKAGE_ISSUANCE_RELATIVE,
        PACKAGE_MANIFEST_RELATIVE,
        PACKAGE_ROOT_DIRNAME,
        PACKAGE_SIDECAR_NAME,
        PROJECTED_STATIC_FILES,
        REVISION_CHAIN_RELATIVE,
        RUNTIME_COMPONENT_RELATIVES,
        SOURCE_PROJECTION,
        canonical_json_bytes,
        make_issuance_document,
        make_revision_chain_document,
    )
    from .verify_package_freeze import (
        MAX_STATIC_FILE_BYTES,
        PackageFreezeError,
        _stable_regular_bytes,
        build_manifest_bytes,
        inventory_static_tree,
        verify_package,
    )
except ImportError:  # Direct execution from PACKAGING_DRAFT/.
    from package_spec import (  # type: ignore[no-redef]
        PACKAGE_ARCHIVE_NAME,
        PACKAGE_ISSUANCE_RELATIVE,
        PACKAGE_MANIFEST_RELATIVE,
        PACKAGE_ROOT_DIRNAME,
        PACKAGE_SIDECAR_NAME,
        PROJECTED_STATIC_FILES,
        REVISION_CHAIN_RELATIVE,
        RUNTIME_COMPONENT_RELATIVES,
        SOURCE_PROJECTION,
        canonical_json_bytes,
        make_issuance_document,
        make_revision_chain_document,
    )
    from verify_package_freeze import (  # type: ignore[no-redef]
        MAX_STATIC_FILE_BYTES,
        PackageFreezeError,
        _stable_regular_bytes,
        build_manifest_bytes,
        inventory_static_tree,
        verify_package,
    )


BUILDER_PROTOCOL_ID = "LINCS_LJP_GATE1_EXTERNAL_PACKAGE_BUILDER_V2_5_20260821"
FIXED_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
MAX_TOTAL_STATIC_BYTES = 256 * 1024 * 1024

_UNRESOLVED_TOKEN = re.compile(
    rb"\{\{[^{}\r\n]{1,256}\}\}|"
    rb"(?<![A-Za-z0-9_])(?:TODO|TBD)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_YUFEE_DRAFT_TOKEN = re.compile(
    rb"(?<![A-Za-z0-9_])PLACEHOLDER(?![A-Za-z0-9_])|"
    rb"(?<![A-Za-z0-9_])INTERNAL[ _-]+PACKAGER(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_TEXT_SUFFIXES = frozenset(
    {
        ".csv",
        ".json",
        ".md",
        ".py",
        ".rst",
        ".sh",
        ".toml",
        ".tsv",
        ".txt",
        ".yaml",
        ".yml",
    }
)


class PackageBuildError(RuntimeError):
    """Closed external-build failure carrying only a stable code."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class PackageBuildResult:
    file_count: int
    canonical_root_sha256: str
    zip_sha256: str


def _fail(code: str) -> None:
    raise PackageBuildError(code)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _safe_existing_directory(path: Path | str, *, code: str) -> Path:
    candidate = Path(path)
    try:
        metadata = candidate.lstat()
        resolved = candidate.resolve(strict=True)
    except OSError:
        _fail(code)
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
        _fail(code)
    return resolved


def _path_absent(path: Path, *, code: str) -> None:
    try:
        path.lstat()
    except FileNotFoundError:
        return
    except OSError:
        _fail(code)
    _fail(code)


def _write_exclusive(path: Path, content: bytes, *, mode: int) -> None:
    descriptor = -1
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            mode,
        )
        view = memoryview(content)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                _fail("BUILD_OUTPUT_WRITE_FAILED")
            view = view[written:]
        os.fsync(descriptor)
    except FileExistsError:
        _fail("BUILD_OUTPUT_ALREADY_EXISTS")
    except PackageBuildError:
        raise
    except OSError:
        _fail("BUILD_OUTPUT_WRITE_FAILED")
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _issued_mode(relative: str) -> int:
    return 0o755 if relative.endswith(".sh") else 0o644


def _reject_unresolved_content(relative: str, content: bytes) -> None:
    if _UNRESOLVED_TOKEN.search(content) is not None:
        _fail("BUILD_UNRESOLVED_TOKEN_FOUND")
    if Path(relative).suffix.casefold() in _TEXT_SUFFIXES:
        first = PurePosixPath(relative).parts[0]
        if first not in {"EXECUTION", "RETURN_CONTRACT"} and _YUFEE_DRAFT_TOKEN.search(
            content
        ):
            _fail("BUILD_CUSTODIAN_DRAFT_MARKER_FOUND")


def _mkdir_exact(path: Path, mode: int) -> None:
    try:
        os.mkdir(path, mode)
    except FileExistsError:
        _fail("BUILD_PROJECTION_TARGET_EXISTS")
    except OSError:
        _fail("BUILD_PROJECTION_DIRECTORY_FAILED")


def project_package_tree(
    runner_root: Path | str,
    design_root: Path | str,
    output_parent: Path | str,
) -> Path:
    """Create one unsigned projection with an empty INPUTS directory.

    The caller supplies an existing output parent in which the fixed package
    root name does not yet exist. No recursive discovery is used.
    """

    authorities = {
        "runner": _safe_existing_directory(
            runner_root, code="BUILD_RUNNER_ROOT_INVALID"
        ),
        "design": _safe_existing_directory(
            design_root, code="BUILD_DESIGN_ROOT_INVALID"
        ),
        "packaging": Path(__file__).resolve(strict=True).parent,
    }
    parent = _safe_existing_directory(
        output_parent, code="BUILD_PROJECTION_PARENT_INVALID"
    )
    target = parent / PACKAGE_ROOT_DIRNAME
    _path_absent(target, code="BUILD_PROJECTION_TARGET_EXISTS")

    entries: dict[str, bytes] = {}
    for authority, source_relative, destination in SOURCE_PROJECTION:
        source_root = authorities.get(authority)
        if source_root is None:
            _fail("BUILD_SOURCE_AUTHORITY_INVALID")
        source = source_root / source_relative
        try:
            resolved_source = source.resolve(strict=True)
        except OSError:
            _fail("BUILD_ALLOWLIST_SOURCE_MISSING")
        if not _is_relative_to(resolved_source, source_root):
            _fail("BUILD_ALLOWLIST_SOURCE_ESCAPES_ROOT")
        try:
            content = _stable_regular_bytes(
                resolved_source, maximum_bytes=MAX_STATIC_FILE_BYTES
            )
        except PackageFreezeError as exc:
            raise PackageBuildError(f"BUILD_SOURCE_{exc.code}") from None
        if destination in entries:
            _fail("BUILD_ALLOWLIST_DESTINATION_DUPLICATE")
        _reject_unresolved_content(destination, content)
        entries[destination] = content

    expected_source_destinations = set(PROJECTED_STATIC_FILES) - {
        PACKAGE_ISSUANCE_RELATIVE,
        REVISION_CHAIN_RELATIVE,
    }
    if set(entries) != expected_source_destinations:
        _fail("BUILD_ALLOWLIST_PROJECTION_MISMATCH")
    runtime_hashes = {
        relative: hashlib.sha256(entries[relative]).hexdigest()
        for relative in RUNTIME_COMPONENT_RELATIVES
    }
    revision_chain = canonical_json_bytes(make_revision_chain_document()) + b"\n"
    _reject_unresolved_content(REVISION_CHAIN_RELATIVE, revision_chain)
    entries[REVISION_CHAIN_RELATIVE] = revision_chain
    issuance = canonical_json_bytes(make_issuance_document(runtime_hashes)) + b"\n"
    _reject_unresolved_content(PACKAGE_ISSUANCE_RELATIVE, issuance)
    entries[PACKAGE_ISSUANCE_RELATIVE] = issuance
    if set(entries) != set(PROJECTED_STATIC_FILES):
        _fail("BUILD_ALLOWLIST_PROJECTION_MISMATCH")

    total = sum(len(content) for content in entries.values())
    if total > MAX_TOTAL_STATIC_BYTES:
        _fail("BUILD_STATIC_TREE_TOO_LARGE")

    _mkdir_exact(target, 0o755)
    directories = {"INPUTS"}
    for relative in entries:
        parent_parts = PurePosixPath(relative).parts[:-1]
        for index in range(1, len(parent_parts) + 1):
            directories.add("/".join(parent_parts[:index]))
    for relative in sorted(
        directories,
        key=lambda value: (
            len(PurePosixPath(value).parts),
            value.encode("utf-8"),
        ),
    ):
        _mkdir_exact(target / relative, 0o700 if relative == "INPUTS" else 0o755)
    for relative in sorted(entries, key=lambda value: value.encode("utf-8")):
        _write_exclusive(
            target / relative, entries[relative], mode=_issued_mode(relative)
        )

    try:
        inventory = inventory_static_tree(target, manifest_requirement="ABSENT")
    except PackageFreezeError as exc:
        raise PackageBuildError(exc.code) from None
    if set(inventory.files) != set(PROJECTED_STATIC_FILES):
        _fail("BUILD_ALLOWLIST_PROJECTION_MISMATCH")
    return target


def seal_projected_tree(package_root: Path | str):
    """Write the one internal manifest and verify the exact projection."""

    root = Path(package_root)
    if root.name != PACKAGE_ROOT_DIRNAME:
        _fail("BUILD_PACKAGE_ROOT_NAME_INVALID")
    try:
        inventory = inventory_static_tree(root, manifest_requirement="ABSENT")
    except PackageFreezeError as exc:
        raise PackageBuildError(exc.code) from None
    if set(inventory.files) != set(PROJECTED_STATIC_FILES):
        _fail("BUILD_ALLOWLIST_PROJECTION_MISMATCH")
    hashes: dict[str, str] = {}
    total = 0
    for relative, path in inventory.files.items():
        content = _stable_regular_bytes(path, maximum_bytes=MAX_STATIC_FILE_BYTES)
        _reject_unresolved_content(relative, content)
        total += len(content)
        if total > MAX_TOTAL_STATIC_BYTES:
            _fail("BUILD_STATIC_TREE_TOO_LARGE")
        hashes[relative] = hashlib.sha256(content).hexdigest()
    manifest_bytes = build_manifest_bytes(hashes)
    manifest_path = inventory.root / PACKAGE_MANIFEST_RELATIVE
    _write_exclusive(manifest_path, manifest_bytes, mode=0o644)
    try:
        return verify_package(inventory.root)
    except PackageFreezeError as exc:
        try:
            manifest_path.unlink()
        except OSError:
            pass
        raise PackageBuildError(exc.code) from None


def _zip_info(name: str, *, directory: bool) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=FIXED_ZIP_TIMESTAMP)
    info.create_system = 3
    info.compress_type = zipfile.ZIP_STORED
    info.comment = b""
    info.extra = b""
    info.internal_attr = 0
    mode = stat.S_IFDIR | (0o700 if name.endswith("/INPUTS/") else 0o755)
    if not directory:
        relative = name.removeprefix(f"{PACKAGE_ROOT_DIRNAME}/")
        mode = stat.S_IFREG | _issued_mode(relative)
    info.external_attr = (mode & 0xFFFF) << 16
    if directory:
        info.external_attr |= 0x10
    return info


def _write_deterministic_zip(path: Path, entries: dict[str, bytes]) -> None:
    descriptor = -1
    file_handle = None
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o644,
        )
        file_handle = os.fdopen(descriptor, "wb")
        descriptor = -1
        with zipfile.ZipFile(
            file_handle,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=False,
        ) as archive:
            directory_names = (
                f"{PACKAGE_ROOT_DIRNAME}/",
                f"{PACKAGE_ROOT_DIRNAME}/INPUTS/",
            )
            names = [
                *directory_names,
                *(f"{PACKAGE_ROOT_DIRNAME}/{relative}" for relative in entries),
            ]
            for name in sorted(names, key=lambda value: value.encode("utf-8")):
                if name in directory_names:
                    archive.writestr(_zip_info(name, directory=True), b"")
                else:
                    relative = name.removeprefix(f"{PACKAGE_ROOT_DIRNAME}/")
                    archive.writestr(
                        _zip_info(name, directory=False), entries[relative]
                    )
        file_handle.flush()
        os.fsync(file_handle.fileno())
        file_handle.close()
        file_handle = None
    except FileExistsError:
        _fail("BUILD_OUTPUT_ALREADY_EXISTS")
    except PackageBuildError:
        raise
    except (OSError, ValueError, zipfile.BadZipFile):
        _fail("BUILD_ZIP_WRITE_FAILED")
    finally:
        if file_handle is not None:
            file_handle.close()
        if descriptor >= 0:
            os.close(descriptor)


def _expected_zip_names(expected_files: set[str]) -> set[str]:
    return {
        f"{PACKAGE_ROOT_DIRNAME}/",
        f"{PACKAGE_ROOT_DIRNAME}/INPUTS/",
        *(f"{PACKAGE_ROOT_DIRNAME}/{relative}" for relative in expected_files),
    }


def _validate_zip_structure(path: Path, expected_files: set[str]) -> None:
    expected_names = _expected_zip_names(expected_files)
    try:
        with zipfile.ZipFile(path, "r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if (
                archive.comment != b""
                or len(names) != len(set(names))
                or set(names) != expected_names
                or names != sorted(names, key=lambda value: value.encode("utf-8"))
            ):
                _fail("BUILD_ZIP_STRUCTURE_INVALID")
            for info in infos:
                directory = info.filename in {
                    f"{PACKAGE_ROOT_DIRNAME}/",
                    f"{PACKAGE_ROOT_DIRNAME}/INPUTS/",
                }
                unix_mode = info.external_attr >> 16
                expected_mode = stat.S_IFDIR | (
                    0o700 if info.filename.endswith("/INPUTS/") else 0o755
                )
                if not directory:
                    relative = info.filename.removeprefix(f"{PACKAGE_ROOT_DIRNAME}/")
                    expected_mode = stat.S_IFREG | _issued_mode(relative)
                parts = PurePosixPath(info.filename.rstrip("/")).parts
                if (
                    not parts
                    or parts[0] != PACKAGE_ROOT_DIRNAME
                    or any(part in {"", ".", ".."} for part in parts)
                    or info.date_time != FIXED_ZIP_TIMESTAMP
                    or info.compress_type != zipfile.ZIP_STORED
                    or info.create_system != 3
                    or info.comment != b""
                    or info.extra != b""
                    or bool(info.flag_bits & 0x1)
                    or unix_mode != expected_mode
                    or directory != info.is_dir()
                ):
                    _fail("BUILD_ZIP_METADATA_INVALID")
    except PackageBuildError:
        raise
    except (OSError, zipfile.BadZipFile, UnicodeError):
        _fail("BUILD_ZIP_STRUCTURE_INVALID")


def _safe_extract(
    archive_path: Path, destination: Path, expected_files: set[str]
) -> Path:
    _validate_zip_structure(archive_path, expected_files)
    root = destination / PACKAGE_ROOT_DIRNAME
    _mkdir_exact(root, 0o755)
    _mkdir_exact(root / "INPUTS", 0o700)
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                relative = info.filename.removeprefix(f"{PACKAGE_ROOT_DIRNAME}/")
                target = root / relative
                target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                content = archive.read(info)
                if len(content) > MAX_STATIC_FILE_BYTES:
                    _fail("BUILD_FRESH_EXTRACT_FILE_TOO_LARGE")
                _write_exclusive(target, content, mode=_issued_mode(relative))
    except PackageBuildError:
        raise
    except (OSError, RuntimeError, zipfile.BadZipFile):
        _fail("BUILD_FRESH_EXTRACT_FAILED")
    try:
        top_entries = [entry.name for entry in os.scandir(destination)]
    except OSError:
        _fail("BUILD_FRESH_EXTRACT_FAILED")
    if top_entries != [PACKAGE_ROOT_DIRNAME]:
        _fail("BUILD_FRESH_EXTRACT_ROOT_SHAPE_INVALID")
    return root


def verify_fresh_extract(
    archive_path: Path | str,
    *,
    expected_root_sha256: str,
) -> PackageBuildResult:
    """Safely extract to a new directory and execute the in-package verifier."""

    archive = Path(archive_path)
    if archive.name != PACKAGE_ARCHIVE_NAME:
        _fail("BUILD_OUTPUT_NAME_INVALID")
    try:
        archive_bytes = _stable_regular_bytes(
            archive, maximum_bytes=MAX_TOTAL_STATIC_BYTES + 16 * 1024 * 1024
        )
        with tempfile.TemporaryDirectory(prefix="gate1_fresh_extract_") as temporary:
            destination = Path(temporary)
            extracted_root = _safe_extract(
                archive,
                destination,
                set(PROJECTED_STATIC_FILES) | {PACKAGE_MANIFEST_RELATIVE},
            )
            verifier = extracted_root / "EXECUTION/verify_package_freeze.py"
            environment = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
            }
            completed = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    str(verifier),
                    "--package-root",
                    str(extracted_root),
                ],
                cwd=extracted_root,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120,
                check=False,
            )
            expected_stdout = (
                "PACKAGE FREEZE PASS "
                f"files={len(PROJECTED_STATIC_FILES)} "
                f"canonical_root_sha256={expected_root_sha256}\n"
            ).encode("ascii")
            if (
                completed.returncode != 0
                or completed.stdout != expected_stdout
                or completed.stderr != b""
            ):
                _fail("BUILD_FRESH_EXTRACT_IN_PACKAGE_VERIFY_FAILED")
            verified = verify_package(extracted_root)
    except PackageFreezeError as exc:
        raise PackageBuildError("BUILD_FRESH_EXTRACT_FREEZE_FAILED") from exc
    except PackageBuildError:
        raise
    except (OSError, subprocess.SubprocessError):
        _fail("BUILD_FRESH_EXTRACT_FAILED")
    if verified.canonical_root_sha256 != expected_root_sha256:
        _fail("BUILD_FRESH_EXTRACT_ROOT_MISMATCH")
    return PackageBuildResult(
        verified.file_count,
        verified.canonical_root_sha256,
        hashlib.sha256(archive_bytes).hexdigest(),
    )


def build_issued_package(
    runner_root: Path | str,
    design_root: Path | str,
    output_directory: Path | str,
) -> PackageBuildResult:
    """Build the fixed final names from the exact source projection."""

    output = _safe_existing_directory(
        output_directory, code="BUILD_OUTPUT_DIRECTORY_INVALID"
    )
    archive_path = output / PACKAGE_ARCHIVE_NAME
    sidecar_path = output / PACKAGE_SIDECAR_NAME
    _path_absent(archive_path, code="BUILD_OUTPUT_ALREADY_EXISTS")
    _path_absent(sidecar_path, code="BUILD_OUTPUT_ALREADY_EXISTS")

    archive_created = False
    sidecar_created = False
    try:
        with tempfile.TemporaryDirectory(prefix="gate1_projection_") as temporary:
            package_root = project_package_tree(runner_root, design_root, temporary)
            sealed = seal_projected_tree(package_root)
            inventory = inventory_static_tree(
                package_root, manifest_requirement="REQUIRED"
            )
            entries = {
                relative: _stable_regular_bytes(
                    path, maximum_bytes=MAX_STATIC_FILE_BYTES
                )
                for relative, path in inventory.files.items()
            }
            _write_deterministic_zip(archive_path, entries)
            archive_created = True
            _validate_zip_structure(archive_path, set(entries))
            result = verify_fresh_extract(
                archive_path,
                expected_root_sha256=sealed.canonical_root_sha256,
            )
            sidecar = f"{result.zip_sha256}  {PACKAGE_ARCHIVE_NAME}\n".encode("ascii")
            _write_exclusive(sidecar_path, sidecar, mode=0o644)
            sidecar_created = True
            return result
    except Exception:
        for created, path in (
            (sidecar_created, sidecar_path),
            (archive_created, archive_path),
        ):
            if created:
                try:
                    path.unlink()
                except OSError:
                    pass
        raise


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the fixed frozen Gate 1 custodian package"
    )
    parser.add_argument("--runner-root", required=True)
    parser.add_argument("--design-root", required=True)
    parser.add_argument("--output-directory", required=True)
    arguments = parser.parse_args(argv)
    try:
        result = build_issued_package(
            arguments.runner_root,
            arguments.design_root,
            arguments.output_directory,
        )
    except PackageBuildError as exc:
        print(f"PACKAGE BUILD STOP: {exc.code}", file=sys.stderr)
        return 2
    except Exception:
        print("PACKAGE BUILD STOP: BUILD_INTERNAL_FAILURE", file=sys.stderr)
        return 2
    print(
        "PACKAGE BUILD PASS "
        f"protocol_id={BUILDER_PROTOCOL_ID} "
        f"files={result.file_count} "
        f"canonical_root_sha256={result.canonical_root_sha256} "
        f"zip_sha256={result.zip_sha256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
