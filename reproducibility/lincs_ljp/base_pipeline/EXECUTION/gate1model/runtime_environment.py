"""Stdlib-only verification of the issued numerical runtime lock.

The verifier deliberately separates the signed expected lock from the
observed machine profile.  It never reads Gate 1 inputs, outcomes, state,
caches, or return artifacts.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import plistlib
import stat
import sys
import sysconfig
from typing import Mapping
import unicodedata


RUNTIME_LOCK_PROTOCOL = "LINCS_LJP_GATE1_NUMERICAL_RUNTIME_LOCK_V1_20260821"
TREE_ALGORITHM = "WHEEL_RECORD_STABLE_TREE_SHA256_V1"
NATIVE_ALGORITHM = "WHEEL_NATIVE_FILE_SHA256_V1"
STDLIB_TREE_ALGORITHM = "CPYTHON_STDLIB_TREE_SHA256_V1"
STDLIB_NATIVE_ALGORITHM = "CPYTHON_LIB_DYNLOAD_SHA256_V1"
FRAMEWORK_DYLIB_ALGORITHM = "CPYTHON_FRAMEWORK_PRIVATE_DYLIB_SHA256_V1"
MAX_LOCK_BYTES = 1_000_000
MAX_RECORD_BYTES = 10_000_000
MAX_HASHED_FILE_BYTES = 256 * 1024 * 1024
_DISTRIBUTIONS = ("h5py", "numpy", "scipy")
_ENVIRONMENT_PREFIXES = (
    "BLAS_",
    "DYLD_",
    "HDF5_",
    "LAPACK_",
    "NPY_",
    "SCIPY_",
)
_ENVIRONMENT_NAMES = frozenset(
    {
        "MKL_CBWR",
        "MKL_DEBUG_CPU_TYPE",
        "OPENBLAS_CORETYPE",
        "OPENBLAS_VERBOSE",
    }
)


class RuntimeLockContractError(RuntimeError):
    """The issued expected lock is malformed or internally inconsistent."""


class RuntimeEnvironmentMismatch(RuntimeError):
    """The observed execution environment differs from the issued lock."""


def _contract(condition: bool) -> None:
    if not condition:
        raise RuntimeLockContractError("RUNTIME_LOCK_CONTRACT_INVALID") from None


def _match(condition: bool) -> None:
    if not condition:
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError):
        raise RuntimeLockContractError("RUNTIME_LOCK_CONTRACT_INVALID") from None


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _hex_sha256(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and value != "0" * 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _strict_json(path: Path) -> dict[str, object]:
    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            _contract(type(key) is str and key not in result)
            result[key] = value
        return result

    try:
        info = path.lstat()
        _contract(
            stat.S_ISREG(info.st_mode)
            and not path.is_symlink()
            and info.st_nlink == 1
            and info.st_size <= MAX_LOCK_BYTES
        )
        value = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates
        )
    except RuntimeLockContractError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise RuntimeLockContractError("RUNTIME_LOCK_CONTRACT_INVALID") from None
    _contract(type(value) is dict)
    return value


def _load_runtime_lock(path: Path) -> Mapping[str, object]:
    """Load and schema-check the immutable expected runtime profile."""

    lock = _strict_json(path)
    _contract(
        set(lock)
        == {
            "cross_machine_bitwise_portability_claimed",
            "distributions",
            "interpreter",
            "load_policy",
            "numpy_build_profile",
            "official_data_required",
            "operating_system",
            "parity",
            "protocol_id",
            "schema_version",
            "single_thread_environment",
            "status",
        }
        and lock.get("protocol_id") == RUNTIME_LOCK_PROTOCOL
        and lock.get("schema_version") == "1.0"
        and lock.get("status") == "ISSUED_EXACT_TARGET_EMPIRICAL_PARITY_REQUIRED"
        and lock.get("cross_machine_bitwise_portability_claimed") is False
        and lock.get("official_data_required") is False
    )
    distributions = lock.get("distributions")
    _contract(type(distributions) is dict and tuple(sorted(distributions)) == _DISTRIBUTIONS)
    for name in _DISTRIBUTIONS:
        value = distributions.get(name)
        _contract(
            type(value) is dict
            and set(value)
            == {
                "external_console_scripts",
                "internal_file_count",
                "metadata_sha256",
                "native_file_count",
                "native_manifest_sha256",
                "record_tree_sha256",
                "source_wheel_archive_sha256",
                "source_wheel_filename",
                "top_level_roots",
                "version",
                "wheel_metadata_sha256",
                "wheel_tags",
            }
        )
        roots = value.get("top_level_roots")
        scripts = value.get("external_console_scripts")
        tags = value.get("wheel_tags")
        _contract(
            type(value.get("version")) is str
            and value.get("version") != ""
            and type(value.get("source_wheel_filename")) is str
            and str(value.get("source_wheel_filename")).endswith(".whl")
            and _hex_sha256(value.get("source_wheel_archive_sha256"))
            and _hex_sha256(value.get("metadata_sha256"))
            and _hex_sha256(value.get("wheel_metadata_sha256"))
            and _hex_sha256(value.get("record_tree_sha256"))
            and _hex_sha256(value.get("native_manifest_sha256"))
            and type(value.get("internal_file_count")) is int
            and int(value.get("internal_file_count")) > 0
            and type(value.get("native_file_count")) is int
            and int(value.get("native_file_count")) > 0
            and type(roots) is list
            and len(roots) == 2
            and all(
                type(root) is str
                and root != ""
                and "/" not in root
                and "\\" not in root
                and root not in {".", ".."}
                for root in roots
            )
            and roots == sorted(roots, key=lambda item: item.encode("utf-8"))
            and len(set(root.casefold() for root in roots)) == len(roots)
            and type(scripts) is list
            and scripts
            == sorted(scripts, key=lambda item: item.encode("utf-8"))
            and len(set(scripts)) == len(scripts)
            and all(
                type(script) is str and script.startswith("../../../bin/")
                for script in scripts
            )
            and type(tags) is list
            and len(tags) > 0
            and tags == sorted(tags, key=lambda item: item.encode("utf-8"))
            and len(set(tags)) == len(tags)
            and all(type(tag) is str and tag != "" for tag in tags)
        )
    _contract(
        type(lock.get("interpreter")) is dict
        and type(lock.get("load_policy")) is dict
        and type(lock.get("numpy_build_profile")) is dict
        and type(lock.get("operating_system")) is dict
        and type(lock.get("parity")) is dict
        and type(lock.get("single_thread_environment")) is dict
    )
    _contract(
        set(lock["single_thread_environment"])
        == {
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        }
        and set(lock["single_thread_environment"].values()) == {"1"}
    )
    interpreter = lock["interpreter"]
    operating_system = lock["operating_system"]
    numpy_profile = lock["numpy_build_profile"]
    load_policy = lock["load_policy"]
    _contract(
        set(interpreter)
        == {
            "base_executable_sha256",
            "build_identity_sha256",
            "byteorder",
            "framework_binary_sha256",
            "framework_private_dylib_entry_count",
            "framework_private_dylib_manifest_sha256",
            "implementation",
            "launched_executable_sha256",
            "libpython_sha256",
            "machine",
            "python",
            "stdlib_entry_count",
            "stdlib_native_entry_count",
            "stdlib_native_manifest_sha256",
            "stdlib_tree_sha256",
        }
        and all(
            _hex_sha256(interpreter[key])
            for key in (
                "base_executable_sha256",
                "build_identity_sha256",
                "framework_binary_sha256",
                "framework_private_dylib_manifest_sha256",
                "launched_executable_sha256",
                "libpython_sha256",
                "stdlib_native_manifest_sha256",
                "stdlib_tree_sha256",
            )
        )
        and all(
            type(interpreter[key]) is str and interpreter[key] != ""
            for key in ("byteorder", "implementation", "machine", "python")
        )
        and all(
            type(interpreter[key]) is int and interpreter[key] > 0
            for key in (
                "framework_private_dylib_entry_count",
                "stdlib_entry_count",
                "stdlib_native_entry_count",
            )
        )
        and set(operating_system)
        == {
            "darwin_kernel_version",
            "darwin_release",
            "machine",
            "product_build_version",
            "product_version",
            "system",
        }
        and all(type(value) is str and value != "" for value in operating_system.values())
        and set(numpy_profile)
        == {"blas", "canonical_config_sha256", "lapack"}
        and type(numpy_profile["blas"]) is str
        and type(numpy_profile["lapack"]) is str
        and _hex_sha256(numpy_profile["canonical_config_sha256"])
        and set(load_policy)
        == {
            "dont_write_bytecode",
            "hazardous_environment_controls_absent",
            "ignore_environment",
            "isolated",
            "no_site",
            "no_user_site",
            "permitted_site_packages_top_level",
            "python_stdlib_zip_absent",
            "pycache_prefix",
            "pycache_prefix_is_directory",
            "pth_processed",
            "safe_path",
            "site_packages_derivation",
            "sitecustomize_processed",
            "sys_path_exact_order",
            "sys_path_policy",
            "usercustomize_processed",
        }
    )
    boolean_load_keys = set(load_policy) - {
        "permitted_site_packages_top_level",
        "pycache_prefix",
        "pycache_prefix_is_directory",
        "site_packages_derivation",
        "sys_path_policy",
    }
    permitted = load_policy["permitted_site_packages_top_level"]
    _contract(
        all(type(load_policy[key]) is bool for key in boolean_load_keys)
        and load_policy["dont_write_bytecode"] is True
        and load_policy["hazardous_environment_controls_absent"] is True
        and load_policy["ignore_environment"] is True
        and load_policy["isolated"] is True
        and load_policy["no_site"] is True
        and load_policy["no_user_site"] is True
        and load_policy["python_stdlib_zip_absent"] is True
        and load_policy["pycache_prefix"] == "/dev/null"
        and load_policy["pycache_prefix_is_directory"] is False
        and load_policy["pth_processed"] is False
        and load_policy["safe_path"] is True
        and load_policy["sitecustomize_processed"] is False
        and load_policy["sys_path_exact_order"] is True
        and load_policy["sys_path_policy"]
        == "BASE_STDLIB_SITE_THEN_FIXED_PROJECT_V1"
        and load_policy["usercustomize_processed"] is False
        and load_policy["site_packages_derivation"]
        == "ACTIVATED_VENV_PYVENV_CFG_V1"
        and type(permitted) is list
        and all(type(value) is str and value != "" for value in permitted)
        and permitted == sorted(permitted, key=lambda value: value.encode("utf-8"))
        and len(set(value.casefold() for value in permitted)) == len(permitted)
    )
    expected_parity_sha256(lock)
    return lock


def load_runtime_lock(path: Path) -> Mapping[str, object]:
    """Load and schema-check the immutable expected runtime profile."""

    try:
        return _load_runtime_lock(path)
    except RuntimeLockContractError:
        raise
    except Exception:
        raise RuntimeLockContractError("RUNTIME_LOCK_CONTRACT_INVALID") from None


def _safe_regular_digest(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    try:
        info = path.lstat()
        _match(
            stat.S_ISREG(info.st_mode)
            and not path.is_symlink()
            and info.st_nlink == 1
            and 0 <= info.st_size <= MAX_HASHED_FILE_BYTES
        )
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        after = path.lstat()
        _match(
            stat.S_ISREG(after.st_mode)
            and not path.is_symlink()
            and after.st_nlink == 1
            and (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            == (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        )
    except RuntimeEnvironmentMismatch:
        raise
    except OSError:
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    return digest.hexdigest(), info.st_size


def _expected_mapping(lock: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = lock.get(key)
    _contract(type(value) is dict)
    return value


def _fixed_directory(path: Path) -> Path:
    try:
        _match(path.is_absolute())
        info = path.lstat()
        _match(stat.S_ISDIR(info.st_mode) and not path.is_symlink())
        resolved = path.resolve(strict=True)
    except RuntimeEnvironmentMismatch:
        raise
    except OSError:
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    _match(path == resolved)
    return resolved


def _site_packages_root() -> Path:
    candidates: list[Path] = []
    for value in sys.path:
        if type(value) is not str or value == "":
            continue
        path = Path(value)
        if path.name == "site-packages":
            candidates.append(path)
    _match(len(candidates) == 1)
    return _fixed_directory(candidates[0])


def _site_packages_top_level(root: Path) -> list[str]:
    names: list[str] = []
    folded: set[str] = set()
    try:
        with os.scandir(root) as entries:
            ordered = sorted(entries, key=lambda entry: entry.name.encode("utf-8"))
        for entry in ordered:
            name = entry.name
            _match(
                name != ""
                and unicodedata.normalize("NFC", name) == name
                and name.casefold() not in folded
                and not entry.is_symlink()
                and (entry.is_dir(follow_symlinks=False) or entry.is_file(follow_symlinks=False))
            )
            folded.add(name.casefold())
            names.append(name)
    except RuntimeEnvironmentMismatch:
        raise
    except (OSError, UnicodeError):
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    return names


def _read_small_regular(path: Path, limit: int) -> bytes:
    try:
        info = path.lstat()
        _match(
            stat.S_ISREG(info.st_mode)
            and not path.is_symlink()
            and info.st_nlink == 1
            and 0 <= info.st_size <= limit
        )
        raw = path.read_bytes()
    except RuntimeEnvironmentMismatch:
        raise
    except OSError:
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    _match(len(raw) == info.st_size)
    return raw


def _path_absent_by_lstat(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    return False


def _record_digest(encoded: str) -> str:
    _match(type(encoded) is str and encoded.startswith("sha256="))
    token = encoded.removeprefix("sha256=")
    _match(token != "" and "=" not in token)
    try:
        raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
    except Exception:
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    _match(len(raw) == 32)
    return raw.hex()


def _environment_controls_are_clean() -> bool:
    thread_names = {
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    }
    for name in os.environ:
        if name in thread_names:
            continue
        if name in _ENVIRONMENT_NAMES or name.startswith(_ENVIRONMENT_PREFIXES):
            return False
        if name.startswith(("MKL_", "OPENBLAS_", "OMP_", "VECLIB_")):
            return False
    return True


def _is_native(relative: str) -> bool:
    name = PurePosixPath(relative).name
    return name.endswith(".so") or ".so." in name or name.endswith(".dylib")


def _projection_entry(
    path: Path, relative: str, *, allowed_symlink_root: Path
) -> dict[str, object]:
    _match(
        relative != ""
        and "\\" not in relative
        and unicodedata.normalize("NFC", relative) == relative
    )
    try:
        info = path.lstat()
    except OSError:
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    if stat.S_ISLNK(info.st_mode):
        try:
            target = os.readlink(path)
        except OSError:
            raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
        _match(
            target != ""
            and not Path(target).is_absolute()
            and unicodedata.normalize("NFC", target) == target
        )
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(allowed_symlink_root)
        except (OSError, ValueError):
            raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
        digest, size = _safe_regular_digest(resolved)
        return {
            "path": relative,
            "resolved_sha256": digest,
            "resolved_size": size,
            "target": target,
            "type": "SYMLINK",
        }
    _match(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
    digest, size = _safe_regular_digest(path)
    return {"path": relative, "sha256": digest, "size": size, "type": "FILE"}


def _observe_stdlib_tree(stdlib: Path) -> dict[str, object]:
    entries: list[dict[str, object]] = []
    folded: set[str] = set()
    try:
        for directory, names, files in os.walk(stdlib, topdown=True, followlinks=False):
            directory_path = Path(directory)
            relative_directory = directory_path.relative_to(stdlib)
            names.sort(key=lambda value: value.encode("utf-8"))
            files.sort(key=lambda value: value.encode("utf-8"))
            retained_names: list[str] = []
            for name in names:
                if name == "__pycache__" or (
                    relative_directory == Path() and name == "site-packages"
                ):
                    continue
                child = directory_path / name
                info = child.lstat()
                relative = child.relative_to(stdlib).as_posix()
                _match(
                    unicodedata.normalize("NFC", relative) == relative
                    and relative.casefold() not in folded
                )
                folded.add(relative.casefold())
                if stat.S_ISLNK(info.st_mode):
                    entries.append(
                        _projection_entry(
                            child,
                            relative,
                            allowed_symlink_root=stdlib.parents[1],
                        )
                    )
                    continue
                _match(stat.S_ISDIR(info.st_mode))
                entries.append({"path": relative, "type": "DIRECTORY"})
                retained_names.append(name)
            names[:] = retained_names
            for name in files:
                child = directory_path / name
                relative = child.relative_to(stdlib).as_posix()
                _match(
                    not relative.endswith(".pyc")
                    and unicodedata.normalize("NFC", relative) == relative
                    and relative.casefold() not in folded
                )
                folded.add(relative.casefold())
                entries.append(
                    _projection_entry(
                        child,
                        relative,
                        allowed_symlink_root=stdlib.parents[1],
                    )
                )
    except RuntimeEnvironmentMismatch:
        raise
    except (OSError, UnicodeError, ValueError):
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    entries.sort(key=lambda value: str(value["path"]).encode("utf-8"))
    native = [
        entry
        for entry in entries
        if str(entry["path"]).startswith("lib-dynload/")
    ]
    tree_payload = {"algorithm": STDLIB_TREE_ALGORITHM, "entries": entries}
    native_payload = {"algorithm": STDLIB_NATIVE_ALGORITHM, "entries": native}
    return {
        "stdlib_entry_count": len(entries),
        "stdlib_native_entry_count": len(native),
        "stdlib_native_manifest_sha256": _sha256_bytes(
            _canonical_bytes(native_payload)
        ),
        "stdlib_tree_sha256": _sha256_bytes(_canonical_bytes(tree_payload)),
    }


def _observe_framework_dylibs(framework_library: Path) -> dict[str, object]:
    entries: list[dict[str, object]] = []
    folded: set[str] = set()
    try:
        for path in sorted(
            framework_library.glob("*.dylib"),
            key=lambda value: value.name.encode("utf-8"),
        ):
            relative = path.name
            _match(
                unicodedata.normalize("NFC", relative) == relative
                and relative.casefold() not in folded
            )
            folded.add(relative.casefold())
            entries.append(
                _projection_entry(
                    path,
                    relative,
                    allowed_symlink_root=framework_library.parent,
                )
            )
    except RuntimeEnvironmentMismatch:
        raise
    except (OSError, UnicodeError):
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    _match(len(entries) > 0)
    payload = {"algorithm": FRAMEWORK_DYLIB_ALGORITHM, "entries": entries}
    return {
        "framework_private_dylib_entry_count": len(entries),
        "framework_private_dylib_manifest_sha256": _sha256_bytes(
            _canonical_bytes(payload)
        ),
    }


def _walk_projection_roots(
    site_packages: Path,
    roots: tuple[str, ...],
    allowed_files: frozenset[str],
    record_relative: str,
) -> None:
    observed: set[str] = set()
    observed_directories: set[str] = set()
    expected_directories = set(roots)
    for relative in set(allowed_files) | {record_relative}:
        parent = PurePosixPath(relative).parent
        while str(parent) != ".":
            expected_directories.add(parent.as_posix())
            parent = parent.parent
    try:
        for root_name in roots:
            root = site_packages / root_name
            root_info = root.lstat()
            _match(stat.S_ISDIR(root_info.st_mode) and not root.is_symlink())
            for directory, names, files in os.walk(root, topdown=True, followlinks=False):
                names.sort(key=lambda value: value.encode("utf-8"))
                files.sort(key=lambda value: value.encode("utf-8"))
                directory_path = Path(directory)
                directory_relative = directory_path.relative_to(
                    site_packages
                ).as_posix()
                _match(
                    directory_relative in expected_directories
                    and directory_relative not in observed_directories
                )
                observed_directories.add(directory_relative)
                for name in names:
                    child = directory_path / name
                    info = child.lstat()
                    child_relative = child.relative_to(site_packages).as_posix()
                    _match(
                        name != "__pycache__"
                        and child_relative in expected_directories
                        and stat.S_ISDIR(info.st_mode)
                        and not child.is_symlink()
                    )
                for name in files:
                    child = directory_path / name
                    relative = child.relative_to(site_packages).as_posix()
                    info = child.lstat()
                    _match(stat.S_ISREG(info.st_mode) and not child.is_symlink())
                    _match("__pycache__" not in PurePosixPath(relative).parts)
                    _match(not relative.endswith(".pyc"))
                    _match(relative in allowed_files or relative == record_relative)
                    _match(relative not in observed)
                    observed.add(relative)
    except RuntimeEnvironmentMismatch:
        raise
    except (OSError, UnicodeError, ValueError):
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    _match(
        observed == set(allowed_files) | {record_relative}
        and observed_directories == expected_directories
    )


def _observe_distribution(name: str, expected: Mapping[str, object]) -> dict[str, object]:
    site_packages = _site_packages_root()
    try:
        distribution = importlib.metadata.distribution(name)
        version = distribution.version
        dist_info = Path(distribution._path).resolve(strict=True)  # type: ignore[attr-defined]
        dist_info.relative_to(site_packages)
    except Exception:
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    roots_value = expected.get("top_level_roots")
    scripts_value = expected.get("external_console_scripts")
    _contract(
        type(roots_value) is list
        and all(type(value) is str and value != "" for value in roots_value)
        and roots_value == sorted(roots_value, key=lambda value: value.encode("utf-8"))
        and type(scripts_value) is list
        and all(type(value) is str and value != "" for value in scripts_value)
    )
    roots = tuple(roots_value)
    external_scripts = frozenset(scripts_value)
    _match(dist_info.name in roots and dist_info.parent == site_packages)
    record_path = dist_info / "RECORD"
    raw_record = _read_small_regular(record_path, MAX_RECORD_BYTES)
    try:
        rows = list(csv.reader(raw_record.decode("utf-8").splitlines()))
    except (UnicodeError, csv.Error):
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    entries: list[dict[str, object]] = []
    observed_paths: set[str] = set()
    observed_casefold_paths: set[str] = set()
    observed_external: set[str] = set()
    record_relative = f"{dist_info.name}/RECORD"
    saw_record = False
    for row in rows:
        _match(len(row) == 3)
        relative, encoded_digest, encoded_size = row
        _match(
            type(relative) is str
            and relative != ""
            and "\\" not in relative
            and unicodedata.normalize("NFC", relative) == relative
            and relative.casefold() not in observed_casefold_paths
        )
        observed_casefold_paths.add(relative.casefold())
        pure = PurePosixPath(relative)
        _match(not pure.is_absolute())
        parts = pure.parts
        if relative in external_scripts:
            _match(
                relative not in observed_external
                and relative.startswith("../../../bin/")
                and encoded_digest.startswith("sha256=")
                and encoded_size.isascii()
                and encoded_size.isdecimal()
                and (encoded_size == "0" or not encoded_size.startswith("0"))
            )
            _record_digest(encoded_digest)
            observed_external.add(relative)
            continue
        if relative == record_relative:
            _match(not saw_record and encoded_digest == "" and encoded_size == "")
            saw_record = True
            continue
        _match("." not in parts and ".." not in parts and relative not in observed_paths)
        _match(any(relative == root or relative.startswith(f"{root}/") for root in roots))
        _match(
            encoded_size.isascii()
            and encoded_size.isdecimal()
            and (encoded_size == "0" or not encoded_size.startswith("0"))
        )
        expected_size = int(encoded_size)
        expected_digest = _record_digest(encoded_digest)
        actual_digest, actual_size = _safe_regular_digest(site_packages / relative)
        _match(actual_digest == expected_digest and actual_size == expected_size)
        observed_paths.add(relative)
        entries.append(
            {"path": relative, "sha256": actual_digest, "size": actual_size}
        )
    _match(saw_record and observed_external == external_scripts)
    entries.sort(key=lambda value: str(value["path"]).encode("utf-8"))
    allowed = frozenset(str(value["path"]) for value in entries)
    _walk_projection_roots(site_packages, roots, allowed, record_relative)
    native = [value for value in entries if _is_native(str(value["path"]))]
    tree_payload = {
        "algorithm": TREE_ALGORITHM,
        "distribution": name,
        "files": entries,
        "version": version,
    }
    native_payload = {
        "algorithm": NATIVE_ALGORITHM,
        "distribution": name,
        "files": native,
        "version": version,
    }
    metadata_digest, _ = _safe_regular_digest(dist_info / "METADATA")
    wheel_metadata_digest, _ = _safe_regular_digest(dist_info / "WHEEL")
    try:
        wheel_text = (dist_info / "WHEEL").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    tags = sorted(
        [line.removeprefix("Tag: ") for line in wheel_text.splitlines() if line.startswith("Tag: ")],
        key=lambda value: value.encode("utf-8"),
    )
    return {
        "internal_file_count": len(entries),
        "metadata_sha256": metadata_digest,
        "native_file_count": len(native),
        "native_manifest_sha256": _sha256_bytes(_canonical_bytes(native_payload)),
        "record_tree_sha256": _sha256_bytes(_canonical_bytes(tree_payload)),
        "version": version,
        "wheel_metadata_sha256": wheel_metadata_digest,
        "wheel_tags": tags,
    }


def _observe_interpreter() -> dict[str, object]:
    base_executable = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    launched_executable = Path(sys.executable).resolve()
    _match(launched_executable == base_executable)
    framework_prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")
    framework_name = sysconfig.get_config_var("PYTHONFRAMEWORK")
    framework_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    _match(type(framework_prefix) is str and type(framework_name) is str)
    framework = (
        Path(framework_prefix)
        / f"{framework_name}.framework"
        / "Versions"
        / framework_version
        / framework_name
    )
    library_directory = sysconfig.get_config_var("LIBDIR")
    _match(type(library_directory) is str)
    library = Path(library_directory) / f"libpython{framework_version}.dylib"
    try:
        stdlib = Path(sysconfig.get_path("stdlib")).resolve(strict=True)
        framework_library = Path(library_directory).resolve(strict=True)
    except (OSError, TypeError):
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    _match(stdlib == framework_library / f"python{framework_version}")
    executable_sha256, _ = _safe_regular_digest(base_executable)
    launched_sha256, _ = _safe_regular_digest(launched_executable)
    framework_sha256, _ = _safe_regular_digest(framework)
    library_sha256, _ = _safe_regular_digest(library.resolve())
    build = {
        "cache_tag": sys.implementation.cache_tag,
        "multiarch": sysconfig.get_config_var("MULTIARCH"),
        "soabi": sysconfig.get_config_var("SOABI"),
        "sys_version": sys.version,
    }
    return {
        "base_executable_sha256": executable_sha256,
        "build_identity_sha256": _sha256_bytes(_canonical_bytes(build)),
        "byteorder": sys.byteorder,
        "framework_binary_sha256": framework_sha256,
        "implementation": platform.python_implementation(),
        "launched_executable_sha256": launched_sha256,
        "libpython_sha256": library_sha256,
        "machine": platform.machine(),
        "python": platform.python_version(),
        **_observe_framework_dylibs(framework_library),
        **_observe_stdlib_tree(stdlib),
    }


def _observe_operating_system() -> dict[str, object]:
    try:
        with Path("/System/Library/CoreServices/SystemVersion.plist").open("rb") as handle:
            system = plistlib.load(handle)
    except Exception:
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    _match(type(system) is dict)
    return {
        "darwin_kernel_version": platform.version(),
        "darwin_release": platform.release(),
        "machine": platform.machine(),
        "product_build_version": system.get("ProductBuildVersion"),
        "product_version": system.get("ProductVersion"),
        "system": platform.system(),
    }


def _observe_load_policy() -> dict[str, object]:
    site_packages = _site_packages_root()
    executable = Path(sys.executable)
    venv_root = executable.parent.parent
    execution_root = Path(__file__).resolve(strict=True).parents[1]
    package_root = execution_root.parent
    _fixed_directory(venv_root)
    _fixed_directory(executable.parent)
    venv_lib = _fixed_directory(venv_root / "lib")
    venv_python = _fixed_directory(
        venv_lib / f"python{sys.version_info.major}.{sys.version_info.minor}"
    )
    expected_site = _fixed_directory(venv_python / "site-packages")
    try:
        config_raw = _read_small_regular(venv_root / "pyvenv.cfg", 100_000)
        config: dict[str, str] = {}
        for line in config_raw.decode("utf-8").splitlines():
            key, separator, value = line.partition("=")
            _match(separator == "=" and key.strip() not in config)
            config[key.strip()] = value.strip()
    except (UnicodeError, ValueError):
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    _match(site_packages == expected_site)
    try:
        configured_executable = Path(config["executable"]).resolve(strict=True)
        configured_home = Path(config["home"]).resolve(strict=True)
        base_executable = Path(
            getattr(sys, "_base_executable", sys.executable)
        ).resolve(strict=True)
        observed_paths = tuple(Path(value).resolve(strict=False) for value in sys.path)
        base_prefix = Path(sys.base_prefix).resolve(strict=True)
    except (KeyError, OSError):
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
    _match(
        set(config)
        == {
            "command",
            "executable",
            "home",
            "include-system-site-packages",
            "version",
        }
        and config.get("include-system-site-packages") == "false"
        and config.get("version") == platform.python_version()
        and configured_executable == base_executable
        and configured_home == base_executable.parent
        and config.get("command")
        == f"{base_executable} -m venv --without-pip {venv_root}"
        and observed_paths
        == (
            base_prefix / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}",
            base_prefix
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "lib-dynload",
            site_packages,
            execution_root,
            package_root,
        )
        and len(set(observed_paths)) == len(observed_paths)
    )
    stdlib_zip = (
        base_prefix
        / "lib"
        / f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    )
    _match(_path_absent_by_lstat(stdlib_zip))
    return {
        "dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
        "hazardous_environment_controls_absent": _environment_controls_are_clean(),
        "ignore_environment": bool(sys.flags.ignore_environment),
        "isolated": bool(sys.flags.isolated),
        "no_site": bool(sys.flags.no_site),
        "no_user_site": bool(sys.flags.no_user_site),
        "permitted_site_packages_top_level": _site_packages_top_level(site_packages),
        "python_stdlib_zip_absent": True,
        "pycache_prefix": sys.pycache_prefix,
        "pycache_prefix_is_directory": Path("/dev/null").is_dir(),
        "pth_processed": False,
        "safe_path": bool(sys.flags.safe_path),
        "site_packages_derivation": "ACTIVATED_VENV_PYVENV_CFG_V1",
        "sitecustomize_processed": "sitecustomize" in sys.modules,
        "sys_path_exact_order": True,
        "sys_path_policy": "BASE_STDLIB_SITE_THEN_FIXED_PROJECT_V1",
        "usercustomize_processed": "usercustomize" in sys.modules,
    }


def _observe_single_thread(expected: Mapping[str, object]) -> dict[str, object]:
    return {name: os.environ.get(name) for name in sorted(expected)}


def _validate_loaded_module_origins(reference: object) -> None:
    site_packages = _site_packages_root()
    expected_modules = {
        "h5py": getattr(reference, "h5py", None),
        "numpy": getattr(reference, "np", None),
        "scipy": getattr(reference, "scipy", None),
    }
    for root_name, expected_module in expected_modules.items():
        package_root = site_packages / root_name
        module = sys.modules.get(root_name)
        _match(module is expected_module)
        try:
            paths = tuple(Path(value).resolve(strict=True) for value in module.__path__)
        except Exception:
            raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None
        _match(paths == (package_root.resolve(strict=True),))
        for name, loaded in tuple(sys.modules.items()):
            if name != root_name and not name.startswith(f"{root_name}."):
                continue
            _match(loaded is not None)
            origin = getattr(loaded, "__file__", None)
            _match(type(origin) is str and origin != "")
            try:
                resolved = Path(origin).resolve(strict=True)
                resolved.relative_to(package_root)
            except (OSError, ValueError):
                raise RuntimeEnvironmentMismatch(
                    "RUNTIME_ENVIRONMENT_MISMATCH"
                ) from None


def observe_preimport_profile(lock: Mapping[str, object]) -> dict[str, object]:
    """Observe and directly rehash the environment without importing NumPy."""

    expected_distributions = _expected_mapping(lock, "distributions")
    expected_threads = _expected_mapping(lock, "single_thread_environment")
    return {
        "distributions": {
            name: _observe_distribution(
                name, _expected_mapping(expected_distributions, name)
            )
            for name in _DISTRIBUTIONS
        },
        "interpreter": _observe_interpreter(),
        "load_policy": _observe_load_policy(),
        "operating_system": _observe_operating_system(),
        "single_thread_environment": _observe_single_thread(expected_threads),
    }


def _runtime_expectation(lock: Mapping[str, object]) -> dict[str, object]:
    distributions = _expected_mapping(lock, "distributions")
    projected: dict[str, object] = {}
    runtime_keys = {
        "internal_file_count",
        "metadata_sha256",
        "native_file_count",
        "native_manifest_sha256",
        "record_tree_sha256",
        "version",
        "wheel_metadata_sha256",
        "wheel_tags",
    }
    for name in _DISTRIBUTIONS:
        expected = _expected_mapping(distributions, name)
        projected[name] = {key: expected.get(key) for key in sorted(runtime_keys)}
    return {
        "distributions": projected,
        "interpreter": dict(_expected_mapping(lock, "interpreter")),
        "load_policy": dict(_expected_mapping(lock, "load_policy")),
        "operating_system": dict(_expected_mapping(lock, "operating_system")),
        "single_thread_environment": dict(
            _expected_mapping(lock, "single_thread_environment")
        ),
    }


def verify_preimport_profile(lock: Mapping[str, object]) -> str:
    observed = observe_preimport_profile(lock)
    _match(observed == _runtime_expectation(lock))
    return _sha256_bytes(_canonical_bytes(observed))


def observe_loaded_profile(reference: object) -> dict[str, object]:
    try:
        _validate_loaded_module_origins(reference)
        numpy = reference.np
        build_dependencies = numpy.__config__.CONFIG.get("Build Dependencies", {})
        config_sha256 = _sha256_bytes(_canonical_bytes(numpy.__config__.CONFIG))
        return {
            "blas": build_dependencies.get("blas", {}).get("name"),
            "canonical_config_sha256": config_sha256,
            "lapack": build_dependencies.get("lapack", {}).get("name"),
        }
    except RuntimeLockContractError:
        raise
    except Exception:
        raise RuntimeEnvironmentMismatch("RUNTIME_ENVIRONMENT_MISMATCH") from None


def verify_loaded_profile(lock: Mapping[str, object], reference: object) -> str:
    observed = observe_loaded_profile(reference)
    expected = dict(_expected_mapping(lock, "numpy_build_profile"))
    _match(observed == expected)
    return _sha256_bytes(_canonical_bytes(observed))


def expected_parity_sha256(lock: Mapping[str, object]) -> str:
    parity = _expected_mapping(lock, "parity")
    _contract(
        set(parity)
        == {
            "expected_sha256",
            "fixture",
            "official_data_accessed",
            "required_on_each_target",
        }
        and parity.get("fixture") == "SIGNED_ILL_CONDITIONED_NO_OFFICIAL_DATA_V1"
        and parity.get("official_data_accessed") is False
        and parity.get("required_on_each_target") is True
    )
    value = parity.get("expected_sha256")
    _contract(
        type(value) is str
        and len(value) == 64
        and value != "0" * 64
        and all(character in "0123456789abcdef" for character in value)
    )
    return value


__all__ = [
    "RUNTIME_LOCK_PROTOCOL",
    "RuntimeEnvironmentMismatch",
    "RuntimeLockContractError",
    "expected_parity_sha256",
    "load_runtime_lock",
    "observe_loaded_profile",
    "observe_preimport_profile",
    "verify_loaded_profile",
    "verify_preimport_profile",
]
