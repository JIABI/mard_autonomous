#!/usr/bin/env python3
"""Isolated venv bootstrap shared by numerical preflight and the runner."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from typing import Sequence


PREFLIGHT_PROTOCOL_ID = "LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821"
RUNNER_PROTOCOL_ID = "LINCS_LJP_GATE1_SEALED_RUNNER_V5_20260821"
THREAD_VARIABLES = (
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
_HAZARD_PREFIXES = (
    "BLAS_",
    "DYLD_",
    "HDF5_",
    "LAPACK_",
    "NPY_",
    "SCIPY_",
)
_HAZARD_NAMES = frozenset(
    {
        "MKL_CBWR",
        "MKL_DEBUG_CPU_TYPE",
        "OPENBLAS_CORETYPE",
        "OPENBLAS_VERBOSE",
    }
)
_PREIMPORT_MODULES = ("h5py", "numpy", "scipy", "sitecustomize", "usercustomize")
_SITE_PACKAGES_TOP_LEVEL = (
    "h5py",
    "h5py-3.16.0.dist-info",
    "numpy",
    "numpy-2.1.3.dist-info",
    "scipy",
    "scipy-1.17.1.dist-info",
)
_GATE1MODEL_MODULES = frozenset(
    {
        "gate1model",
        "gate1model.authority",
        "gate1model.binding",
        "gate1model.calibration",
        "gate1model.comparators",
        "gate1model.constants",
        "gate1model.errors",
        "gate1model.features",
        "gate1model.modeling",
        "gate1model.policy",
        "gate1model.private_types",
        "gate1model.projections",
        "gate1model.runtime_environment",
        "gate1model.statistics",
        "gate1model.support",
    }
)


class BootstrapError(RuntimeError):
    pass


def _require(condition: bool) -> None:
    if not condition:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None


def _canonical_line(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")


def _preflight_environment_stop() -> dict[str, object]:
    return {
        "code": "STOP_NUMERICAL_ENVIRONMENT",
        "environment_check": "FAIL",
        "implementation_check": "NOT_REACHED",
        "official_data_accessed": False,
        "parity_check": "NOT_REACHED",
        "preflight_protocol_id": PREFLIGHT_PROTOCOL_ID,
        "result": "STOP",
    }


def _preflight_contract_stop() -> dict[str, object]:
    return {
        "code": "STOP_NUMERICAL_CONTRACT",
        "environment_check": "NOT_REACHED",
        "implementation_check": "FAIL",
        "official_data_accessed": False,
        "parity_check": "NOT_REACHED",
        "preflight_protocol_id": PREFLIGHT_PROTOCOL_ID,
        "result": "STOP",
    }


def _runner_stop() -> dict[str, object]:
    return {
        "code": "SEALED_RUNNER_FAIL_CLOSED",
        "result": "FAIL_CLOSED",
        "return_index": None,
        "route": None,
        "runner_protocol_id": RUNNER_PROTOCOL_ID,
        "stage": None,
        "terminal": True,
    }


def _safe_regular_bytes(path: Path, *, limit: int) -> bytes:
    try:
        info = path.lstat()
        _require(
            stat.S_ISREG(info.st_mode)
            and not path.is_symlink()
            and info.st_nlink == 1
            and 0 <= info.st_size <= limit
        )
        raw = path.read_bytes()
    except BootstrapError:
        raise
    except OSError:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    _require(len(raw) == info.st_size)
    return raw


def _parse_venv_config(path: Path) -> dict[str, str]:
    try:
        raw = _safe_regular_bytes(path, limit=100_000).decode("utf-8")
    except UnicodeError:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    result: dict[str, str] = {}
    for line in raw.splitlines():
        key, separator, value = line.partition("=")
        key = key.strip()
        _require(separator == "=" and key != "" and key not in result)
        result[key] = value.strip()
    return result


def _hazardous_environment_present() -> bool:
    thread_names = set(THREAD_VARIABLES)
    for name in os.environ:
        if name in thread_names:
            continue
        if name in _HAZARD_NAMES or name.startswith(_HAZARD_PREFIXES):
            return True
        if name.startswith(("MKL_", "OPENBLAS_", "OMP_", "VECLIB_")):
            return True
    return False


def _assert_clean_preimport() -> None:
    _require(
        not any(
            name == blocked or name.startswith(f"{blocked}.")
            for name in sys.modules
            for blocked in _PREIMPORT_MODULES
        )
    )


def _canonical_package_root(argument: str, expected: Path) -> Path:
    try:
        candidate = Path(argument)
        _require(candidate.is_absolute())
        info = candidate.lstat()
        _require(stat.S_ISDIR(info.st_mode) and not candidate.is_symlink())
        resolved = candidate.resolve(strict=True)
    except BootstrapError:
        raise
    except OSError:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    _require(candidate == resolved and resolved == expected)
    return resolved


def _require_lstat_absent(path: Path) -> None:
    try:
        path.lstat()
    except FileNotFoundError:
        return
    except OSError:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None


def _require_fixed_directory(path: Path) -> Path:
    try:
        _require(path.is_absolute())
        info = path.lstat()
        _require(stat.S_ISDIR(info.st_mode) and not path.is_symlink())
        resolved = path.resolve(strict=True)
    except BootstrapError:
        raise
    except OSError:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    _require(path == resolved)
    return resolved


def _verify_site_packages_surface(site_packages: Path) -> None:
    try:
        with os.scandir(site_packages) as entries:
            observed = sorted(entries, key=lambda entry: entry.name.encode("utf-8"))
        _require(tuple(entry.name for entry in observed) == _SITE_PACKAGES_TOP_LEVEL)
        _require(
            all(
                not entry.is_symlink()
                and entry.is_dir(follow_symlinks=False)
                for entry in observed
            )
        )
    except BootstrapError:
        raise
    except (OSError, UnicodeError):
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None


def _configure(package_root_argument: str) -> tuple[Path, Path]:
    _require(
        bool(sys.flags.isolated)
        and bool(sys.flags.no_site)
        and bool(sys.flags.no_user_site)
        and bool(sys.flags.ignore_environment)
        and bool(sys.flags.safe_path)
        and bool(sys.flags.dont_write_bytecode)
        and sys.pycache_prefix == "/dev/null"
    )
    try:
        pycache_info = Path("/dev/null").lstat()
    except OSError:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    _require(stat.S_ISCHR(pycache_info.st_mode) and not Path("/dev/null").is_dir())
    _require(not _hazardous_environment_present())
    _assert_clean_preimport()
    for name in THREAD_VARIABLES:
        _require(os.environ.get(name) in (None, "1"))
        os.environ[name] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

    try:
        bootstrap = Path(__file__).resolve(strict=True)
        execution_dir = bootstrap.parent
    except OSError:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    package_root = _canonical_package_root(
        package_root_argument, execution_dir.parent
    )

    executable = Path(sys.executable)
    _require(executable.is_absolute() and executable.parent.name == "bin")
    venv_root = executable.parent.parent
    _require_fixed_directory(venv_root)
    _require_fixed_directory(executable.parent)
    config = _parse_venv_config(venv_root / "pyvenv.cfg")
    try:
        configured_executable = Path(config["executable"]).resolve(strict=True)
        configured_home = Path(config["home"]).resolve(strict=True)
        base_executable = Path(
            getattr(sys, "_base_executable", sys.executable)
        ).resolve(strict=True)
        launched_executable = executable.resolve(strict=True)
    except (KeyError, OSError):
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    _require(
        set(config)
        == {
            "command",
            "executable",
            "home",
            "include-system-site-packages",
            "version",
        }
        and config.get("include-system-site-packages") == "false"
        and config.get("version")
        == f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        and configured_executable == base_executable
        and configured_home == base_executable.parent
        and launched_executable == base_executable
        and config.get("command")
        == f"{base_executable} -m venv --without-pip {venv_root}"
    )
    venv_lib = _require_fixed_directory(venv_root / "lib")
    venv_python = _require_fixed_directory(
        venv_lib / f"python{sys.version_info.major}.{sys.version_info.minor}"
    )
    site_packages = _require_fixed_directory(venv_python / "site-packages")
    try:
        base_prefix = Path(sys.base_prefix).resolve(strict=True)
    except OSError:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    _verify_site_packages_surface(site_packages)

    stdlib = base_prefix / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    lib_dynload = stdlib / "lib-dynload"
    stdlib_zip = base_prefix / "lib" / f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    initial_paths = tuple(Path(value).resolve(strict=False) for value in sys.path)
    _require(initial_paths == (stdlib_zip, stdlib, lib_dynload))
    _require_lstat_absent(stdlib_zip)
    for path in (stdlib, lib_dynload):
        _require(path.is_dir() and not path.is_symlink())
    sys.path[:] = [
        str(stdlib),
        str(lib_dynload),
        str(site_packages),
        str(execution_dir),
        str(package_root),
    ]
    _assert_clean_preimport()
    return package_root, bootstrap


def child_environment() -> dict[str, str]:
    """Return the fixed inherited environment for an isolated child."""

    _require(not _hazardous_environment_present())
    environment = dict(os.environ)
    for name in (
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONUSERBASE",
    ):
        environment.pop(name, None)
    for name in THREAD_VARIABLES:
        environment[name] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def _runtime_static_verify(package_root: Path, *, preflight_only: bool) -> None:
    verifier_path = package_root / "EXECUTION/verify_package_freeze.py"
    module_name = "_lincs_ljp_numerical_bootstrap_freeze_verifier"
    module = None
    original_path = tuple(sys.path)
    original_modules = frozenset(sys.modules)
    try:
        info = verifier_path.lstat()
        _require(
            stat.S_ISREG(info.st_mode)
            and not verifier_path.is_symlink()
            and info.st_nlink == 1
        )
        spec = importlib.util.spec_from_file_location(
            module_name, verifier_path
        )
        _require(spec is not None and spec.loader is not None)
        module = importlib.util.module_from_spec(spec)
        _require(module_name not in sys.modules)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        verify_name = (
            "verify_package_numerical_preflight_static"
            if preflight_only
            else "verify_package_runtime"
        )
        verify = getattr(module, verify_name, None)
        _require(callable(verify))
        result = verify(package_root)
        root_sha256 = getattr(result, "canonical_root_sha256", None)
        _require(
            type(root_sha256) is str
            and len(root_sha256) == 64
            and root_sha256 != "0" * 64
            and all(character in "0123456789abcdef" for character in root_sha256)
        )
    except BootstrapError:
        raise
    except Exception:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    finally:
        sys.path[:] = original_path
        if module is not None and sys.modules.get(module_name) is module:
            sys.modules.pop(module_name, None)
        for name in frozenset(sys.modules) - original_modules:
            if name == "package_spec":
                sys.modules.pop(name, None)


def _load_fixed_gate1model(package_root: Path) -> object:
    execution_dir = package_root / "EXECUTION"
    model_root = execution_dir / "gate1model"
    module_name = "gate1model"
    _require(
        not any(
            name == module_name or name.startswith(f"{module_name}.")
            for name in sys.modules
        )
    )
    success = False
    try:
        spec = importlib.util.spec_from_file_location(
            module_name,
            model_root / "__init__.py",
            submodule_search_locations=[str(model_root)],
        )
        _require(spec is not None and spec.loader is not None)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        loaded_names = frozenset(
            name
            for name in sys.modules
            if name == module_name or name.startswith(f"{module_name}.")
        )
        _require(loaded_names == _GATE1MODEL_MODULES)
        resolved_model_root = model_root.resolve(strict=True)
        for name in loaded_names:
            loaded = sys.modules[name]
            origin = getattr(loaded, "__file__", None)
            _require(type(origin) is str and origin != "")
            resolved = Path(origin).resolve(strict=True)
            resolved.relative_to(resolved_model_root)
        paths = tuple(Path(value).resolve(strict=True) for value in module.__path__)
        _require(paths == (resolved_model_root,))
        success = True
        return module
    except BootstrapError:
        raise
    except Exception:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    finally:
        if not success:
            for name in tuple(sys.modules):
                if name == module_name or name.startswith(f"{module_name}."):
                    sys.modules.pop(name, None)


def _load_fixed_file_module(path: Path, module_name: str) -> object:
    module = None
    success = False
    try:
        info = path.lstat()
        _require(
            module_name not in sys.modules
            and stat.S_ISREG(info.st_mode)
            and not path.is_symlink()
            and info.st_nlink == 1
        )
        spec = importlib.util.spec_from_file_location(module_name, path)
        _require(spec is not None and spec.loader is not None)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        _require(Path(module.__file__).resolve(strict=True) == path.resolve(strict=True))
        success = True
        return module
    except BootstrapError:
        raise
    except Exception:
        raise BootstrapError("NUMERICAL_BOOTSTRAP_INVALID") from None
    finally:
        if not success and module is not None and sys.modules.get(module_name) is module:
            sys.modules.pop(module_name, None)


def invoke_preflight_child(package_root: Path, bootstrap: Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-X",
            "pycache_prefix=/dev/null",
            str(bootstrap),
            "preflight",
            "--package-root",
            str(package_root),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=child_environment(),
        check=False,
        timeout=300,
    )


def _preflight(package_root: Path) -> int:
    _load_fixed_gate1model(package_root)
    module = _load_fixed_file_module(
        package_root / "EXECUTION/numerical_preflight.py", "numerical_preflight"
    )
    main = getattr(module, "main", None)
    _require(callable(main))
    return main(("--package-root", str(package_root)))


def _runner(package_root: Path, bootstrap: Path, arguments: tuple[str, ...]) -> int:
    _require("numerical_bootstrap" not in sys.modules)
    sys.modules["numerical_bootstrap"] = sys.modules[__name__]
    try:
        run_gate1 = _load_fixed_file_module(
            package_root / "EXECUTION/run_gate1.py", "run_gate1"
        )
        _assert_clean_preimport()
        isolated_main = getattr(run_gate1, "_isolated_main", None)
        _require(callable(isolated_main))
        return isolated_main(arguments, package_root, bootstrap)
    finally:
        if sys.modules.get("numerical_bootstrap") is sys.modules[__name__]:
            sys.modules.pop("numerical_bootstrap", None)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = tuple(sys.argv[1:] if argv is None else argv)
    mode = arguments[0] if arguments else ""
    if mode == "preflight":
        try:
            _require(len(arguments) == 3 and arguments[1] == "--package-root")
        except BaseException:
            os.write(1, _canonical_line(_preflight_contract_stop()))
            return 2
        try:
            package_root, _bootstrap = _configure(arguments[2])
        except BaseException:
            os.write(1, _canonical_line(_preflight_environment_stop()))
            return 2
        try:
            _runtime_static_verify(package_root, preflight_only=True)
            return _preflight(package_root)
        except BaseException:
            os.write(1, _canonical_line(_preflight_contract_stop()))
            return 2
    try:
        _require(
            len(arguments) == 5
            and arguments[1] == "--package-root"
            and mode == "runner"
            and arguments[3:] == ("--", "advance")
        )
        package_root, bootstrap = _configure(arguments[2])
        _runtime_static_verify(package_root, preflight_only=False)
        return _runner(package_root, bootstrap, ("advance",))
    except BaseException:
        os.write(1, _canonical_line(_runner_stop()))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
