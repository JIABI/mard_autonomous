#!/usr/bin/env python3
"""Single-entry launcher for the sealed Gate 1 state machine."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Sequence

BACKEND_FILENAME = "production_backend.py"
FREEZE_VERIFIER_FILENAME = "verify_package_freeze.py"
BACKEND_PROTOCOL_ID = "LINCS_LJP_GATE1_PRODUCTION_BACKEND_V4_20260821"
RUNNER_PROTOCOL_ID = "LINCS_LJP_GATE1_SEALED_RUNNER_V5_20260821"
PREFLIGHT_PROTOCOL_ID = "LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821"
_PREFLIGHT_PASS = {
    "code": "NUMERICAL_PREFLIGHT_PASS",
    "environment_check": "PASS",
    "implementation_check": "PASS",
    "official_data_accessed": False,
    "parity_check": "PASS",
    "preflight_protocol_id": PREFLIGHT_PROTOCOL_ID,
    "result": "PASS",
}


@dataclass(frozen=True, slots=True)
class _PublicResult:
    result: str
    code: str
    stage: str | None
    route: str | None
    terminal: bool
    return_index: int | None
    exit_code: int

    def as_dict(self) -> dict[str, object]:
        return {
            "runner_protocol_id": RUNNER_PROTOCOL_ID,
            "result": self.result,
            "code": self.code,
            "stage": self.stage,
            "route": self.route,
            "terminal": self.terminal,
            "return_index": self.return_index,
        }


def _canonical_json_bytes(value: object) -> bytes:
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


def _load_fixed_module(path: Path, module_name: str) -> ModuleType:
    try:
        info = path.lstat()
        if path.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise RuntimeError("FIXED_MODULE_UNSAFE")
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError("FIXED_MODULE_UNAVAILABLE")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
        return module
    except Exception:
        raise RuntimeError("FIXED_MODULE_LOAD_FAILED") from None


def _runtime_static_preflight(execution_dir: Path, package_root: Path) -> str:
    """Verify the issued static package before importing state/backend code."""

    verifier = _load_fixed_module(
        execution_dir / FREEZE_VERIFIER_FILENAME,
        "_lincs_ljp_gate1_runtime_freeze_verifier",
    )
    verify = getattr(verifier, "verify_package_runtime", None)
    if not callable(verify):
        raise RuntimeError("RUNTIME_FREEZE_VERIFIER_INVALID")
    result = verify(package_root)
    root_sha256 = getattr(result, "canonical_root_sha256", None)
    if (
        type(root_sha256) is not str
        or len(root_sha256) != 64
        or root_sha256 == "0" * 64
        or any(character not in "0123456789abcdef" for character in root_sha256)
    ):
        raise RuntimeError("RUNTIME_FREEZE_RESULT_INVALID")
    return root_sha256


def _load_state_module() -> ModuleType:
    return importlib.import_module("EXECUTION.state_machine")


class _FixedProductionBackendLoader:
    """Load the fixed backend only after the state machine claims a stage."""

    backend_protocol_id = BACKEND_PROTOCOL_ID
    backend_mode = "PRODUCTION"

    def __init__(self, package_root: Path, state_module: ModuleType | None = None):
        self.package_root = package_root
        self._state_module = state_module
        self._delegate = None

    def _load(self):
        if self._delegate is not None:
            return self._delegate
        state_module = self._state_module or _load_state_module()
        fallback = state_module.UnavailableProductionBackend()
        backend_path = self.package_root / "EXECUTION" / BACKEND_FILENAME
        try:
            info = backend_path.lstat()
            if (
                backend_path.is_symlink()
                or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
            ):
                self._delegate = fallback
                return fallback
            spec = importlib.util.spec_from_file_location(
                "_lincs_ljp_gate1_production_backend", backend_path
            )
            if spec is None or spec.loader is None:
                self._delegate = fallback
                return fallback
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            factory = getattr(module, "create_backend", None)
            if not callable(factory):
                self._delegate = fallback
                return fallback
            backend = factory()
            if (
                getattr(backend, "backend_protocol_id", None) != BACKEND_PROTOCOL_ID
                or getattr(backend, "backend_mode", None) != "PRODUCTION"
            ):
                self._delegate = fallback
                return fallback
            self._delegate = backend
        except Exception:
            self._delegate = fallback
        return self._delegate

    def structural(self, context: object, capability: object):
        return self._load().structural(context, capability)

    def development(self, context: object, capability: object):
        return self._load().development(context, capability)

    def support(self, context: object, capability: object):
        return self._load().support(context, capability)

    def certification(self, context: object, capability: object):
        return self._load().certification(context, capability)

    def final(self, context: object, capability: object):
        return self._load().final(context, capability)


def load_production_backend(
    package_root: Path, state_module: ModuleType | None = None
) -> _FixedProductionBackendLoader:
    """Return the fixed-path, stage-lazy production loader."""

    return _FixedProductionBackendLoader(package_root, state_module)


def _generic_failure() -> _PublicResult:
    return _PublicResult(
        result="FAIL_CLOSED",
        code="SEALED_RUNNER_FAIL_CLOSED",
        stage=None,
        route=None,
        terminal=True,
        return_index=None,
        exit_code=2,
    )


def _exact_preflight_pass(raw: bytes) -> bool:
    return raw == _canonical_json_bytes(_PREFLIGHT_PASS)


def _assert_runner_preimport_clean() -> None:
    blocked = ("h5py", "numpy", "scipy", "sitecustomize", "usercustomize")
    if any(
        name == root or name.startswith(f"{root}.")
        for name in sys.modules
        for root in blocked
    ):
        raise RuntimeError("RUNNER_PREIMPORT_CONTAMINATED")


def _invoke_preflight(package_root: Path, bootstrap: Path) -> None:
    from numerical_bootstrap import _load_fixed_gate1model, invoke_preflight_child

    completed = invoke_preflight_child(package_root, bootstrap)
    if completed.returncode != 0 or not _exact_preflight_pass(completed.stdout):
        raise RuntimeError("NUMERICAL_PREFLIGHT_FAILED")
    _load_fixed_gate1model(package_root)


def _isolated_main(
    arguments: tuple[str, ...], package_root: Path, bootstrap: Path
) -> int:
    """Run only inside the no-site bootstrap after a child preflight."""

    if arguments != ("advance",):
        result = _generic_failure()
    else:
        try:
            execution_dir = Path(__file__).resolve(strict=True).parent
            if package_root != execution_dir.parent:
                raise RuntimeError("RUNNER_PACKAGE_ROOT_MISMATCH")
            _runtime_static_preflight(execution_dir, package_root)
            _invoke_preflight(package_root, bootstrap)
            _assert_runner_preimport_clean()
            state_module = _load_state_module()
            if state_module.BACKEND_PROTOCOL_ID != BACKEND_PROTOCOL_ID:
                raise RuntimeError("STATE_BACKEND_PROTOCOL_MISMATCH")
            backend = load_production_backend(package_root, state_module)
            result = state_module.Gate1Engine.for_production(
                package_root, backend
            ).advance()
        except Exception:
            result = _generic_failure()
    os.write(1, _canonical_json_bytes(result.as_dict()))
    return result.exit_code


def _valid_runner_child(raw: bytes, returncode: int) -> bool:
    if returncode not in {0, 2} or len(raw) > 16_384 or not raw.endswith(b"\n"):
        return False
    try:
        value = json.loads(raw.decode("ascii"))
    except (UnicodeError, json.JSONDecodeError):
        return False
    return (
        type(value) is dict
        and set(value)
        == {
            "code",
            "result",
            "return_index",
            "route",
            "runner_protocol_id",
            "stage",
            "terminal",
        }
        and value.get("runner_protocol_id") == RUNNER_PROTOCOL_ID
        and _canonical_json_bytes(value) == raw
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Direct-entry defense: verify static bytes, then delegate to isolation."""

    arguments = tuple(sys.argv[1:] if argv is None else argv)
    if arguments != ("advance",):
        result = _generic_failure()
        os.write(1, _canonical_json_bytes(result.as_dict()))
        return result.exit_code
    try:
        execution_dir = Path(__file__).resolve(strict=True).parent
        package_root = execution_dir.parent
        bootstrap = execution_dir / "numerical_bootstrap.py"
        _runtime_static_preflight(execution_dir, package_root)
        from numerical_bootstrap import child_environment

        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-X",
                "pycache_prefix=/dev/null",
                str(bootstrap),
                "runner",
                "--package-root",
                str(package_root),
                "--",
                "advance",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=child_environment(),
            check=False,
            timeout=600,
        )
        if not _valid_runner_child(completed.stdout, completed.returncode):
            raise RuntimeError("ISOLATED_RUNNER_FAILED")
    except Exception:
        result = _generic_failure()
        os.write(1, _canonical_json_bytes(result.as_dict()))
        return result.exit_code
    os.write(1, completed.stdout)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
