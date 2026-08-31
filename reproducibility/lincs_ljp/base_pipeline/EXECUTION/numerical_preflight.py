#!/usr/bin/env python3
"""Closed, no-official-data numerical qualification entrypoint."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Sequence


PREFLIGHT_PROTOCOL_ID = "LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821"
_FIELDS = {
    "code",
    "environment_check",
    "implementation_check",
    "official_data_accessed",
    "parity_check",
    "preflight_protocol_id",
    "result",
}


def _closed_contract_stop() -> dict[str, object]:
    return {
        "code": "STOP_NUMERICAL_CONTRACT",
        "environment_check": "NOT_REACHED",
        "implementation_check": "FAIL",
        "official_data_accessed": False,
        "parity_check": "NOT_REACHED",
        "preflight_protocol_id": PREFLIGHT_PROTOCOL_ID,
        "result": "STOP",
    }


def _closed_environment_stop() -> dict[str, object]:
    return {
        "code": "STOP_NUMERICAL_ENVIRONMENT",
        "environment_check": "FAIL",
        "implementation_check": "NOT_REACHED",
        "official_data_accessed": False,
        "parity_check": "NOT_REACHED",
        "preflight_protocol_id": PREFLIGHT_PROTOCOL_ID,
        "result": "STOP",
    }


def _isolated_flags() -> bool:
    return (
        bool(sys.flags.isolated)
        and bool(sys.flags.no_site)
        and bool(sys.flags.no_user_site)
        and bool(sys.flags.ignore_environment)
        and bool(sys.flags.safe_path)
        and bool(sys.flags.dont_write_bytecode)
        and sys.pycache_prefix == "/dev/null"
        and not Path("/dev/null").is_dir()
    )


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


def _valid_result(value: object) -> bool:
    if type(value) is not dict or set(value) != _FIELDS:
        return False
    if (
        value.get("preflight_protocol_id") != PREFLIGHT_PROTOCOL_ID
        or value.get("official_data_accessed") is not False
        or value.get("result") not in {"PASS", "STOP"}
        or value.get("implementation_check") not in {"PASS", "FAIL", "NOT_REACHED"}
        or value.get("environment_check") not in {"PASS", "FAIL", "NOT_REACHED"}
        or value.get("parity_check") not in {"PASS", "FAIL", "NOT_REACHED"}
    ):
        return False
    code = value.get("code")
    if value["result"] == "PASS":
        return (
            code == "NUMERICAL_PREFLIGHT_PASS"
            and value["implementation_check"] == "PASS"
            and value["environment_check"] == "PASS"
            and value["parity_check"] == "PASS"
        )
    if code == "STOP_NUMERICAL_ENVIRONMENT":
        return (
            value["environment_check"] == "FAIL"
            and value["parity_check"] in {"NOT_REACHED", "PASS"}
            and (
                value["implementation_check"] == "PASS"
                or (
                    value["implementation_check"] == "NOT_REACHED"
                    and value["parity_check"] == "NOT_REACHED"
                )
            )
        )
    if code == "STOP_NUMERICAL_CONTRACT":
        return (
            value["implementation_check"] == "FAIL"
            and value["environment_check"] == "NOT_REACHED"
            and value["parity_check"] == "NOT_REACHED"
        ) or (
            value["implementation_check"] == "PASS"
            and value["environment_check"] == "PASS"
            and value["parity_check"] == "FAIL"
        )
    return False


def run(package_root: Path) -> dict[str, object]:
    if not _isolated_flags():
        return _closed_environment_stop()
    try:
        from gate1model.binding import run_numerical_preflight

        result = run_numerical_preflight(package_root)
    except Exception:
        return _closed_contract_stop()
    return result if _valid_result(result) else _closed_contract_stop()


def main(argv: Sequence[str] | None = None) -> int:
    arguments = tuple(sys.argv[1:] if argv is None else argv)
    try:
        if len(arguments) != 2 or arguments[0] != "--package-root":
            raise RuntimeError("PREFLIGHT_ARGUMENTS_INVALID")
        candidate = Path(arguments[1])
        candidate.lstat()
        if candidate.is_symlink() or not candidate.is_dir():
            raise RuntimeError("PREFLIGHT_ROOT_INVALID")
        package_root = candidate.resolve(strict=True)
        if (
            not package_root.is_dir()
            or not candidate.is_absolute()
            or candidate != package_root
        ):
            raise RuntimeError("PREFLIGHT_ROOT_INVALID")
        result = run(package_root)
    except BaseException:
        result = _closed_contract_stop()
    os.write(1, _canonical_line(result))
    return 0 if result["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
