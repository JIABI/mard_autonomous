#!/usr/bin/env python3
"""Validate an exact-four-file safe-return directory."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from safe_return_contract import (
    ContractError,
    PROTOCOL_ID,
    SCHEMA_VERSION,
    canonical_json_bytes,
    validate_return_directory,
)


def validation_report(directory: Path) -> tuple[dict[str, object], int]:
    try:
        validated = validate_return_directory(directory)
        digest = hashlib.sha256()
        for name in sorted(path.name for path in directory.iterdir()):
            data = (directory / name).read_bytes()
            digest.update(len(name).to_bytes(4, "big"))
            digest.update(name.encode("ascii"))
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(data)
    except (ContractError, OSError) as exc:
        code = exc.code if isinstance(exc, ContractError) else "DIRECTORY_ACCESS_INVALID"
        return {
            "schema_version": SCHEMA_VERSION,
            "validator_protocol_id": PROTOCOL_ID,
            "result": "FAIL",
            "code": code,
            "validated_stage": None,
            "validated_route": None,
            "return_set_sha256": None,
        }, 2
    return {
        "schema_version": SCHEMA_VERSION,
        "validator_protocol_id": PROTOCOL_ID,
        "result": "PASS",
        "code": "PASS",
        "validated_stage": validated.stage,
        "validated_route": validated.route,
        "return_set_sha256": digest.hexdigest(),
    }, 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a LINCS-LJP Gate 1 safe-return directory")
    parser.add_argument("directory")
    parser.add_argument("--report", help="Write a non-packable VALIDATION_REPORT.json outside the return directory")
    args = parser.parse_args()
    directory = Path(args.directory)
    report_target = Path(args.report) if args.report else None
    if report_target is not None:
        try:
            inside_return = report_target.resolve().is_relative_to(directory.resolve())
        except OSError:
            inside_return = True
        if inside_return:
            report = {
                "schema_version": SCHEMA_VERSION,
                "validator_protocol_id": PROTOCOL_ID,
                "result": "FAIL",
                "code": "REPORT_TARGET_INVALID",
                "validated_stage": None,
                "validated_route": None,
                "return_set_sha256": None,
            }
            print(canonical_json_bytes(report).decode("ascii"), end="")
            return 2
    report, exit_code = validation_report(directory)
    encoded = canonical_json_bytes(report)
    if report_target is not None:
        try:
            report_target.write_bytes(encoded)
        except OSError:
            report = {
                "schema_version": SCHEMA_VERSION,
                "validator_protocol_id": PROTOCOL_ID,
                "result": "FAIL",
                "code": "REPORT_WRITE_FAILED",
                "validated_stage": None,
                "validated_route": None,
                "return_set_sha256": None,
            }
            print(canonical_json_bytes(report).decode("ascii"), end="")
            return 2
    print(encoded.decode("ascii"), end="")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
