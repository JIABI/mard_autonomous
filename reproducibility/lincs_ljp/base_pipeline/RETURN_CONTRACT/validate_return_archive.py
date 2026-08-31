#!/usr/bin/env python3
"""Validate an exact-four-member LINCS-LJP Gate 1 safe-return ZIP."""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import zipfile
from pathlib import Path

from safe_return_contract import (
    ContractError,
    MAX_MEMBER_BYTES,
    PACKABLE_FILES,
    PROTOCOL_ID,
    SCHEMA_VERSION,
    canonical_json_bytes,
    validate_documents,
)


MAX_ARCHIVE_BYTES = 5_000_000
MAX_TOTAL_UNCOMPRESSED_BYTES = 4_000_000


def _fail(code: str) -> None:
    raise ContractError(code)


def validate_archive(path: str | os.PathLike[str]):
    archive = Path(path)
    try:
        info = archive.lstat()
    except OSError:
        _fail("ARCHIVE_ACCESS_INVALID")
    if not stat.S_ISREG(info.st_mode) or archive.is_symlink() or info.st_nlink != 1:
        _fail("ARCHIVE_NOT_EXACT_REGULAR_FILE")
    if info.st_size > MAX_ARCHIVE_BYTES:
        _fail("ARCHIVE_SIZE_INVALID")
    try:
        with zipfile.ZipFile(archive, "r") as handle:
            if handle.comment:
                _fail("ARCHIVE_COMMENT_FORBIDDEN")
            members = handle.infolist()
            names = [member.filename for member in members]
            if len(names) != len(set(names)):
                _fail("ARCHIVE_DUPLICATE_MEMBER")
            if set(names) != set(PACKABLE_FILES) or len(names) != 4:
                _fail("ARCHIVE_MEMBER_SET_INVALID")
            documents: dict[str, bytes] = {}
            total = 0
            for member in members:
                if member.filename not in PACKABLE_FILES:
                    _fail("ARCHIVE_PATH_INVALID")
                if member.filename.startswith(("/", "\\")) or "/" in member.filename or "\\" in member.filename:
                    _fail("ARCHIVE_PATH_INVALID")
                if member.is_dir() or member.comment or member.extra:
                    _fail("ARCHIVE_NONCONTENT_METADATA_FORBIDDEN")
                if member.flag_bits & 0x1:
                    _fail("ARCHIVE_ENCRYPTION_FORBIDDEN")
                if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    _fail("ARCHIVE_COMPRESSION_INVALID")
                mode = (member.external_attr >> 16) & 0xFFFF
                if member.create_system != 3 or not stat.S_ISREG(mode) or stat.S_ISLNK(mode):
                    _fail("ARCHIVE_MEMBER_NOT_EXACT_REGULAR_FILE")
                if member.file_size > MAX_MEMBER_BYTES:
                    _fail("MEMBER_TOO_LARGE")
                total += member.file_size
                if total > MAX_TOTAL_UNCOMPRESSED_BYTES:
                    _fail("ARCHIVE_SIZE_INVALID")
                try:
                    data = handle.read(member)
                except (OSError, RuntimeError, zipfile.BadZipFile):
                    _fail("ARCHIVE_CONTENT_INVALID")
                if len(data) != member.file_size:
                    _fail("ARCHIVE_CONTENT_INVALID")
                documents[member.filename] = data
    except ContractError:
        raise
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile):
        _fail("ARCHIVE_FORMAT_INVALID")
    return validate_documents(documents)


def validation_report(archive: Path) -> tuple[dict[str, object], int]:
    try:
        validated = validate_archive(archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    except (ContractError, OSError) as exc:
        code = exc.code if isinstance(exc, ContractError) else "ARCHIVE_ACCESS_INVALID"
        return {
            "schema_version": SCHEMA_VERSION,
            "validator_protocol_id": PROTOCOL_ID,
            "result": "FAIL",
            "code": code,
            "validated_stage": None,
            "validated_route": None,
            "archive_sha256": None,
            "archive_member_count": None,
        }, 2
    return {
        "schema_version": SCHEMA_VERSION,
        "validator_protocol_id": PROTOCOL_ID,
        "result": "PASS",
        "code": "PASS",
        "validated_stage": validated.stage,
        "validated_route": validated.route,
        "archive_sha256": digest,
        "archive_member_count": 4,
    }, 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a LINCS-LJP Gate 1 safe-return ZIP")
    parser.add_argument("archive")
    parser.add_argument("--report", help="Write a non-packable VALIDATION_REPORT.json beside, never inside, the ZIP")
    args = parser.parse_args()
    archive = Path(args.archive)
    report_target = Path(args.report) if args.report else None
    if report_target is not None:
        try:
            overwrites_archive = report_target.resolve() == archive.resolve()
        except OSError:
            overwrites_archive = True
        if overwrites_archive:
            report = {
                "schema_version": SCHEMA_VERSION,
                "validator_protocol_id": PROTOCOL_ID,
                "result": "FAIL",
                "code": "REPORT_TARGET_INVALID",
                "validated_stage": None,
                "validated_route": None,
                "archive_sha256": None,
                "archive_member_count": None,
            }
            print(canonical_json_bytes(report).decode("ascii"), end="")
            return 2
    report, exit_code = validation_report(archive)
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
                "archive_sha256": None,
                "archive_member_count": None,
            }
            print(canonical_json_bytes(report).decode("ascii"), end="")
            return 2
    print(encoded.decode("ascii"), end="")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
