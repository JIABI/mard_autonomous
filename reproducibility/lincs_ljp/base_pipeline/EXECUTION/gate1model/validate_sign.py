"""Strict validator for the gate1model SIGN.json module manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


MANIFEST_ALGORITHM = "SHA256_CANONICAL_JSON_SORTED_FILES_V1"
EXCLUDED = frozenset({"SIGN.json"})
EXPECTED_SIGN_BINDINGS = {
    "companion_data_contract_sha256": "c345a8f2866b2121be3187df05d160838b80b111039d90cfb6482a6dc63d1c0f",
    "complete_case_exclusion_contract_sha256": "c6787cd5dbfc1ecfa1aab0cd361c4685ec1e9d6fc112b576a856ccfe6783c359",
    "design_execution_amendment_sha256": "92aac010091462403da5b3aa44628a6f6fc88ba19e7c5b25b2f7a9b077349731",
    "execution_clarification_v2_sha256": "fa24f4a65b732c0c7d0ffb51ee08572b517154c925644a1df15aa22b7aaf80ca",
    "governance_execution_amendment_sha256": "926cf96afbe5e97f21eb9308d004387dd68e48ec2454eec06d3c84b02322232b",
    "model_contract_sha256": "09087a7cd9fc5084f0b8bd71a90781d923ed288138de61053d7c0091a08897c2",
    "numerical_contract_sha256": "5a9bfac342224a91808724970d0829de9420e2305a65c9490d42c87597ecdc91",
    "numerical_runtime_lock_sha256": "87d88c1dcce167de33780d0d1103da3e059aee2d86c1a4e4f5bb37a88923cfc0",
    "reference_implementation_sha256": "0d6e86a1c161ce779d85588f4f3186f22e4d3f24fe288ac4dbe825d69ae72c23",
    "safe_return_contract_sha256": "73a9cd5909807d978dc3fd2a1f2957ff80dd24fc09c84543a0548e04eebac1f0",
    "statistics_numeric_freeze_sha256": "a97afc43c405aa3fffe8a9e9062688e92d28a2281ae4c31d46056778a4930b9f",
    "terminal_v12_safe_return_sha256": "261fc45dc882e0146a3ad99f8cf0920e7d380c560fecc45cd01dc7d77e204d18",
}
EXPECTED_AUTHORIZATION = {
    "frame_state_integration_complete": True,
    "gate1_outcome_access_authorized": False,
    "official_payload_accessed": False,
    "package_issuable": False,
    "production_authority_adapter_installed": True,
}
EXPECTED_REVIEW = {
    "author_sign": "SIGN_MODULE",
    "blocking_integration_items": 0,
    "independent_audit": "PENDING",
    "open_module_p0": 0,
    "open_module_p1": 0,
    "production_authority": "PRIMARY_ONLY_V2_INSTALLED",
    "ruff": "PASS",
    "synthetic_adversarial_tests": 35,
    "synthetic_tests_passed": 80,
    "synthetic_tests_total": 80,
}
EXPECTED_TOP_LEVEL_KEYS = frozenset(
    {
        "authorization",
        "bindings",
        "file_sha256",
        "manifest_algorithm",
        "module_manifest_sha256",
        "protocol_id",
        "review",
        "schema_version",
        "status",
    }
)


class SignValidationError(RuntimeError):
    pass


def _strict_json(path: Path) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise SignValidationError("SIGN_DUPLICATE_KEY")
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates)
    except SignValidationError:
        raise
    except Exception:
        raise SignValidationError("SIGN_INVALID_JSON") from None
    if type(value) is not dict:
        raise SignValidationError("SIGN_ROOT_INVALID")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        raise SignValidationError("SIGN_FILE_READ_FAILED") from None
    return digest.hexdigest()


def canonical_module_manifest_sha256(files: dict[str, str]) -> str:
    payload = {
        "algorithm": MANIFEST_ALGORITHM,
        "files": [
            {"path": path, "sha256": files[path]}
            for path in sorted(files, key=lambda value: value.encode("utf-8"))
        ],
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def validate_sign(root: Path) -> dict[str, int | str | bool]:
    try:
        resolved = root.resolve(strict=True)
    except OSError:
        raise SignValidationError("SIGN_ROOT_UNAVAILABLE") from None
    if not resolved.is_dir() or resolved.is_symlink():
        raise SignValidationError("SIGN_ROOT_INVALID")
    sign = _strict_json(resolved / "SIGN.json")
    if set(sign) != EXPECTED_TOP_LEVEL_KEYS:
        raise SignValidationError("SIGN_FIELD_SET_MISMATCH")
    if (
        sign.get("protocol_id")
        != "LINCS_LJP_GATE1_PRIVATE_MODEL_LAYER_V3_20260821"
        or sign.get("schema_version") != "3.0"
        or sign.get("status")
        != "SIGN_MODULE_PRIMARY_ONLY_V3_OUTER_PACKAGE_AUDIT_REQUIRED"
    ):
        raise SignValidationError("SIGN_STATUS_MISMATCH")
    if sign.get("manifest_algorithm") != MANIFEST_ALGORITHM:
        raise SignValidationError("SIGN_ALGORITHM_MISMATCH")
    if sign.get("bindings") != EXPECTED_SIGN_BINDINGS:
        raise SignValidationError("SIGN_BINDINGS_MISMATCH")
    declared = sign.get("file_sha256")
    if type(declared) is not dict:
        raise SignValidationError("SIGN_FILE_MAP_INVALID")
    actual_paths = {
        path.relative_to(resolved).as_posix()
        for path in resolved.rglob("*")
        if path.is_file()
        and path.name not in EXCLUDED
        and "__pycache__" not in path.parts
        and ".ruff_cache" not in path.parts
        and path.suffix != ".pyc"
    }
    if set(declared) != actual_paths:
        raise SignValidationError("SIGN_FILE_SET_MISMATCH")
    observed = {relative: _sha256(resolved / relative) for relative in sorted(actual_paths)}
    if declared != observed:
        raise SignValidationError("SIGN_FILE_HASH_MISMATCH")
    module_sha = canonical_module_manifest_sha256(observed)
    if sign.get("module_manifest_sha256") != module_sha:
        raise SignValidationError("SIGN_MODULE_HASH_MISMATCH")
    authorization = sign.get("authorization")
    if authorization != EXPECTED_AUTHORIZATION:
        raise SignValidationError("SIGN_OUTCOME_AUTHORIZATION_INVALID")
    if sign.get("review") != EXPECTED_REVIEW:
        raise SignValidationError("SIGN_REVIEW_MISMATCH")
    return {
        "file_count": len(observed),
        "module_manifest_sha256": module_sha,
        "outcome_access_authorized": False,
        "valid": True,
    }


if __name__ == "__main__":
    result = validate_sign(Path(__file__).resolve().parent)
    print(json.dumps(result, ensure_ascii=True, sort_keys=True, separators=(",", ":")))
