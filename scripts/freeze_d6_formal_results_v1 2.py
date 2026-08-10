#!/usr/bin/env python3
"""Freeze and locally back up the completed OPAL-FRONTIER G3-D6 formal results.

This is a post-run archival utility. It never generates experiment data, reads
secret seed files, or modifies an existing formal output. It:

1. verifies the calibration/validation seals and current runtime readiness;
2. writes an append-only, per-file SHA-256 freeze manifest;
3. copies the complete result/evidence surface outside OPAL_G3;
4. verifies every copied byte against the freeze manifest;
5. creates a compressed tar archive and SHA-256 sidecar; and
6. makes the expanded backup read-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opal import frontier_d6_gate as GATE  # noqa: E402
from opal import frontier_d5_common as FC  # noqa: E402


CAL_DIR = ROOT / "outputs" / "opal_frontier_g3_d6_calibration_v1"
VAL_DIR = ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation_v1"
FREEZE = ROOT / "governance" / "OPAL_FRONTIER_G3_D6_FORMAL_RESULTS_FREEZE_V1.json"
BACKUP_NAME = "OPAL_FRONTIER_G3_D6_FORMAL_RESULTS_V1"
BACKUP_PARENT = ROOT.parent / "OPAL_G3_FROZEN_BACKUPS"
BACKUP_ROOT = BACKUP_PARENT / BACKUP_NAME
ARCHIVE = BACKUP_PARENT / f"{BACKUP_NAME}.tar.gz"
ARCHIVE_SHA = BACKUP_PARENT / f"{BACKUP_NAME}.tar.gz.sha256"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def preflight() -> dict:
    required = [
        CAL_DIR / "reports" / "d6_formal_validation.json",
        CAL_DIR / "reports" / "run_seal.json",
        VAL_DIR / "reports" / "d6_formal_validation.json",
        VAL_DIR / "reports" / "04_primary_claim.json",
        VAL_DIR / "reports" / "05_sensitivity_estimation.json",
        VAL_DIR / "reports" / "run_seal.json",
        ROOT / "governance" / "OPAL_FRONTIER_G3_D6_RUN_COMMITMENTS_V1.json",
        ROOT / "governance" / "OPAL_FRONTIER_G3_D6_CALIBRATION_FREEZE_V1.json",
        ROOT / "governance" / "OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_SEAL_V1.json",
        ROOT / "governance" / "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V3.json",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    require(not missing, f"MISSING_REQUIRED_FORMAL_ARTIFACTS:{missing}")
    require(not FREEZE.exists(), "FORMAL_RESULTS_FREEZE_ALREADY_EXISTS_REFUSING_OVERWRITE")
    require(not BACKUP_ROOT.exists(), "BACKUP_DIRECTORY_ALREADY_EXISTS_REFUSING_OVERWRITE")
    require(not ARCHIVE.exists(), "BACKUP_ARCHIVE_ALREADY_EXISTS_REFUSING_OVERWRITE")
    require(not ARCHIVE_SHA.exists(), "BACKUP_ARCHIVE_SHA_ALREADY_EXISTS_REFUSING_OVERWRITE")

    cal_validator = load(
        "outputs/opal_frontier_g3_d6_calibration_v1/reports/d6_formal_validation.json"
    )
    val_validator = load(
        "outputs/opal_frontier_g3_d6_independent_validation_v1/reports/d6_formal_validation.json"
    )
    cal_freeze = load("governance/OPAL_FRONTIER_G3_D6_CALIBRATION_FREEZE_V1.json")
    val_seal = load("governance/OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_SEAL_V1.json")
    primary = load(
        "outputs/opal_frontier_g3_d6_independent_validation_v1/reports/04_primary_claim.json"
    )
    sensitivity = load(
        "outputs/opal_frontier_g3_d6_independent_validation_v1/reports/05_sensitivity_estimation.json"
    )
    commitments = load("governance/OPAL_FRONTIER_G3_D6_RUN_COMMITMENTS_V1.json")

    require(
        cal_validator.get("status") == "D6_FORMAL_VALIDATION_PASS"
        and cal_validator.get("n_failed") == 0,
        "CALIBRATION_VALIDATOR_NOT_PASS",
    )
    require(
        cal_freeze.get("status") == "CALIBRATION_LOCK_PASSED"
        and cal_freeze.get("validation_permitted") is True,
        "CALIBRATION_FREEZE_NOT_PASSED",
    )
    require(
        val_validator.get("status") == "D6_FORMAL_VALIDATION_PASS"
        and val_validator.get("n_failed") == 0,
        "INDEPENDENT_VALIDATION_VALIDATOR_NOT_PASS",
    )
    require(
        val_seal.get("single_run_completed") is True
        and val_seal.get("rerun_permitted") is False,
        "INDEPENDENT_VALIDATION_NOT_SEALED_SINGLE_RUN",
    )
    require(primary.get("status") == val_seal.get("primary_claim_status"), "PRIMARY_STATUS_DRIFT")
    require(
        sensitivity.get("role") == "ESTIMATION_ONLY"
        and sensitivity.get("binding_threshold") is None,
        "SENSITIVITY_ROLE_DRIFT",
    )
    require(
        commitments.get("calibration_commitment_sha256")
        != commitments.get("validation_commitment_sha256"),
        "FORMAL_COMMITMENTS_IDENTICAL",
    )
    require(GATE._verify_run_integrity(CAL_DIR), "CALIBRATION_RUN_MANIFEST_DRIFT")
    require(GATE._verify_run_integrity(VAL_DIR), "VALIDATION_RUN_MANIFEST_DRIFT")
    require(
        GATE._run_seal_sha(CAL_DIR) == cal_freeze.get("calibration_output_run_seal_sha256"),
        "CALIBRATION_RUN_SEAL_DRIFT",
    )
    require(
        GATE._run_seal_sha(VAL_DIR) == val_seal.get("validation_output_run_seal_sha256"),
        "VALIDATION_RUN_SEAL_DRIFT",
    )
    runtime = GATE.verify_runtime_readiness()
    require(runtime.get("runtime_ready") is True, f"RUNTIME_READINESS_DRIFT:{runtime.get('failed')}")

    sens = sensitivity["sensitivity"]
    return {
        "calibration_validator": cal_validator["status"],
        "calibration_lock_status": cal_freeze["status"],
        "calibration_tau": cal_freeze["tau"],
        "calibration_lock_k": cal_freeze["lock_k"],
        "calibration_lock_n": cal_freeze["n_lock"],
        "calibration_lock_ucb": cal_freeze["lock_ucb"],
        "validation_validator": val_validator["status"],
        "primary_claim_status": primary["status"],
        "null_validation_k": primary["null_validation"]["k"],
        "null_validation_n": primary["null_validation"]["n"],
        "null_validation_ucb": primary["null_validation"]["ucb"],
        "sensitivity_k": sens["k"],
        "sensitivity_n": sens["n"],
        "sensitivity_point": sens["point"],
        "sensitivity_ci_lo": sens["ci_lo"],
        "sensitivity_ci_hi": sens["ci_hi"],
        "sensitivity_role": sensitivity["role"],
        "runtime_readiness_status": runtime["status"],
        "runtime_code_tree_sha256": runtime["current_code_tree_sha256"],
    }


def selected_files() -> list[Path]:
    files: set[Path] = set()
    for directory in (CAL_DIR, VAL_DIR):
        files.update(p for p in directory.rglob("*") if p.is_file() and not p.is_symlink())

    patterns = [
        "governance/OPAL_FRONTIER_G3_D6_*.json",
        "config/opal_frontier_g3_d6*.json",
        "protocol/OPAL_FRONTIER_G3_D6*.md",
        "design/frontier_d6/*.py",
        "design/frontier_d6/corrigendum_v1/*.py",
    ]
    for pattern in patterns:
        files.update(p for p in ROOT.glob(pattern) if p.is_file() and not p.is_symlink())

    explicit = [
        "run_opal_frontier_g3_d6.sh",
        "requirements.txt",
        "requirements_lock.txt",
        "src/opal/frontier_d5_common.py",
        "src/opal/frontier_d6_common.py",
        "src/opal/generate_frontier_d6.py",
        "src/opal/reduce_frontier_d6.py",
        "src/opal/validate_frontier_d6.py",
        "src/opal/frontier_d6_gate.py",
        "tests/test_frontier_d6_implementation_v1.py",
        "tests/test_frontier_d6_formal_execution_v2.py",
        "tests/test_frontier_d6_runtime_hash_gate_v3.py",
    ]
    for rel in explicit:
        p = ROOT / rel
        if p.is_file() and not p.is_symlink():
            files.add(p)
    return sorted(files, key=lambda p: str(p.relative_to(ROOT)))


def build_manifest(preflight_result: dict, files: list[Path]) -> dict:
    protected = {}
    total_bytes = 0
    for path in files:
        rel = str(path.relative_to(ROOT))
        size = path.stat().st_size
        total_bytes += size
        protected[rel] = {"sha256": sha256(path), "bytes": size}
    aggregate_input = {rel: value["sha256"] for rel, value in protected.items()}
    aggregate = hashlib.sha256(
        json.dumps(aggregate_input, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "schema": "OPAL_FRONTIER_G3_D6_FORMAL_RESULTS_FREEZE_V1",
        "status": "D6_FORMAL_RESULTS_FROZEN_VERIFIED",
        "study_id": "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1",
        "evidence_role": "FORMAL_CALIBRATION_AND_SINGLE_INDEPENDENT_VALIDATION",
        "formal_results_must_not_be_rerun_or_overwritten": True,
        "secret_seed_files_included": False,
        "secret_seed_policy": (
            "Secret seed files remain outside the repository and outside this backup; "
            "only their registered SHA-256 commitments are archived."
        ),
        "scientific_result": preflight_result,
        "n_protected_files": len(protected),
        "total_protected_bytes": total_bytes,
        "protected_files": protected,
        "aggregate_protected_sha256": aggregate,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "backup": {
            "expanded_local_backup": str(BACKUP_ROOT),
            "compressed_local_archive": str(ARCHIVE),
            "storage_scope": "LOCAL_SAME_DISK_BACKUP",
            "offsite_or_independent_media": False,
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def copy_and_verify(manifest: dict, files: list[Path]) -> dict:
    project_copy = BACKUP_ROOT / "OPAL_G3"
    project_copy.mkdir(parents=True, exist_ok=False)
    for source in files:
        rel = source.relative_to(ROOT)
        destination = project_copy / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    freeze_copy = project_copy / FREEZE.relative_to(ROOT)
    freeze_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FREEZE, freeze_copy)

    mismatches = []
    copied_bytes = 0
    for rel, expected in manifest["protected_files"].items():
        original = ROOT / rel
        backup = project_copy / rel
        original_hash = sha256(original) if original.is_file() else None
        backup_hash = sha256(backup) if backup.is_file() else None
        if original_hash != expected["sha256"] or backup_hash != expected["sha256"]:
            mismatches.append(
                {
                    "file": rel,
                    "expected": expected["sha256"],
                    "original": original_hash,
                    "backup": backup_hash,
                }
            )
        else:
            copied_bytes += backup.stat().st_size
    require(not mismatches, f"BACKUP_BYTE_VERIFICATION_FAILED:{mismatches[:5]}")
    require(sha256(FREEZE) == sha256(freeze_copy), "FREEZE_MANIFEST_COPY_MISMATCH")

    verification = {
        "schema": "OPAL_FRONTIER_G3_D6_FORMAL_RESULTS_BACKUP_VERIFICATION_V1",
        "status": "PASS",
        "n_files_verified": len(manifest["protected_files"]),
        "copied_bytes_verified": copied_bytes,
        "aggregate_protected_sha256": manifest["aggregate_protected_sha256"],
        "freeze_manifest_sha256": sha256(FREEZE),
        "original_vs_backup_mismatches": [],
        "secret_seed_files_included": False,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_json(BACKUP_ROOT / "BACKUP_VERIFICATION.json", verification)
    return verification


def write_backup_docs(manifest: dict) -> None:
    readme = f"""# OPAL-FRONTIER G3-D6 formal-results frozen backup

Status: `D6_FORMAL_RESULTS_FROZEN_VERIFIED`

This directory contains a byte-verified local backup of the complete formal
calibration and single independent-validation outputs, their governance seals,
frozen inputs, implementation code, and tests.

- Protected files: {manifest['n_protected_files']}
- Aggregate protected SHA-256: `{manifest['aggregate_protected_sha256']}`
- Primary claim: `{manifest['scientific_result']['primary_claim_status']}`
- NULL validation: {manifest['scientific_result']['null_validation_k']}/{manifest['scientific_result']['null_validation_n']}
  with registered one-sided UCB {manifest['scientific_result']['null_validation_ucb']:.15g}
- Sensitivity: {manifest['scientific_result']['sensitivity_k']}/{manifest['scientific_result']['sensitivity_n']}
  = {manifest['scientific_result']['sensitivity_point']:.6f}, estimation only.

Secret seed files are deliberately excluded. Only their public commitments are
archived. This is a local same-disk backup, not an off-site or independent-media
backup.

Verify the expanded copy with:

```bash
python3 VERIFY_BACKUP.py
```
"""
    atomic_text(BACKUP_ROOT / "README.md", readme)

    verifier = """#!/usr/bin/env python3
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "OPAL_G3"
MANIFEST = PROJECT / "governance" / "OPAL_FRONTIER_G3_D6_FORMAL_RESULTS_FREEZE_V1.json"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

try:
    manifest = json.loads(MANIFEST.read_text())
    failed = []
    for rel, expected in manifest["protected_files"].items():
        path = PROJECT / rel
        actual = sha256(path) if path.is_file() else None
        if actual != expected["sha256"]:
            failed.append({"file": rel, "expected": expected["sha256"], "actual": actual})
    result = {
        "status": "PASS" if not failed else "FAIL",
        "n_checked": len(manifest["protected_files"]),
        "n_failed": len(failed),
        "failed": failed[:20],
        "aggregate_protected_sha256": manifest["aggregate_protected_sha256"],
    }
except Exception as exc:
    result = {"status": "FAIL", "reason": type(exc).__name__}
print(json.dumps(result, indent=2))
raise SystemExit(0 if result["status"] == "PASS" else 1)
"""
    atomic_text(BACKUP_ROOT / "VERIFY_BACKUP.py", verifier)


def create_archive() -> dict:
    with tarfile.open(ARCHIVE, "w:gz", compresslevel=6) as tf:
        tf.add(BACKUP_ROOT, arcname=BACKUP_NAME, recursive=True)
    archive_hash = sha256(ARCHIVE)
    atomic_text(ARCHIVE_SHA, f"{archive_hash}  {ARCHIVE.name}\n")
    with tarfile.open(ARCHIVE, "r:gz") as tf:
        members = tf.getmembers()
        require(any(m.name.endswith("/BACKUP_VERIFICATION.json") for m in members), "ARCHIVE_MISSING_VERIFICATION")
        require(
            any(
                m.name.endswith(
                    "/OPAL_G3/governance/OPAL_FRONTIER_G3_D6_FORMAL_RESULTS_FREEZE_V1.json"
                )
                for m in members
            ),
            "ARCHIVE_MISSING_FREEZE_MANIFEST",
        )
    return {
        "archive": str(ARCHIVE),
        "archive_sha256": archive_hash,
        "archive_bytes": ARCHIVE.stat().st_size,
        "sidecar": str(ARCHIVE_SHA),
        "tar_members": len(members),
    }


def make_backup_read_only() -> None:
    for path in BACKUP_ROOT.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    for path in sorted(
        (p for p in BACKUP_ROOT.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        path.chmod(0o555)
    BACKUP_ROOT.chmod(0o555)
    ARCHIVE.chmod(0o444)
    ARCHIVE_SHA.chmod(0o444)


def main() -> int:
    scientific = preflight()
    files = selected_files()
    manifest = build_manifest(scientific, files)
    atomic_json(FREEZE, manifest)
    verification = copy_and_verify(manifest, files)
    write_backup_docs(manifest)
    archive = create_archive()
    make_backup_read_only()
    result = {
        "status": "D6_FORMAL_RESULTS_FROZEN_AND_BACKED_UP",
        "freeze_manifest": str(FREEZE),
        "freeze_manifest_sha256": sha256(FREEZE),
        "n_protected_files": manifest["n_protected_files"],
        "total_protected_bytes": manifest["total_protected_bytes"],
        "aggregate_protected_sha256": manifest["aggregate_protected_sha256"],
        "backup_directory": str(BACKUP_ROOT),
        "backup_verification": verification["status"],
        **archive,
        "backup_read_only": True,
        "secret_seed_files_included": False,
        "offsite_or_independent_media_backup": False,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
