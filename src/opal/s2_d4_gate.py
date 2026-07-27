"""Readiness and phase gates for OPAL-S2/D4."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .governance import utc_now
from .validate_s2_d4 import validated_tree_digest


ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "governance/OPAL_S2_D4_DESIGN_FREEZE_MANIFEST_V1.json"
IMPLEMENTATION = ROOT / "governance/OPAL_S2_D4_IMPLEMENTATION_FREEZE_MANIFEST_V1.json"
READINESS = ROOT / "governance/FINAL_READINESS_OPAL_S2_D4.json"
DEV_LOCK = ROOT / "governance/OPAL_S2_D4_DEVELOPMENT_LOCK_V1.json"
SMOKE_CONFIG = ROOT / "config/opal_s2_d4_smoke.json"
DEV1_CONFIG = ROOT / "config/opal_s2_d4_development_v1.json"
DEV2_CONFIG = ROOT / "config/opal_s2_d4_development_v2.json"
IV_CONFIG = ROOT / "config/opal_s2_d4_internal_validation.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_check(path: Path):
    reasons = []
    if not path.is_file():
        return [f"missing:{path.name}"]
    data = json.loads(path.read_text())
    for row in data["frozen_files"]:
        p = ROOT / row["path"]
        if not p.is_file():
            reasons.append(f"missing:{row['path']}")
        elif sha(p) != row["sha256"]:
            reasons.append(f"hash_drift:{row['path']}")
    return reasons


def base_gate():
    reasons = manifest_check(DESIGN) + manifest_check(IMPLEMENTATION)
    return {"gate_ok": not reasons, "reasons": reasons}


def _validated_output(output: Path, expected_role: str):
    reasons = []
    report_path = output / "reports/validation_report.json"
    generation_path = output / "reports/generation_manifest.json"
    if not report_path.is_file() or not generation_path.is_file():
        return ["missing_validation_or_generation_report"]
    report = json.loads(report_path.read_text())
    generation = json.loads(generation_path.read_text())
    if report.get("status") != "PASS" or report.get("n_failed") != 0:
        reasons.append("validation_not_pass")
    if generation.get("run_role") != expected_role:
        reasons.append("run_role_mismatch")
    if report.get("validated_tree_sha256") != validated_tree_digest(output):
        reasons.append("validated_tree_drift")
    if generation.get("design_freeze_manifest_sha256") != sha(DESIGN):
        reasons.append("design_manifest_hash_mismatch")
    if generation.get("fixture_registry_sha256") != sha(
        ROOT / "governance/OPAL_S2_D4_FIXTURE_REGISTRY_V1.json"
    ):
        reasons.append("fixture_hash_mismatch")
    return reasons


def write_readiness(smoke_output: Path):
    gate = base_gate()
    reasons = list(gate["reasons"])
    reasons += _validated_output(smoke_output, "NON_EVIDENTIARY_SMOKE")
    if reasons:
        raise SystemExit("S2_D4_READINESS_REFUSED:" + ",".join(reasons))
    payload = {
        "schema": "OPAL_S2_D4_FINAL_READINESS_V1",
        "status": "READY_TO_RUN_S2_D4_DEVELOPMENT",
        "created_utc": utc_now(),
        "development_permitted": True,
        "internal_validation_permitted": False,
        "design_manifest_sha256": sha(DESIGN),
        "implementation_manifest_sha256": sha(IMPLEMENTATION),
        "smoke_config_sha256": sha(SMOKE_CONFIG),
        "smoke_output": str(smoke_output.resolve()),
        "smoke_validation_report_sha256": sha(smoke_output / "reports/validation_report.json"),
        "smoke_validated_tree_sha256": validated_tree_digest(smoke_output),
        "development_configs": {
            "iteration_1": sha(DEV1_CONFIG),
            "iteration_2": sha(DEV2_CONFIG),
        },
        "run_command": "./run_opal_s2_d4.sh --development",
    }
    READINESS.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def check_development(smoke_output: Path):
    reasons = list(base_gate()["reasons"])
    if not READINESS.is_file():
        reasons.append("readiness_missing")
    else:
        r = json.loads(READINESS.read_text())
        if r.get("development_permitted") is not True:
            reasons.append("development_not_permitted")
        bindings = [
            (DESIGN, r.get("design_manifest_sha256")),
            (IMPLEMENTATION, r.get("implementation_manifest_sha256")),
            (SMOKE_CONFIG, r.get("smoke_config_sha256")),
            (DEV1_CONFIG, r.get("development_configs", {}).get("iteration_1")),
            (DEV2_CONFIG, r.get("development_configs", {}).get("iteration_2")),
        ]
        for path, expected in bindings:
            if not path.is_file() or sha(path) != expected:
                reasons.append(f"readiness_binding_drift:{path.name}")
        reasons += _validated_output(smoke_output, "NON_EVIDENTIARY_SMOKE")
        if (smoke_output / "reports/validation_report.json").is_file():
            if sha(smoke_output / "reports/validation_report.json") != r.get(
                "smoke_validation_report_sha256"
            ):
                reasons.append("smoke_validation_report_drift")
    return {"gate_ok": not reasons, "development_permitted": not reasons, "reasons": reasons}


def write_development_lock(dev1: Path, dev2: Path):
    reasons = list(base_gate()["reasons"])
    reasons += _validated_output(dev1, "DEVELOPMENT_ITERATION_1_NOT_CONFIRMATORY")
    reasons += _validated_output(dev2, "DEVELOPMENT_ITERATION_2_NOT_CONFIRMATORY")
    if reasons:
        raise SystemExit("S2_D4_DEVELOPMENT_LOCK_REFUSED:" + ",".join(reasons))
    payload = {
        "schema": "OPAL_S2_D4_DEVELOPMENT_LOCK_V1",
        "status": "D3_D4_DEVELOPMENT_COMPLETE_NOT_CONFIRMATORY",
        "created_utc": utc_now(),
        "internal_validation_permitted": True,
        "design_manifest_sha256": sha(DESIGN),
        "implementation_manifest_sha256": sha(IMPLEMENTATION),
        "internal_validation_config_sha256": sha(IV_CONFIG),
        "development_runs": [
            {
                "output": str(dev1.resolve()),
                "validation_report_sha256": sha(dev1 / "reports/validation_report.json"),
                "validated_tree_sha256": validated_tree_digest(dev1),
            },
            {
                "output": str(dev2.resolve()),
                "validation_report_sha256": sha(dev2 / "reports/validation_report.json"),
                "validated_tree_sha256": validated_tree_digest(dev2),
            },
        ],
        "run_command": "./run_opal_s2_d4.sh --internal-validation",
    }
    DEV_LOCK.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def check_internal_validation():
    reasons = list(base_gate()["reasons"])
    if not DEV_LOCK.is_file():
        reasons.append("development_lock_missing")
    else:
        lock = json.loads(DEV_LOCK.read_text())
        if lock.get("internal_validation_permitted") is not True:
            reasons.append("internal_validation_not_permitted")
        if lock.get("design_manifest_sha256") != sha(DESIGN):
            reasons.append("design_manifest_drift_since_development")
        if lock.get("implementation_manifest_sha256") != sha(IMPLEMENTATION):
            reasons.append("implementation_manifest_drift_since_development")
        if lock.get("internal_validation_config_sha256") != sha(IV_CONFIG):
            reasons.append("internal_validation_config_drift")
        for item in lock.get("development_runs", []):
            out = Path(item["output"])
            if not out.is_dir() or validated_tree_digest(out) != item["validated_tree_sha256"]:
                reasons.append(f"development_output_drift:{out.name}")
            report = out / "reports/validation_report.json"
            if not report.is_file() or sha(report) != item["validation_report_sha256"]:
                reasons.append(f"development_report_drift:{out.name}")
    return {
        "gate_ok": not reasons,
        "internal_validation_permitted": not reasons,
        "reasons": reasons,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("base-check")
    wr = sub.add_parser("write-readiness"); wr.add_argument("--smoke-output", type=Path, required=True)
    cd = sub.add_parser("check-development"); cd.add_argument("--smoke-output", type=Path, required=True)
    dl = sub.add_parser("write-development-lock")
    dl.add_argument("--dev1", type=Path, required=True); dl.add_argument("--dev2", type=Path, required=True)
    sub.add_parser("check-internal-validation")
    args = ap.parse_args()
    if args.command == "base-check":
        result = base_gate()
    elif args.command == "write-readiness":
        result = write_readiness(args.smoke_output.resolve())
    elif args.command == "check-development":
        result = check_development(args.smoke_output.resolve())
    elif args.command == "write-development-lock":
        result = write_development_lock(args.dev1.resolve(), args.dev2.resolve())
    else:
        result = check_internal_validation()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("gate_ok", True) and not result.get("reasons") else 2


if __name__ == "__main__":
    raise SystemExit(main())
