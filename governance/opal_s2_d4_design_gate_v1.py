#!/usr/bin/env python3
"""Read-only design-freeze drift gate for OPAL-S2/D4."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "governance/OPAL_S2_D4_DESIGN_FREEZE_MANIFEST_V1.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    failures = []
    for row in manifest["frozen_files"]:
        path = ROOT / row["path"]
        if not path.is_file():
            failures.append(f"MISSING:{row['path']}")
        elif sha256(path) != row["sha256"]:
            failures.append(f"HASH_DRIFT:{row['path']}")

    cert = json.loads((ROOT / "design/opal_s2_d4_exact_coverage_certificate_v1.json").read_text())
    power = json.loads((ROOT / "design/opal_s2_d4_power_compute_report_v1.json").read_text())
    config = json.loads((ROOT / "config/opal_s2_d4_design_v1.json").read_text())
    risk = json.loads((ROOT / "governance/OPAL_S2_D4_SEQUENTIAL_RISK_CONTRACT_V1.json").read_text())

    if not cert.get("all_rows_pass"):
        failures.append("EXACT_COVERAGE_NOT_PASS")
    if not power.get("all_checks_pass"):
        failures.append("POWER_COMPUTE_NOT_PASS")
    if abs(float(risk["risk_budget"]["sum"]) - 0.05) > 1e-12:
        failures.append("RISK_BUDGET_NOT_0_05")
    if config.get("implementation_permitted") is not True:
        failures.append("IMPLEMENTATION_NOT_PERMITTED")
    if config.get("calibration_permitted") is not False:
        failures.append("CALIBRATION_PREMATURELY_PERMITTED")
    if config.get("evaluation_permitted") is not False:
        failures.append("EVALUATION_PREMATURELY_PERMITTED")
    if manifest.get("scientific_run_authorized") is not False:
        failures.append("SCIENTIFIC_RUN_PREMATURELY_AUTHORIZED")

    return {
        "status": "PASS" if not failures else "FAIL",
        "design_freeze_valid": not failures,
        "implementation_permitted": config.get("implementation_permitted"),
        "scientific_run_authorized": manifest.get("scientific_run_authorized"),
        "n_frozen_files": len(manifest["frozen_files"]),
        "failures": failures,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args()
    result = check(args.manifest.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["design_freeze_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
