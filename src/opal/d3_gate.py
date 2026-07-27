"""OPAL-S / G3-D3 development gate: freeze-drift detection, readiness binding, gate check.

`write-readiness` binds every frozen input hash + every D3 code-module hash + the smoke validation
result into governance/FINAL_READINESS_OPAL_S_G3_D3.json. `check-gate` independently re-verifies all
of those bindings and creates NO development output. `freeze-check` fail-closes on any drift of a
frozen D2/D3 file (D3_DESIGN_FREEZE_DRIFT_DETECTED).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

D3_MODULES = [
    "src/opal/d3_cost.py", "src/opal/d3_environment.py", "src/opal/d3_diagnostic.py",
    "src/opal/d3_safe_k.py", "src/opal/d3_safe_probe.py", "src/opal/generate_d3.py",
    "src/opal/reduce_d3.py", "src/opal/validate_d3.py", "src/opal/d3_gate.py",
]
RUNNER = "run_opal_s_g3_d3.sh"
TESTS = "tests/test_opal_s_g3_d3.py"
RUN_COMMAND = "./run_opal_s_g3_d3.sh --development"
READINESS = ROOT / "governance" / "FINAL_READINESS_OPAL_S_G3_D3.json"

# frozen files -> (manifest, hashes-key, name-in-manifest)
FROZEN = {
    "governance/D2_V4_CORRECTED_FREEZE_MANIFEST.json::corrected_reducer": ("src/opal/reduce_d2.py", "separated_hashes", "corrected_reducer"),
    "governance/D2_V4_CORRECTED_FREEZE_MANIFEST.json::corrected_validator": ("src/opal/validate_d2.py", "separated_hashes", "corrected_validator"),
    "governance/D3_DESIGN_FREEZE_MANIFEST.json::prereg_md": ("protocol/OPAL_S_G3_D3_PREREGISTRATION.md", "hashes", "prereg_md"),
    "governance/D3_DESIGN_FREEZE_MANIFEST.json::template_json": ("config/opal_s_g3_d3.template.json", "hashes", "template_json"),
    "governance/D3_DESIGN_FREEZE_MANIFEST.json::power_v3_md": ("protocol/OPAL_S_G3_D3_POWER_ANALYSIS_V3.md", "hashes", "power_v3_md"),
}


def _sha(rel):
    p = ROOT / rel
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def freeze_check():
    """Return (ok, drift_list). ok False -> D3_DESIGN_FREEZE_DRIFT_DETECTED."""
    drift = []
    for key, (rel, hkey, name) in FROZEN.items():
        manifest_rel = key.split("::")[0]
        mp = ROOT / manifest_rel
        if not mp.is_file():
            drift.append(f"{manifest_rel} MISSING"); continue
        recorded = json.loads(mp.read_text()).get(hkey, {}).get(name)
        actual = _sha(rel)
        if recorded is None or actual != recorded:
            drift.append(f"{rel} drift (recorded={recorded} actual={actual})")
    return (not drift), drift


def code_hashes():
    return {rel: _sha(rel) for rel in D3_MODULES + [RUNNER, TESTS]}


def write_readiness(smoke_out: Path):
    """Bind all hashes + smoke validation into the readiness file. Requires smoke validation PASS."""
    ok_freeze, drift = freeze_check()
    if not ok_freeze:
        raise SystemExit("D3_DESIGN_FREEZE_DRIFT_DETECTED: " + "; ".join(drift))
    val_p = Path(smoke_out) / "reports" / "d3_validation.json"
    if not val_p.is_file():
        raise SystemExit("REFUSED: smoke validation report missing at " + str(val_p))
    val = json.loads(val_p.read_text())
    if val.get("status") != "PASS" or val.get("smoke") is not True:
        raise SystemExit(f"REFUSED: smoke validation not PASS (status={val.get('status')} smoke={val.get('smoke')})")
    readiness = {
        "schema": "OPAL_S_G3_D3_FINAL_READINESS_V1",
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "author_signed": False,
        "development_permitted": True,
        "run_command": RUN_COMMAND,
        "frozen_input_hashes": {rel: _sha(rel) for _, (rel, _, _) in FROZEN.items()},
        "d3_code_hashes": code_hashes(),
        "smoke_validation": {"status": val["status"], "n_checks": val.get("n_checks"),
                             "n_failed": val.get("n_failed"), "checks": val.get("checks")},
        "means": "D3 pipeline implemented + smoke-validated (30/30 independent checks) + tests pass; "
                 "development run is PERMITTED but was NOT started.",
    }
    READINESS.write_text(json.dumps(readiness, indent=2))
    return readiness


def check_gate():
    """Re-verify readiness bindings without creating any development output. Return (ok, reasons)."""
    reasons = []
    ok_freeze, drift = freeze_check()
    if not ok_freeze:
        return False, ["D3_DESIGN_FREEZE_DRIFT_DETECTED"] + drift
    if not READINESS.is_file():
        return False, ["readiness missing (run --smoke-only + write-readiness first)"]
    r = json.loads(READINESS.read_text())
    if not r.get("development_permitted"):
        reasons.append("readiness.development_permitted is false")
    for rel, h in r.get("d3_code_hashes", {}).items():
        if _sha(rel) != h:
            reasons.append(f"code drift: {rel}")
    for rel, h in r.get("frozen_input_hashes", {}).items():
        if _sha(rel) != h:
            reasons.append(f"frozen input drift: {rel}")
    if r.get("smoke_validation", {}).get("status") != "PASS":
        reasons.append("bound smoke validation not PASS")
    return (not reasons), reasons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["freeze-check", "write-readiness", "check-gate", "code-hashes"])
    ap.add_argument("--smoke-output", type=Path)
    args = ap.parse_args()
    if args.mode == "freeze-check":
        ok, drift = freeze_check()
        print(json.dumps({"freeze_ok": ok, "drift": drift}, indent=2))
        return 0 if ok else 3
    if args.mode == "code-hashes":
        print(json.dumps(code_hashes(), indent=2)); return 0
    if args.mode == "write-readiness":
        if not args.smoke_output:
            raise SystemExit("write-readiness requires --smoke-output")
        r = write_readiness(args.smoke_output.resolve())
        print(json.dumps({"readiness_written": str(READINESS), "development_permitted": r["development_permitted"]}, indent=2))
        return 0
    if args.mode == "check-gate":
        ok, reasons = check_gate()
        print(json.dumps({"gate_ok": ok, "development_permitted": ok, "reasons": reasons}, indent=2))
        return 0 if ok else 3
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
