"""OPAL-S / G3-D3 CORRECTIVE development gate: freeze/invalid-run/sizing binding, readiness, gate.

`write-readiness` binds the D2+D3 freeze, the preserved-invalid-run manifest, the sample-size
contract, the power-V3 solution, every corrective code-module hash, and the corrective smoke
validation into governance/FINAL_READINESS_OPAL_S_G3_D3_CORRECTIVE_V1.json. `check-gate`
independently re-verifies all bindings + the dev-config sizing preflight and creates NO output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from . import d3_gate
from . import d3_invalid_run
from . import d3_sample_size as SS

ROOT = Path(__file__).resolve().parents[2]

CORRECTIVE_MODULES = [
    "src/opal/generate_d3_corrective.py", "src/opal/reduce_d3_corrective.py",
    "src/opal/validate_d3_corrective.py", "src/opal/d3_policy.py", "src/opal/d3_features.py",
    "src/opal/d3_folds.py", "src/opal/d3_crn.py", "src/opal/d3_inference.py",
    "src/opal/d3_sample_size.py", "src/opal/d3_invalid_run.py", "src/opal/d3_corrective_gate.py",
    "src/opal/d3_environment.py", "src/opal/d3_cost.py", "src/opal/d3_diagnostic.py",
    "src/opal/d3_safe_k.py", "src/opal/d3_safe_probe.py",
]
RUNNER = "run_opal_s_g3_d3.sh"
TESTS = "tests/test_opal_s_g3_d3_corrective.py"
DEV_CONFIG = "config/opal_s_g3_d3_corrective_v1.json"
SMOKE_CONFIG = "config/opal_s_g3_d3_corrective_smoke.json"
FROZEN_REFS = {
    "d2_freeze": "governance/D2_V4_CORRECTED_FREEZE_MANIFEST.json",
    "d3_design_freeze": "governance/D3_DESIGN_FREEZE_MANIFEST.json",
    "invalid_run_manifest": "governance/D3_INVALID_IMPLEMENTATION_RUN_MANIFEST.json",
    "sample_size_contract": "governance/D3_CORRECTIVE_SAMPLE_SIZE_CONTRACT.json",
    "power_v3": "design/opal_s_g3_d3_power_scenarios_v3.json",
}
RUN_COMMAND = "./run_opal_s_g3_d3.sh --corrective-development-v1"
RESUME_COMMAND = "./run_opal_s_g3_d3.sh --corrective-development-v1 --resume"
READINESS = ROOT / "governance" / "FINAL_READINESS_OPAL_S_G3_D3_CORRECTIVE_V1.json"


def _sha(rel):
    p = ROOT / rel
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def code_hashes():
    return {rel: _sha(rel) for rel in CORRECTIVE_MODULES + [RUNNER, TESTS, DEV_CONFIG, SMOKE_CONFIG]}


def _preconditions(smoke_out: Path):
    """Return (ok, reasons, artefacts) for the corrective gate without side effects."""
    reasons = []
    ok_fr, drift = d3_gate.freeze_check()
    if not ok_fr:
        reasons.append("D3_DESIGN_FREEZE_DRIFT_DETECTED: " + "; ".join(drift))
    intact, idrift = d3_invalid_run.verify()
    if not intact:
        reasons.append("invalid-run drift: " + "; ".join(idrift))
    ss = SS.build_contract()
    if not ss["consistent"]:
        reasons.append("D3_CORRECTIVE_SAMPLE_SIZE_CONTRACT_INCONSISTENT")
    dev_cfg = json.loads((ROOT / DEV_CONFIG).read_text())
    pf = SS.preflight_config(dev_cfg)
    if not pf["meets_all_and_within_cap"]:
        reasons.append("dev config sizing preflight failed: " + json.dumps(pf["endpoint_meets_floor"]))
    val = None
    if smoke_out is not None:
        vp = Path(smoke_out) / "reports" / "d3_corrective_validation.json"
        if not vp.is_file():
            reasons.append("corrective smoke validation report missing")
        else:
            val = json.loads(vp.read_text())
            if val.get("status") != "PASS" or val.get("smoke") is not True:
                reasons.append(f"corrective smoke validation not PASS (status={val.get('status')})")
    return (not reasons), reasons, {"preflight": pf, "smoke_validation": val, "contract_consistent": ss["consistent"]}


def write_readiness(smoke_out: Path):
    ok, reasons, art = _preconditions(smoke_out)
    if not ok:
        raise SystemExit("REFUSED_READINESS: " + "; ".join(reasons))
    readiness = {
        "schema": "OPAL_S_G3_D3_CORRECTIVE_V1_FINAL_READINESS",
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "author_signed": False,
        "corrective_development_permitted": True,
        "authorization": "D3_CORRECTIVE_IMPLEMENTATION_RERUN_V1",
        "run_command": RUN_COMMAND, "resume_command": RESUME_COMMAND,
        "new_output_directory": "outputs/opal_s_g3_d3_development_corrective_v1",
        "must_not_overwrite_invalid_run": "outputs/opal_s_g3_d3_development",
        "frozen_reference_hashes": {k: _sha(v) for k, v in FROZEN_REFS.items()},
        "corrective_code_hashes": code_hashes(),
        "dev_config_preflight": art["preflight"],
        "corrective_smoke_validation": {"status": art["smoke_validation"]["status"],
                                        "n_checks": art["smoke_validation"].get("n_checks"),
                                        "n_failed": art["smoke_validation"].get("n_failed"),
                                        "checks": art["smoke_validation"].get("checks")},
        "means": "Corrective D3 pipeline implemented + smoke-validated (independent recompute) + tests "
                 "pass + invalid run preserved + sample-size sized to power-V3 minima within caps; the "
                 "full 5M-episode corrective development run is PERMITTED but was NOT started.",
    }
    READINESS.write_text(json.dumps(readiness, indent=2))
    return readiness


def check_gate(smoke_out=None):
    """Re-verify readiness bindings + sizing without creating any output. Return (ok, reasons)."""
    ok, reasons, _ = _preconditions(smoke_out)
    if not ok:
        return False, reasons
    if not READINESS.is_file():
        return False, ["corrective readiness missing (run --corrective-smoke-only first)"]
    r = json.loads(READINESS.read_text())
    if not r.get("corrective_development_permitted"):
        reasons.append("readiness.corrective_development_permitted is false")
    for rel, h in r.get("corrective_code_hashes", {}).items():
        if _sha(rel) != h:
            reasons.append(f"corrective code drift: {rel}")
    for name, h in r.get("frozen_reference_hashes", {}).items():
        if _sha(FROZEN_REFS[name]) != h:
            reasons.append(f"frozen reference drift: {name}")
    return (not reasons), reasons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["preconditions", "write-readiness", "check-gate", "code-hashes"])
    ap.add_argument("--smoke-output", type=Path)
    args = ap.parse_args()
    if args.mode == "code-hashes":
        print(json.dumps(code_hashes(), indent=2)); return 0
    if args.mode == "preconditions":
        ok, reasons, _ = _preconditions(args.smoke_output.resolve() if args.smoke_output else None)
        print(json.dumps({"ok": ok, "reasons": reasons}, indent=2)); return 0 if ok else 3
    if args.mode == "write-readiness":
        if not args.smoke_output:
            raise SystemExit("write-readiness requires --smoke-output")
        r = write_readiness(args.smoke_output.resolve())
        print(json.dumps({"readiness_written": str(READINESS.relative_to(ROOT)),
                          "corrective_development_permitted": r["corrective_development_permitted"]}, indent=2))
        return 0
    if args.mode == "check-gate":
        ok, reasons = check_gate(args.smoke_output.resolve() if args.smoke_output else None)
        print(json.dumps({"gate_ok": ok, "corrective_development_permitted": ok, "reasons": reasons}, indent=2))
        return 0 if ok else 3
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
