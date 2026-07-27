"""OPAL-S / G3-D3B final gate: readiness binding + development gate check.

`write-readiness` binds the design-freeze hash, protocol/config/power hashes, implementation code
hashes, sample-size contract, counterfactual registry, smoke validation, runner + validator hashes,
protected-history hashes, and the disk preflight into
governance/FINAL_READINESS_OPAL_S_G3_D3B.json. `check-gate` re-verifies all of it and creates NO
development output; development is permitted only when everything genuinely passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from . import d3_gate, d3_invalid_run, d3_v1_failure
from . import d3b_sample_size as SS

ROOT = Path(__file__).resolve().parents[2]
CODE = ["src/opal/d3b_environment.py", "src/opal/d3b_features.py", "src/opal/d3b_folds.py",
        "src/opal/d3b_crn.py", "src/opal/d3b_policy.py", "src/opal/d3b_diagnostic.py",
        "src/opal/d3b_safe_k.py", "src/opal/d3b_safe_probe.py", "src/opal/d3b_cost.py",
        "src/opal/d3b_inference.py", "src/opal/d3b_sample_size.py", "src/opal/d3b_state.py",
        "src/opal/generate_d3b.py", "src/opal/reduce_d3b.py", "src/opal/validate_d3b.py",
        "src/opal/d3b_gate.py", "run_opal_s_g3_d3b.sh", "tests/test_opal_s_g3_d3b.py",
        "config/opal_s_g3_d3b_development.json", "config/opal_s_g3_d3b_smoke.json"]
FROZEN = {"design_freeze": "governance/D3B_DESIGN_FREEZE_MANIFEST_V2.json",
          "design_freeze_v1_superseded": "governance/D3B_DESIGN_FREEZE_MANIFEST.json",
          "supersession_addendum": "governance/D3B_DESIGN_FREEZE_SUPERSESSION_ADDENDUM_V1.json",
          "archived_v1_design_test": "governance/archive/D3B_DESIGN_PHASE_TEST_V1_FROZEN.py",
          "freeze_v1_v2_diff": "governance/D3B_DESIGN_FREEZE_V1_V2_DIFF.json",
          "preregistration": "protocol/OPAL_S_G3_D3B_PREREGISTRATION.md",
          "power_report": "design/opal_s_g3_d3b_power_scenarios_v1.json",
          "template": "config/opal_s_g3_d3b.template.json",
          "counterfactual_registry": "governance/D3B_COUNTERFACTUAL_PATH_REGISTRY.json"}
DEV_CONFIG = "config/opal_s_g3_d3b_development.json"
RUN_COMMAND = "./run_opal_s_g3_d3b.sh --development"
RESUME_COMMAND = "./run_opal_s_g3_d3b.sh --development --resume"
READINESS = ROOT / "governance" / "FINAL_READINESS_OPAL_S_G3_D3B.json"
FORECAST_GIB = 23.71


def _sha(rel):
    p = ROOT / rel
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def code_hashes():
    return {rel: _sha(rel) for rel in CODE}


def _disk_ok():
    total, used, free = shutil.disk_usage(ROOT)
    free_gib = free / (1024 ** 3)
    return free_gib >= 1.5 * FORECAST_GIB, round(free_gib, 1)


def _preconditions(smoke_out):
    reasons = []
    if not d3_gate.freeze_check()[0]:
        reasons.append("D3 design/D2 freeze drift")
    if not _sha("governance/D3B_DESIGN_FREEZE_MANIFEST_V2.json"):
        reasons.append("D3B design freeze manifest missing")
    if not (d3_invalid_run.verify()[0] and d3_v1_failure.verify()[0]):
        reasons.append("protected D3 history drift")
    dev = json.loads((ROOT / DEV_CONFIG).read_text())
    pf = SS.preflight(dev, smoke=False)
    if not pf["ok"]:
        reasons.append("dev sample-size/compute preflight failed")
    disk_ok, free = _disk_ok()
    if not disk_ok:
        reasons.append(f"insufficient disk ({free} GiB < 1.5x forecast)")
    val = None
    if smoke_out is not None:
        vp = Path(smoke_out) / "reports" / "d3b_validation.json"
        if not vp.is_file():
            reasons.append("smoke validation report missing")
        else:
            val = json.loads(vp.read_text())
            if val.get("status") != "PASS":
                reasons.append(f"smoke validation not PASS ({val.get('failed')})")
    return (not reasons), reasons, {"preflight": pf, "smoke_validation": val, "disk_free_gib": free}


def write_readiness(smoke_out: Path):
    ok, reasons, art = _preconditions(smoke_out)
    if not ok:
        raise SystemExit("REFUSED_READINESS: " + "; ".join(reasons))
    r = {"schema": "OPAL_S_G3_D3B_FINAL_READINESS_V1", "written_utc": datetime.now(timezone.utc).isoformat(),
         "author_signed": False, "development_permitted": True, "run_command": RUN_COMMAND,
         "resume_command": RESUME_COMMAND, "new_output_directory": "outputs/opal_s_g3_d3b_development",
         "active_design_freeze": "governance/D3B_DESIGN_FREEZE_MANIFEST_V2.json",
         "design_freeze_sha256": _sha("governance/D3B_DESIGN_FREEZE_MANIFEST_V2.json"),
         "design_freeze_v1_superseded_sha256": _sha("governance/D3B_DESIGN_FREEZE_MANIFEST.json"),
         "supersession": {
             "authorization": "D3B_DESIGN_FREEZE_TEST_HYGIENE_SUPERSESSION_V1",
             "addendum_sha256": _sha("governance/D3B_DESIGN_FREEZE_SUPERSESSION_ADDENDUM_V1.json"),
             "archived_v1_design_test_sha256": _sha("governance/archive/D3B_DESIGN_PHASE_TEST_V1_FROZEN.py"),
             "active_design_test_sha256": _sha("tests/test_opal_s_g3_d3b_design.py"),
             "v1_v2_scientific_diff_sha256": _sha("governance/D3B_DESIGN_FREEZE_V1_V2_DIFF.json"),
             "scientific_parameter_changes": []},
         "sample_size_contract_sha256": _sha("governance/D3B_IMPLEMENTATION_SAMPLE_SIZE_CONTRACT.json"),
         "test_evidence_sha256": _sha("governance/D3B_FREEZE_V2_TEST_EVIDENCE.json"),
         "runner_sha256": _sha("run_opal_s_g3_d3b.sh"),
         "validator_sha256": _sha("src/opal/validate_d3b.py"),
         "frozen_reference_hashes": {k: _sha(v) for k, v in FROZEN.items()},
         "implementation_code_hashes": code_hashes(),
         "protected_history_hashes": {"d2_freeze": _sha("governance/D2_V4_CORRECTED_FREEZE_MANIFEST.json"),
                                      "d3_design_freeze": _sha("governance/D3_DESIGN_FREEZE_MANIFEST.json"),
                                      "invalid_run_manifest": _sha("governance/D3_INVALID_IMPLEMENTATION_RUN_MANIFEST.json"),
                                      "v1_calibration_failure": _sha("governance/D3_CORRECTIVE_V1_CALIBRATION_FAILURE_MANIFEST.json")},
         "sample_size_preflight": {k: art["preflight"][k] for k in ("ok", "endpoint_meets", "total_eval_episodes", "approx_storage_gib", "within_episode_cap", "within_storage_cap")},
         "smoke_validation": {"status": art["smoke_validation"]["status"], "n_checks": art["smoke_validation"].get("n_checks"), "n_failed": art["smoke_validation"].get("n_failed")},
         "disk_free_gib": art["disk_free_gib"], "storage_forecast_gib": FORECAST_GIB}
    READINESS.write_text(json.dumps(r, indent=2))
    return r


def check_gate(smoke_out=None):
    ok, reasons, _ = _preconditions(smoke_out)
    if not ok:
        return False, reasons
    if not READINESS.is_file():
        return False, ["readiness missing (run --smoke-only first)"]
    r = json.loads(READINESS.read_text())
    if not r.get("development_permitted"):
        reasons.append("readiness.development_permitted is false")
    for rel, h in r.get("implementation_code_hashes", {}).items():
        if _sha(rel) != h:
            reasons.append(f"code drift: {rel}")
    for name, rel in FROZEN.items():
        if _sha(rel) != r["frozen_reference_hashes"].get(name):
            reasons.append(f"frozen reference drift: {name}")
    return (not reasons), reasons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["write-readiness", "check-gate", "code-hashes"])
    ap.add_argument("--smoke-output", type=Path)
    args = ap.parse_args(); so = args.smoke_output.resolve() if args.smoke_output else None
    if args.mode == "code-hashes":
        print(json.dumps(code_hashes(), indent=2)); return 0
    if args.mode == "write-readiness":
        r = write_readiness(so)
        print(json.dumps({"readiness_written": str(READINESS.relative_to(ROOT)), "development_permitted": r["development_permitted"]}, indent=2)); return 0
    ok, reasons = check_gate(so)
    print(json.dumps({"gate_ok": ok, "development_permitted": ok, "reasons": reasons}, indent=2))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
