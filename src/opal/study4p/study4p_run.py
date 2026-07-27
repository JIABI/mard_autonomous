"""OPAL Study 4P runner backend. Modes: --preflight, --smoke-only, --freeze-design, --full-descriptive,
--validate-only <dir>, --full-evidence-check. No --study4a / --confirmatory / --independent-risk-validation exist.
The single full descriptive run happens once; a completion ledger persists progress. Never modifies the
manuscript and never starts Study 4A."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from opal.study4p import study4p_common as C
from opal.study4p import study4p_engine as E
from opal.study4p import study4p_validate as V

OUT = C.OUT
SMOKE_OUT = C.ROOT / "reports" / "opal_study4p_smoke_v1"
LEDGER = C.ROOT / "governance" / "OPAL_STUDY4P_COMPLETION_LEDGER_V1.json"


def _ledger_update(step, status, extra=None):
    doc = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {"schema": "OPAL_STUDY4P_COMPLETION_LEDGER_V1", **C.ROLE_COLS, "steps": []}
    doc["steps"] = [s for s in doc["steps"] if s["step"] != step]
    doc["steps"].append({"step": step, "status": status, "extra": extra or {}, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    doc["last_step"] = step
    C.write_json(LEDGER, doc)
    return doc


def preflight():
    r = E.preflight()
    _ledger_update("preflight", r["status"], {"n_eligible": r["n_eligible"]})
    if r["status"] != "PASS":
        r["fatal"] = "STUDY4P_PREFLIGHT_FAIL_FROZEN_INPUT_DRIFT"
    return r


def baseline():
    b = E.build_baseline_hashes()
    _ledger_update("baseline_hashes", "PASS", {"extracted_drift": len(b["ds03_extracted_vs_manifest_drift"])})
    return {"status": "PASS" if not b["ds03_extracted_vs_manifest_drift"] else "STUDY4P_PREFLIGHT_FAIL_FROZEN_INPUT_DRIFT"}


def smoke():
    if SMOKE_OUT.exists():
        import shutil
        shutil.rmtree(SMOKE_OUT)
    r = E.generate("smoke", SMOKE_OUT)
    val = V.validate(SMOKE_OUT)
    _ledger_update("smoke", val["status"], {"n_sessions": r["n_sessions"]})
    return {"mode": "smoke-only", "generate": r, "validator_status": val["status"], "n_failed": val["n_failed"], "failed": val["failed"]}


def freeze_design():
    d = E.design_freeze()
    _ledger_update("design_freeze", "PASS", {"eligible": len(d["eligible_datasets"]), "frozen_before_locked_evaluation": True})
    return {"mode": "freeze-design", "design_freeze": "OPAL_STUDY4P_DESIGN_FREEZE_V1.json",
            "frozen_before_locked_evaluation": True, "eligible_datasets": len(d["eligible_datasets"])}


def full_descriptive():
    pf = E.preflight()
    if pf["status"] != "PASS":
        return {"mode": "full-descriptive", "status": "STUDY4P_PREFLIGHT_FAIL_FROZEN_INPUT_DRIFT", "checks": pf["checks"]}
    freeze = C.ROOT / "governance" / "OPAL_STUDY4P_DESIGN_FREEZE_V1.json"
    if not freeze.is_file():
        return {"mode": "full-descriptive", "status": "DESIGN_NOT_FROZEN"}
    if OUT.exists() and (OUT / "reports" / "study4p_analysis_manifest.json").is_file():
        return {"mode": "full-descriptive", "status": "ALREADY_RUN_REFUSING_RERUN", "output_dir": str(OUT.relative_to(C.ROOT))}
    # single run
    gen = E.generate("full", OUT)
    E.make_figures(OUT)
    val = V.validate(OUT)
    adj = E.adjudicate(OUT)
    seal = E.write_reports_and_seal(OUT, val, adj)
    _ledger_update("full_descriptive", val["status"], {"verdict": adj["verdict"], "n_sessions": gen["n_sessions"]})
    return {"mode": "full-descriptive", "status": val["status"], "adjudication": adj["verdict"],
            "n_sessions": gen["n_sessions"], "validator_failed": val["failed"], "seal": "OPAL_STUDY4P_RESULTS_SEAL_V1.json"}


def validate_only(output_dir):
    return {"mode": "validate-only", **V.validate(output_dir)}


def full_evidence_check():
    pf = E.preflight()
    val = V.validate(OUT) if (OUT / "reports").is_dir() else {"status": "NO_RUN", "n_failed": 1, "failed": ["no_full_run"]}
    prot = V._protected_unchanged()
    freeze = (C.ROOT / "governance" / "OPAL_STUDY4P_DESIGN_FREEZE_V1.json").is_file()
    seal = (C.ROOT / "governance" / "OPAL_STUDY4P_RESULTS_SEAL_V1.json").is_file()
    fields = {"preflight": pf["status"] == "PASS", "validator": val["status"] == "STUDY4P_VALIDATION_PASS",
              "protected_history_unchanged": prot, "design_frozen": freeze, "results_sealed": seal,
              "study4a_not_started": pf["checks"].get("study4a_not_started", False)}
    return {"mode": "full-evidence-check", "fields": fields, "PASS": all(fields.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--freeze-design", action="store_true")
    ap.add_argument("--full-descriptive", action="store_true")
    ap.add_argument("--validate-only")
    ap.add_argument("--full-evidence-check", action="store_true")
    a = ap.parse_args()
    if a.preflight:
        r = preflight()
    elif a.baseline:
        r = baseline()
    elif a.smoke_only:
        r = smoke()
    elif a.freeze_design:
        r = freeze_design()
    elif a.full_descriptive:
        r = full_descriptive()
    elif a.validate_only:
        r = validate_only(a.validate_only)
    elif a.full_evidence_check:
        r = full_evidence_check()
    else:
        ap.error("no mode")
    print(json.dumps(r, indent=2, default=str))
    fail = (r.get("status", "").startswith("STUDY4P_PREFLIGHT_FAIL") or r.get("status") in ("STUDY4P_VALIDATION_FAILED", "DESIGN_NOT_FROZEN")
            or r.get("PASS") is False or r.get("validator_status") == "STUDY4P_VALIDATION_FAILED"
            or (r.get("mode") == "validate-only" and r.get("status") != "STUDY4P_VALIDATION_PASS"))
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
