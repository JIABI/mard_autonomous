"""OPAL-S / G3-D3B run-state machine. Extends the verified D3 run-state states with the D3B terminal
failure states FAILED_CALIBRATION / FAILED_VALIDATION; atomic writes bound to code/config/freeze
hash; --resume never crashes on a pre-freeze failure."""
from __future__ import annotations
import os, json
from datetime import datetime, timezone
from pathlib import Path
STATES = ("INIT", "ITERATION1_IN_PROGRESS", "ITERATION1_FROZEN", "ITERATION2_IN_PROGRESS",
          "ITERATION2_FROZEN", "EVALUATION_IN_PROGRESS", "EVALUATION_COMPLETE", "REDUCTION_COMPLETE",
          "VALIDATION_COMPLETE", "FAILED_CALIBRATION", "FAILED_VALIDATION",
          # H3/H4 corrective (corrigendum v1)
          "H3_CALIBRATION_CORRECTION_IN_PROGRESS", "H3_CALIBRATION_FROZEN", "TOPUP_REGISTRY_FROZEN",
          "ITERATION2_REPLAY_COMPLETE", "EVALUATION_REPLAY_IN_PROGRESS", "EVALUATION_REPLAY_COMPLETE", "FAILED")
_RESUME_FROM = {"INIT": None, "ITERATION1_IN_PROGRESS": None, "FAILED_CALIBRATION": None,
                "FAILED_VALIDATION": None, "ITERATION1_FROZEN": "iteration2",
                "ITERATION2_IN_PROGRESS": "iteration2", "ITERATION2_FROZEN": "evaluation",
                "EVALUATION_IN_PROGRESS": "evaluation", "EVALUATION_COMPLETE": "reduction",
                "REDUCTION_COMPLETE": "reduction", "VALIDATION_COMPLETE": "done",
                "H3_CALIBRATION_CORRECTION_IN_PROGRESS": None, "H3_CALIBRATION_FROZEN": "iteration2",
                "TOPUP_REGISTRY_FROZEN": "iteration2", "ITERATION2_REPLAY_COMPLETE": "evaluation",
                "EVALUATION_REPLAY_IN_PROGRESS": "evaluation", "EVALUATION_REPLAY_COMPLETE": "reduction",
                "FAILED": None}
def _p(out): return Path(out) / "reports" / "run_state.json"
def write_state(out, state, code_freeze_hash, **extra):
    assert state in STATES, state
    p = _p(out); p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"schema": "OPAL_S_G3_D3B_RUN_STATE_V1", "state": state, "code_freeze_hash": code_freeze_hash,
           "resume_eligible": _RESUME_FROM.get(state) is not None,
           "updated_utc": datetime.now(timezone.utc).isoformat(), **extra}
    tmp = p.with_suffix(".json.tmp"); tmp.write_text(json.dumps(rec, indent=2)); os.replace(tmp, p)
    return rec
def read_state(out):
    p = _p(out); return json.loads(p.read_text()) if p.is_file() else None
def resume_decision(out, code_freeze_hash):
    rec = read_state(out)
    if rec is None: return False, None, "REFUSED_RESUME_NO_RUN_STATE"
    if rec.get("code_freeze_hash") != code_freeze_hash: return False, None, "REFUSED_RESUME_HASH_DRIFT"
    if rec.get("state") == "FAILED_CALIBRATION": return False, None, "REFUSED_RESUME_PRE_FREEZE_CALIBRATION_FAILURE"
    stage = _RESUME_FROM.get(rec.get("state"))
    if stage is None: return False, None, f"REFUSED_RESUME_INELIGIBLE_STATE:{rec.get('state')}"
    if stage == "done": return False, None, "REFUSED_RESUME_ALREADY_COMPLETE"
    return True, stage, f"RESUME_FROM:{stage}"
