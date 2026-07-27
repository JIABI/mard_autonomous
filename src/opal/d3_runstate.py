"""OPAL-S / G3-D3 corrective v2 run-state machine (fixes the v1 --resume defect).

An explicit reports/run_state.json records the pipeline stage so --resume can never read an absent
development_frozen.json and crash. Every transition is written atomically and bound to the current
code/config/freeze hash. A pre-freeze calibration failure is a terminal, resume-ineligible state that
refuses cleanly (no Python traceback).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

STATES = ("INIT", "ITERATION1_IN_PROGRESS", "ITERATION1_CALIBRATION_FAILED", "ITERATION1_FROZEN",
          "ITERATION2_IN_PROGRESS", "ITERATION2_FROZEN", "EVALUATION_IN_PROGRESS",
          "EVALUATION_COMPLETE", "REDUCTION_COMPLETE", "VALIDATION_COMPLETE")

# stage a resume may re-enter from a given persisted state (None -> resume refused)
_RESUME_FROM = {
    "INIT": None,
    "ITERATION1_IN_PROGRESS": None,           # no complete iter-1 checkpoint -> refuse (fail-safe)
    "ITERATION1_CALIBRATION_FAILED": None,    # terminal pre-freeze failure -> refuse cleanly
    "ITERATION1_FROZEN": "iteration2",
    "ITERATION2_IN_PROGRESS": "iteration2",
    "ITERATION2_FROZEN": "evaluation",
    "EVALUATION_IN_PROGRESS": "evaluation",
    "EVALUATION_COMPLETE": "reduction",
    "REDUCTION_COMPLETE": "reduction",
    "VALIDATION_COMPLETE": "done",
}


def _path(out: Path) -> Path:
    return Path(out) / "reports" / "run_state.json"


def write_state(out: Path, state: str, code_freeze_hash: str, **extra) -> dict:
    """Atomically persist the run state bound to the code/config/freeze hash."""
    assert state in STATES, f"unknown state {state}"
    p = _path(out); p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"schema": "OPAL_S_G3_D3_RUN_STATE_V1", "state": state,
           "code_freeze_hash": code_freeze_hash, "resume_eligible": _RESUME_FROM.get(state) is not None,
           "updated_utc": datetime.now(timezone.utc).isoformat(), **extra}
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=2))
    os.replace(tmp, p)   # atomic on POSIX
    return rec


def read_state(out: Path):
    p = _path(out)
    return json.loads(p.read_text()) if p.is_file() else None


def resume_decision(out: Path, code_freeze_hash: str):
    """Return (allowed, stage_or_None, message). Clean refusal for every ineligible case; never raises."""
    rec = read_state(out)
    if rec is None:
        return False, None, "REFUSED_RESUME_NO_RUN_STATE: nothing to resume"
    state = rec.get("state")
    if rec.get("code_freeze_hash") != code_freeze_hash:
        return False, None, "REFUSED_RESUME_HASH_DRIFT: code/config/freeze changed since checkpoint"
    if state == "ITERATION1_CALIBRATION_FAILED":
        return False, None, "REFUSED_RESUME_PRE_FREEZE_CALIBRATION_FAILURE"
    stage = _RESUME_FROM.get(state)
    if stage is None:
        return False, None, f"REFUSED_RESUME_INELIGIBLE_STATE:{state}"
    if stage == "done":
        return False, None, "REFUSED_RESUME_ALREADY_COMPLETE"
    return True, stage, f"RESUME_FROM:{stage}"
