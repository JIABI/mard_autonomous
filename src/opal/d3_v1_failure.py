"""OPAL-S / G3-D3: preserve + hash the corrective-v1 CALIBRATION-FAILED partial output.

The corrective-v1 `--development` run fail-closed at diagnostic calibration (976 calibration cells,
all Ghat_X = 0 from the v1 observable-feature POOLING defect) BEFORE freezing any development
artifact. It is preserved byte-for-byte (never deleted, overwritten, or resumed) and hashed into an
append-only manifest recording that no scientific/held-out evaluation ever started.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V1_DIR = ROOT / "outputs" / "opal_s_g3_d3_development_corrective_v1"
MANIFEST = ROOT / "governance" / "D3_CORRECTIVE_V1_CALIBRATION_FAILURE_MANIFEST.json"


def _hash_tree(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                             "size": p.stat().st_size}
    return out


def _calibration_facts():
    p = V1_DIR / "raw" / "diagnostic_calibration_ledger.csv"
    if not p.is_file():
        return {"calibration_ledger_present": False}
    rows = list(csv.DictReader(open(p)))
    allzero = all(float(r.get("ghat_x", 0) or 0) == 0.0 and float(r.get("gx_lcb", 0) or 0) == 0.0
                  and float(r.get("gx_ucb", 0) or 0) == 0.0 for r in rows)
    return {"calibration_ledger_present": True, "n_calibration_cells": len(rows),
            "all_ghat_x_gx_lcb_gx_ucb_zero": allzero}


def build_manifest() -> dict:
    if not V1_DIR.is_dir():
        raise SystemExit(f"REFUSED: corrective-v1 partial dir not found at {V1_DIR}")
    files = _hash_tree(V1_DIR)
    rep = V1_DIR / "reports"
    return {
        "schema": "D3_CORRECTIVE_V1_CALIBRATION_FAILURE_MANIFEST_V1",
        "append_only": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "preserved_directory": str(V1_DIR.relative_to(ROOT)),
        "preserved_file_count": len(files),
        "run_status": "D3_CORRECTIVE_V1_CALIBRATION_FAIL_CLOSED",
        "scientific_evaluation_started": False,
        "heldout_evaluation_started": False,
        "development_frozen_created": (rep / "development_frozen.json").is_file(),
        "iteration2_manifest_created": (rep / "iteration2_manifest.json").is_file(),
        "shard_checkpoint_created": (rep / "shard_checkpoint.json").is_file(),
        "resume_eligible": False,
        "scientific_evidence_eligible": False,
        "calibration_facts": _calibration_facts(),
        "failure_cause": ("v1 observable-feature contract pooled all AXIS-T levels: feature_key used "
                          "(survey_vote, freq_bucket) WITHOUT signal_context, so T_LATE/T_PARTIAL/T_EARLY "
                          "banks trained one pooled model that never routed -> every calibration cell "
                          "Ghat_X = 0 -> D3_DIAGNOSTIC_CALIBRATION_NOT_FEASIBLE before any freeze"),
        "observed_events": [
            "976 diagnostic calibration cells; all ghat_x / gx_lcb / gx_ucb = 0",
            "reports/development_frozen.json absent (no iteration-1 freeze)",
            "reports/iteration2_manifest.json absent",
            "reports/shard_checkpoint.json absent",
            "held-out evaluation never started",
            "user-issued --resume raised FileNotFoundError reading the absent development_frozen.json "
            "(v1 resume state machine defect; fixed in v2 run_state machine)",
            "v1 partial output is NOT completed D3 evidence and counts for nothing scientific",
        ],
        "must_not_be_deleted_renamed_overwritten_or_resumed": True,
        "superseded_by": "corrective_v2 (config/opal_s_g3_d3_corrective_v2.json)",
        "per_file_sha256": files,
    }


def preserve() -> dict:
    new = build_manifest()
    if MANIFEST.is_file():
        prev = json.loads(MANIFEST.read_text())
        if prev.get("per_file_sha256") != new["per_file_sha256"]:
            raise SystemExit("REFUSED: corrective-v1 partial bytes changed since the manifest was written")
        return prev
    MANIFEST.write_text(json.dumps(new, indent=2))
    return new


def verify():
    if not MANIFEST.is_file():
        return False, ["v1 failure manifest missing"]
    recorded = json.loads(MANIFEST.read_text()).get("per_file_sha256", {})
    cur = _hash_tree(V1_DIR) if V1_DIR.is_dir() else {}
    drift = [rel for rel, m in recorded.items() if cur.get(rel, {}).get("sha256") != m["sha256"]]
    return (not drift), drift


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["preserve", "verify"])
    a = ap.parse_args()
    if a.mode == "preserve":
        m = preserve()
        print(json.dumps({"manifest": str(MANIFEST.relative_to(ROOT)), "file_count": m["preserved_file_count"],
                          "run_status": m["run_status"], "resume_eligible": m["resume_eligible"]}, indent=2))
        return 0
    ok, drift = verify(); print(json.dumps({"v1_partial_intact": ok, "drift": drift}, indent=2))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
