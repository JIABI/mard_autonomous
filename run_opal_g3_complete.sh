#!/usr/bin/env bash
# OPAL-G3 complete runner. Runs governance/license preflight, all tests, Phase-0
# public-data lock, and every CURRENTLY AUTHORIZED phase; STOPS before any
# unauthorized phase; reduces + validates completed data; builds figures; and emits
# a final machine-readable status report. It never skips a failed test or gate.
source "$(dirname "$0")/scripts/_common.sh"
CONFIG="${1:-${ROOT_DIR}/config/opal_g3.json}"
OUT="${2:-${ROOT_DIR}/outputs/opal_g3_complete}"
STATUS="${ROOT_DIR}/reports/OPAL_G3_COMPLETE_STATUS.json"
mkdir -p "$OUT" "${ROOT_DIR}/reports"

echo "== 1. governance + license preflight =="
"$PY" -m opal.preflight --config "$CONFIG" || { echo "GOVERNANCE_PREFLIGHT_FAILED"; exit 2; }

echo "== 2. tests (no skipping) =="
"$PY" -m unittest discover -s "${ROOT_DIR}/tests" -p 'test_opal.py'

echo "== 3. Phase-0 public-data lock =="
"$PY" -m publicdata.phase0 "${ROOT_DIR}" "${ROOT_DIR}/data/raw_external" >/dev/null

echo "== 4. authorized phase: full DEVELOPMENT cohort (development evidence, NOT confirmatory) =="
"$PY" -m opal.generate --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.reduce   --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.reduce   --config "$CONFIG" --output "$OUT" --phase development >/dev/null 2>&1 || true
"$PY" -m opal.decision_diagnostic --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.validate --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.figures  --summaries "$OUT/summaries" --figdir "${ROOT_DIR}/figures/development"

echo "== 5. STOP before unauthorized phases (external, confirmatory) =="
"$PY" - "$CONFIG" "$STATUS" "$OUT" <<'PY'
import sys, json
from pathlib import Path
cfgp, statusp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, str(Path(cfgp).resolve().parents[1]/'src'))
from opal.governance import (load_config, project_root_of, evaluate_public_data_gate,
                             evaluate_external_evaluation_gate, evaluate_confirmatory_gate, utc_now)
cfg=load_config(cfgp); root=project_root_of(cfgp)
pdg=evaluate_public_data_gate(cfg, root)
ext=evaluate_external_evaluation_gate(cfg, root)
conf=evaluate_confirmatory_gate(cfg, root)
preflight=json.loads((root/"reports"/"OPAL_PUBLIC_DATA_PREFLIGHT.json").read_text())
ov=json.loads((Path(outp)/"reports"/"validation_overview.json").read_text())
status={
  "generated_utc": utc_now(),
  "authorized_phases_run": ["development"],
  "development_integrity": ov["integrity_status"],
  "public_data_gate": pdg.as_dict(),
  "external_evaluation_gate": {"authorized": ext.authorized, "reasons": ext.reasons},
  "confirmatory_gate": {"authorized": conf.authorized, "reasons": conf.reasons},
  "phase0_machine_audit": preflight["machine_audit_status"],
  "external_evaluation_status": preflight["external_evaluation_status"],
  "blocked_phases": ["specification_locked_external", "confirmatory_simulation"],
  "evidence_produced": False,
  "note": "Full DEVELOPMENT cohort (development evidence for variance/power/feasibility estimation). NO internal-validation/external/confirmatory evidence. Those phases remain BLOCKED under DRAFT governance.",
}
Path(statusp).write_text(json.dumps(status, indent=2, sort_keys=True))
print(json.dumps({"external_authorized": ext.authorized, "confirmatory_authorized": conf.authorized,
                  "phase0": preflight["machine_audit_status"], "external": preflight["external_evaluation_status"]}, indent=2))
PY
echo "== COMPLETE. Status: ${STATUS} =="
echo "OPAL_G3_COMPLETE_DEVELOPMENT_ONLY (external + confirmatory BLOCKED; no evidence produced)"
