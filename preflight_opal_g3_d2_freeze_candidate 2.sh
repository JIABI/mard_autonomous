#!/usr/bin/env bash
# OPAL-G3 D2 FREEZE-CANDIDATE PREFLIGHT. Read-only. Reports remaining author decisions.
# Verifies: no disconnected D2 fields; required docs/tests present; D1 immutable; no formal
# output exists; config still DRAFT_D2_FREEZE_CANDIDATE. Never freezes anything.
source "$(dirname "$0")/scripts/_common.sh"
CONFIG="${1:-${ROOT_DIR}/config/opal_g3_d2.json}"
OUT="${2:-${ROOT_DIR}/outputs/opal_g3_d2_development}"

"$PY" - "$CONFIG" "$OUT" "$ROOT_DIR" <<'PY'
import sys, json, hashlib
from pathlib import Path
cfgp, outp, root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(root/"src"))
from opal.d2_integration_check import check_config
cfg = json.loads(cfgp.read_text())
blockers, author_todo = [], []

# 1. config must remain a freeze CANDIDATE (preflight must not run post-freeze)
if cfg.get("protocol_status") != "DRAFT_D2_FREEZE_CANDIDATE":
    blockers.append(f"protocol_status={cfg.get('protocol_status')} (preflight expects DRAFT_D2_FREEZE_CANDIDATE)")

# 2. no disconnected D2 fields
ic = check_config(cfgp)
if ic["status"] != "PASS":
    blockers.append(f"dead-config-field guard FAIL: {ic}")

# 3. required documents present
required_docs = [
    "protocol/OPAL_D2_DESIGN_AMENDMENT_FREEZE_CANDIDATE.md",
    "protocol/OPAL_D2_DEVELOPMENT_COMPUTE_PLAN.md",
    "protocol/OPAL_D2_PROBE_CONTRACT.md",
    "protocol/OPAL_D2_COMMITMENT_CONTRACT.md",
    "protocol/OPAL_D2_ESTIMAND_AND_INFERENCE_PLAN.md",
    "protocol/OPAL_D2_POWER_AND_FEASIBILITY_REPORT.md",
    "governance/OPAL_D2_FREEZE_CHECKLIST.csv",
    "governance/OPAL_D2_ALLOWED_CHANGES.md",
    "governance/OPAL_D2_STOPPING_RULE.md",
    "governance/OPAL_D2_FREEZE_MANIFEST.json",
]
for d in required_docs:
    if not (root/d).is_file():
        blockers.append(f"missing required document: {d}")

# 4. tests present
if not (root/"tests"/"test_opal.py").is_file():
    blockers.append("tests/test_opal.py missing")

# 5. D1 immutability
d1man = root/"governance"/"d1_immutability"/"d1_manifest.sha256"
changed = 0
if d1man.is_file():
    for line in d1man.read_text().splitlines():
        if not line.strip(): continue
        hh, pp = line.split(None, 1); p = Path(pp)
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() != hh:
            changed += 1
    if changed: blockers.append(f"D1 immutability: {changed} file(s) changed")
else:
    author_todo.append("D1 immutability manifest not found (create at freeze if D1 is to be pinned)")

# 6. no formal D2 output already present
if outp.exists():
    blockers.append(f"formal D2 output already exists at {outp}")

# 7. author-only decisions still pending in the config
if cfg.get("d2_inference", {}).get("margin_status") != "AUTHOR_CONFIRMED":
    author_todo.append("confirm/adjust d2_inference margins (minimum_success_difference, minimum_cell_balanced_regret, "
                       "minimum_phase_boundary_shift, target_power, familywise_alpha) then set margin_status=AUTHOR_CONFIRMED")
author_todo.append("confirm banks_per_cell=16, episodes_per_bank_seed=96, seeds 0-3 label / 4-7 eval")
author_todo.append("confirm probe resource costs (repeated_tracker/temporal/substitute) — NOTE smoke shows EVOI<cost -> probes never bought")
author_todo.append("decide whether reversible/soft/strong should be economically distinct (needs idle-capacity or spot scenario)")
author_todo.append("set protocol_status=AUTHOR_FROZEN_D2 and freeze-manifest state=AUTHOR_FROZEN_D2 via freeze_opal_g3_d2.sh")

print(json.dumps({"status": "PASS" if not blockers else "FAIL",
                  "blockers": blockers, "author_decisions_remaining": author_todo,
                  "integration_check": ic["status"]}, indent=2))
sys.exit(0 if not blockers else 4)
PY
