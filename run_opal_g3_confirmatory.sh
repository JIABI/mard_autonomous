#!/usr/bin/env bash
# Confirmatory simulation. FAIL-CLOSED: requires FROZEN protocol/power + unseen seed.
source "$(dirname "$0")/scripts/_common.sh"
CONFIG="${1:-${ROOT_DIR}/config/opal_g3.json}"
"$PY" - "$CONFIG" <<'PY'
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[1]/'src'))
from opal.governance import load_config, project_root_of, evaluate_confirmatory_gate
cfg=load_config(sys.argv[1]); root=project_root_of(sys.argv[1])
d=evaluate_confirmatory_gate(cfg, root)
print(json.dumps(d.as_dict(), indent=2))
if not d.authorized:
    print("CONFIRMATORY_BLOCKED: "+"; ".join(d.reasons)); sys.exit(3)
PY
echo "CONFIRMATORY_AUTHORIZED (would proceed) — not reached under DRAFT governance"
