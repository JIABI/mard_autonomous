#!/usr/bin/env bash
# Specification-locked external evaluation. FAIL-CLOSED: refuses unless the
# governance gate authorizes it (frozen protocol + eligible pool + all core PASS).
source "$(dirname "$0")/scripts/_common.sh"
CONFIG="${1:-${ROOT_DIR}/config/opal_g3.json}"
"$PY" - "$CONFIG" <<'PY'
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[1]/'src'))
from opal.governance import load_config, project_root_of, evaluate_external_evaluation_gate
cfg=load_config(sys.argv[1]); root=project_root_of(sys.argv[1])
d=evaluate_external_evaluation_gate(cfg, root)
print(json.dumps(d.as_dict(), indent=2))
if not d.authorized:
    print("EXTERNAL_EVALUATION_BLOCKED: "+"; ".join(d.reasons)); sys.exit(3)
PY
echo "EXTERNAL_EVALUATION_AUTHORIZED (would proceed) — not reached under DRAFT governance"
