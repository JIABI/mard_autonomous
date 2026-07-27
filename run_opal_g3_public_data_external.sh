#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# External evaluation. Fail-closed until provenance/licence/schema/support pass.
CONFIG="${1:-${ROOT_DIR}/config/opal_g3_d2.json}"
"$PY" - "$CONFIG" "$ROOT_DIR" <<'PY'
import sys, json
from pathlib import Path
cfg=json.loads(Path(sys.argv[1]).read_text())
if not cfg["governance"].get("external_evaluation_authorized"):
    print(json.dumps({"status":"REFUSED_FAIL_CLOSED","reason":"external_evaluation_authorized=false; no eligible provenance/licence/support-passing task"}))
    sys.exit(3)
print("EXTERNAL_AUTHORIZED")
PY
