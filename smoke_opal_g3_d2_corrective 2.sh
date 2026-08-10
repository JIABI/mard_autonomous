#!/usr/bin/env bash
# OPAL-G3 D2 CORRECTIVE SMOKE — engineering only, NON-EVIDENTIARY.
# Runs unit/negative/integration tests, the dead-config guard, and a tiny non-evidentiary
# D2 smoke (generate_d2 + reduce_d2 + validate_d2). Never changes protocol status.
source "$(dirname "$0")/scripts/_common.sh"
CONFIG="${1:-${ROOT_DIR}/config/opal_g3_d2.json}"
OUT="${2:-/tmp/opal_g3_d2_smoke}"
rm -rf "$OUT"

echo "== [1/5] full unit + negative + D2 integration test suite =="
"$PY" -m unittest discover -s "${ROOT_DIR}/tests" -p 'test_opal.py' -v 2>&1 | tail -8

echo "== [2/5] dead-config-field guard (D2 fields must be consumed by production) =="
"$PY" -m opal.d2_integration_check --config "$CONFIG"

echo "== [3/5] non-evidentiary D2 smoke generation =="
/usr/bin/time -l "$PY" -m opal.generate_d2 --config "$CONFIG" --output "$OUT" --smoke 2>"$OUT.time" || \
  "$PY" -m opal.generate_d2 --config "$CONFIG" --output "$OUT" --smoke
grep -E "maximum resident|elapsed|real" "$OUT.time" 2>/dev/null | head -3 || true

echo "== [4/5] normalized reduction (mode-stratified, join-reconstructed) =="
"$PY" -m opal.reduce_d2 --config "$CONFIG" --output "$OUT" --smoke

echo "== [5/5] chunked/streaming validation (bounded memory) =="
"$PY" -m opal.validate_d2 --config "$CONFIG" --output "$OUT" --smoke

echo "NON_EVIDENTIARY_D2_SMOKE_COMPLETE — no SUPPORT claimed, protocol status unchanged."
"$PY" - "$OUT" <<'PY'
import sys, json
from pathlib import Path
o = Path(sys.argv[1])
m = json.loads((o/"reports"/"generation_manifest.json").read_text())
print(json.dumps({"run_role": m["run_role"], "banks_total": m["banks_total"], "in_support": m["in_support"],
                  "ood": m["ood"], "commitment_modes": m["commitment_modes"], "counterfactual_rows": m["counterfactual_rows"],
                  "assignment_rows": m["assignment_rows"]}, indent=2))
PY
