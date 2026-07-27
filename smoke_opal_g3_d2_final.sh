#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# FINAL non-evidentiary production smoke: tests + integration guard + gen/reduce/validate/figures.
CONFIG="${1:-${ROOT_DIR}/config/opal_g3_d2.json}"
OUT="${2:-/tmp/opal_g3_d2_final_smoke}"
rm -rf "$OUT"
echo "== full test suite =="
( cd "${ROOT_DIR}/tests" && "$PY" -m unittest discover -p 'test_opal.py' 2>&1 | tail -3 )
echo "== production integration guard (source-level) =="
"$PY" -m opal.d2_integration_check --config "$CONFIG"
echo "== production smoke: generate =="
"$PY" -m opal.generate_d2 --config "$CONFIG" --output "$OUT" --smoke
echo "== reduce (25 summaries) =="
"$PY" -m opal.reduce_d2 --config "$CONFIG" --output "$OUT" --smoke
echo "== validate (chunked) =="
"$PY" -m opal.validate_d2 --config "$CONFIG" --output "$OUT" --smoke
echo "== production guard against smoke output =="
"$PY" -m opal.d2_integration_check --config "$CONFIG" --smoke-output "$OUT"
echo "== figures (PDF+PNG) =="
"$PY" -m opal.figures_d2 --output "$OUT" --run-role non_evidentiary_smoke
echo "== order-invariance (canonical vs permuted) =="
"$PY" -m opal.generate_d2 --config "$CONFIG" --output "${OUT}_perm" --smoke >/dev/null 2>&1 || true
OPAL_PERMUTE=1 "$PY" -m opal.generate_d2 --config "$CONFIG" --output "${OUT}_perm2" --smoke >/dev/null 2>&1 || true
a=$(sort "${OUT}_perm/raw/resource_cost_ledger.csv" | shasum -a 256 | cut -d' ' -f1)
b=$(sort "${OUT}_perm2/raw/resource_cost_ledger.csv" | shasum -a 256 | cut -d' ' -f1)
[ "$a" = "$b" ] && echo "ORDER-INVARIANT: cost ledger" || echo "ORDER-DEPENDENCE DETECTED"
rm -rf "${OUT}_perm" "${OUT}_perm2"
echo "== freeze-bundle mutation gate (build + verify + mutate) =="
"$PY" -c "
from opal.freeze_bundle import build_bundle, verify_bundle
import json
m=build_bundle('d2_development','$CONFIG','$ROOT_DIR')
print('bundle clean verify:', verify_bundle(m,'$ROOT_DIR')['status'])
m2=json.loads(json.dumps(m)); k=sorted(m2['protected_files'])[0]; m2['protected_files'][k]='0'*64
print('mutated verify (must be FAIL):', verify_bundle(m2,'$ROOT_DIR')['status'])
"
echo "NON_EVIDENTIARY_D2_FINAL_SMOKE_COMPLETE — no scientific support; protocol status unchanged."
