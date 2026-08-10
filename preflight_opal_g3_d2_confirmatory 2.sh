#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# confirmatory preflight: requires development frozen; confirmatory config candidate; output absent.
CONFIG="${ROOT_DIR}/config/opal_g3_d2_confirmatory.json"; OUT="${1:-${ROOT_DIR}/outputs/opal_g3_d2_confirmatory}"
DEVMAN="${ROOT_DIR}/governance/OPAL_D2_DEVELOPMENT_FREEZE_MANIFEST.json"
[[ -f "$DEVMAN" ]] || { echo "REFUSED — development must be frozen first (independent manifest missing)"; exit 4; }
"$PY" -m opal.d2_integration_check --config "$CONFIG" || exit 4
[[ -e "$OUT" ]] && { echo "REFUSED — confirmatory output already exists"; exit 4; }
echo '{"status":"PASS","phase":"confirmatory","note":"author must freeze confirmatory independently before running"}'
