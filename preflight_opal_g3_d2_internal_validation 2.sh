#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# internal_validation preflight: requires development frozen; internal_validation config candidate; output absent.
CONFIG="${ROOT_DIR}/config/opal_g3_d2_internal_validation.json"; OUT="${1:-${ROOT_DIR}/outputs/opal_g3_d2_internal_validation}"
DEVMAN="${ROOT_DIR}/governance/OPAL_D2_DEVELOPMENT_FREEZE_MANIFEST.json"
[[ -f "$DEVMAN" ]] || { echo "REFUSED — development must be frozen first (independent manifest missing)"; exit 4; }
"$PY" -m opal.d2_integration_check --config "$CONFIG" || exit 4
[[ -e "$OUT" ]] && { echo "REFUSED — internal_validation output already exists"; exit 4; }
echo '{"status":"PASS","phase":"internal_validation","note":"author must freeze internal_validation independently before running"}'
