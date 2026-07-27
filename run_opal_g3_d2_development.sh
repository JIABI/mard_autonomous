#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Development runner. Fail-closed: requires the INDEPENDENT development freeze. CPU, 1 worker.
CONFIG="${1:-${ROOT_DIR}/config/opal_g3_d2.json}"; OUT="${2:-${ROOT_DIR}/outputs/opal_g3_d2_development}"
WORKERS="${OPAL_WORKERS:-1}"; [[ "$WORKERS" != "1" ]] && { echo "REFUSED — deterministic sharding not implemented; use OPAL_WORKERS=1"; exit 3; }
"$PY" -m opal.phase_control gate --config "$CONFIG" --manifest "${ROOT_DIR}/governance/OPAL_D2_DEVELOPMENT_FREEZE_MANIFEST.json" \
  --expected-state AUTHOR_FROZEN_D2_DEVELOPMENT --output "$OUT" --root "$ROOT_DIR" || { echo "REFUSED — development not author-frozen"; exit 3; }
"$PY" -m opal.generate_d2 --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.reduce_d2   --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.validate_d2 --config "$CONFIG" --output "$OUT"
"$PY" -m opal.figures_d2  --output "$OUT" --run-role development
echo "D2_DEVELOPMENT_COMPLETE"
