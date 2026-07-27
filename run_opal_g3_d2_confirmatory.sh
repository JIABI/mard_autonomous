#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# confirmatory runner. Fail-closed: requires INDEPENDENT confirmatory freeze (never the dev lock).
CONFIG="${ROOT_DIR}/config/opal_g3_d2_confirmatory.json"; OUT="${1:-${ROOT_DIR}/outputs/opal_g3_d2_confirmatory}"
"$PY" -m opal.phase_control gate --config "$CONFIG" --manifest "${ROOT_DIR}/governance/OPAL_D2_CONFIRMATORY_FREEZE_MANIFEST.json" \
  --expected-state AUTHOR_FROZEN_CONFIRMATORY --output "$OUT" --root "$ROOT_DIR" || { echo "REFUSED — confirmatory not author-frozen"; exit 3; }
"$PY" -m opal.generate_d2 --config "$CONFIG" --output "$OUT" --phase confirmatory
"$PY" -m opal.reduce_d2   --config "$CONFIG" --output "$OUT" --phase confirmatory
"$PY" -m opal.validate_d2 --config "$CONFIG" --output "$OUT"
"$PY" -m opal.figures_d2  --output "$OUT" --run-role confirmatory
echo "D2_CONFIRMATORY_COMPLETE"
