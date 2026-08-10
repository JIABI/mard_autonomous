#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# internal_validation runner. Fail-closed: requires INDEPENDENT internal_validation freeze (never the dev lock).
CONFIG="${ROOT_DIR}/config/opal_g3_d2_internal_validation.json"; OUT="${1:-${ROOT_DIR}/outputs/opal_g3_d2_internal_validation}"
"$PY" -m opal.phase_control gate --config "$CONFIG" --manifest "${ROOT_DIR}/governance/OPAL_D2_INTERNAL_VALIDATION_FREEZE_MANIFEST.json" \
  --expected-state AUTHOR_FROZEN_INTERNAL_VALIDATION --output "$OUT" --root "$ROOT_DIR" || { echo "REFUSED — internal_validation not author-frozen"; exit 3; }
"$PY" -m opal.generate_d2 --config "$CONFIG" --output "$OUT" --phase internal_validation
"$PY" -m opal.reduce_d2   --config "$CONFIG" --output "$OUT" --phase internal_validation
"$PY" -m opal.validate_d2 --config "$CONFIG" --output "$OUT"
"$PY" -m opal.figures_d2  --output "$OUT" --run-role internal_validation
echo "D2_INTERNAL_VALIDATION_COMPLETE"
