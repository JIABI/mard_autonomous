#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Guarded internal_validation freeze (independent manifest). Development lock does NOT authorize this.
CONFIG="${ROOT_DIR}/config/opal_g3_d2_internal_validation.json"; A=""; D=""; K=""
while [[ $# -gt 0 ]]; do case "$1" in --author) A="$2";shift 2;; --date) D="$2";shift 2;; --ack) K="$2";shift 2;; *) shift;; esac; done
[[ -f "${ROOT_DIR}/governance/OPAL_D2_DEVELOPMENT_FREEZE_MANIFEST.json" ]] || { echo "REFUSED — development not frozen"; exit 4; }
"$PY" -m opal.phase_control freeze --phase internal_validation --config "$CONFIG" \
  --manifest "${ROOT_DIR}/governance/OPAL_D2_INTERNAL_VALIDATION_FREEZE_MANIFEST.json" --root "$ROOT_DIR" --author "$A" --date "$D" --ack "$K"
