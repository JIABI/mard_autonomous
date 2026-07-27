#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Guarded development freeze (independent manifest). Requires author/date/ack; never self-approves.
CONFIG="${ROOT_DIR}/config/opal_g3_d2.json"; A=""; D=""; K=""
while [[ $# -gt 0 ]]; do case "$1" in --author) A="$2";shift 2;; --date) D="$2";shift 2;; --ack) K="$2";shift 2;; --config) CONFIG="$2";shift 2;; *) shift;; esac; done
bash "${ROOT_DIR}/preflight_opal_g3_d2_development.sh" "$CONFIG" >/tmp/dev_pf.json 2>&1 || { cat /tmp/dev_pf.json; echo "REFUSED — preflight failed"; exit 4; }
"$PY" -m opal.phase_control freeze --phase d2_development --config "$CONFIG" \
  --manifest "${ROOT_DIR}/governance/OPAL_D2_DEVELOPMENT_FREEZE_MANIFEST.json" --root "$ROOT_DIR" --author "$A" --date "$D" --ack "$K"
