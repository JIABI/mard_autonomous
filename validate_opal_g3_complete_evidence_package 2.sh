#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Validate an evidence package (raw tables, 25 summaries, figures, integrity, validation).
OUT="${1:-/tmp/opal_g3_d2_final_smoke}"
"$PY" -m opal.phase_control validate-package --output "$OUT"
