#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Rebuild all PDF+PNG figures from an output directory's summaries.
OUT="${1:-/tmp/opal_g3_d2_final_smoke}"; ROLE="${2:-non_evidentiary_smoke}"
"$PY" -m opal.figures_d2 --output "$OUT" --run-role "$ROLE"
