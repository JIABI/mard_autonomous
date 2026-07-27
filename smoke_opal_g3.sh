#!/usr/bin/env bash
# NON-EVIDENTIARY smoke: exercises the full development pipeline on a tiny cohort.
# Produces NO scientific evidence (run_role=non_evidentiary_smoke).
source "$(dirname "$0")/scripts/_common.sh"
CONFIG="${1:-${ROOT_DIR}/config/opal_g3.json}"
OUT="${2:-${ROOT_DIR}/outputs/smoke}"
"$PY" -m unittest discover -s "${ROOT_DIR}/tests" -p 'test_opal.py'
"$PY" -m opal.generate --config "$CONFIG" --output "$OUT" --smoke
"$PY" -m opal.reduce   --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.validate --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.figures  --summaries "$OUT/summaries" --figdir "${ROOT_DIR}/figures/smoke"
echo "SMOKE_COMPLETE_NON_EVIDENTIARY"
