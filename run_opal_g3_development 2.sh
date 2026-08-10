#!/usr/bin/env bash
# Development run (planning-default cohort). Development evidence, NOT confirmatory.
source "$(dirname "$0")/scripts/_common.sh"
CONFIG="${1:-${ROOT_DIR}/config/opal_g3.json}"
OUT="${2:-${ROOT_DIR}/outputs/opal_g3_development}"
"$PY" -m opal.generate --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.reduce   --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.reduce   --config "$CONFIG" --output "$OUT" --phase development >/dev/null 2>&1 || true
"$PY" -m opal.decision_diagnostic --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.validate --config "$CONFIG" --output "$OUT" --phase development
"$PY" -m opal.figures  --summaries "$OUT/summaries" --figdir "${ROOT_DIR}/figures/development"
echo "DEVELOPMENT_COMPLETE (development evidence; not confirmatory)"
