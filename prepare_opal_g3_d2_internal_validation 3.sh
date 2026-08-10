#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Reads formal DEVELOPMENT variance and builds the IV/confirmatory power proposal. Freezes nothing.
DEV="${1:-${ROOT_DIR}/outputs/opal_g3_d2_development}"
"$PY" -m opal.phase_control power-proposal --config "${ROOT_DIR}/config/opal_g3_d2.json" --dev-output "$DEV"
echo "PROPOSAL_ONLY — author must review and freeze IV before running (no config was modified)."
