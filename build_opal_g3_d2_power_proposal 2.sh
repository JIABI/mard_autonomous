#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Power proposal (PROPOSAL ONLY; never freezes IV/confirmatory). Fail-closed without dev output.
DEV="${1:-${ROOT_DIR}/outputs/opal_g3_d2_development}"
"$PY" -m opal.phase_control power-proposal --config "${ROOT_DIR}/config/opal_g3_d2.json" --dev-output "$DEV"
