#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Builds the claim-survival report (development vs IV). Freezes nothing.
DEV="${1:-${ROOT_DIR}/outputs/opal_g3_d2_development}"; IV="${2:-${ROOT_DIR}/outputs/opal_g3_d2_internal_validation}"
"$PY" -m opal.phase_control claim-survival --dev-output "$DEV" --iv-output "$IV"
echo "CLAIM_SURVIVAL_ONLY — author must review and freeze confirmatory before running."
