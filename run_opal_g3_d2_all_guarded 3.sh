#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Orchestrate ONLY already-authorized phases; STOP at the first missing author/freeze checkpoint.
bash "${ROOT_DIR}/run_opal_g3_all_authorized.sh"
