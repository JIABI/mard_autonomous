#!/usr/bin/env bash
# Outcome-blind CTRP v2 metadata/coverage audit. No evaluation mode exists.
set -euo pipefail
cd "$(dirname "$0")"
exec python3 design/hte_exact/audit_ctrp_metadata.py "$@"

