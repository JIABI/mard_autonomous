#!/usr/bin/env bash
# Outcome-blind HTE03 CTRP dataset-specific design and power freeze.
set -euo pipefail
cd "$(dirname "$0")"
exec python3 design/hte_exact/build_ctrp_design.py "$@"

