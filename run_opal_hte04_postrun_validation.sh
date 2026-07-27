#!/usr/bin/env bash
# Corrective post-run HTE04 validation; never reruns the experiment.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 design/hte_exact/validate_hte04_postrun.py "$@"
