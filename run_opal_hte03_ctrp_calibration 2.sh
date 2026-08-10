#!/usr/bin/env bash
# Governed one-time HTE03 CTRP calibration.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 -m opal.hte03_ctrp_calibration.run_calibration "$@"
