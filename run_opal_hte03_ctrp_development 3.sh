#!/usr/bin/env bash
# Governed HTE03 CTRP development-only implementation.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 -m opal.hte03_ctrp.run "$@"

