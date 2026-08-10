#!/usr/bin/env bash
# Governed HTE04 CTRP observable assignment and one-time locked evaluation.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 -m opal.hte04_ctrp.run "$@"
