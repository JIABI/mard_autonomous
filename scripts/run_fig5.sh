#!/usr/bin/env bash
# Reproduce fig5 end-to-end (numbers + plot). Pass --smoke for a fast wiring run.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m experiments.fig5_generality.run "$@"
