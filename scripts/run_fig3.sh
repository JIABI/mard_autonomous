#!/usr/bin/env bash
# Reproduce fig3 end-to-end (numbers + plot). Pass --smoke for a fast wiring run.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m experiments.fig3_certificate.run "$@"
