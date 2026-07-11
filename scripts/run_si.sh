#!/usr/bin/env bash
# Supplementary reproductions (failure ledger, monitor OC, calibration).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m experiments.si.run "$@"
