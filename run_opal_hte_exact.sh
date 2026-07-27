#!/usr/bin/env bash
# Offline exact-counterfactual HTE evaluation. Formal evaluation remains
# fail-closed until a dataset-specific design freeze is provided.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="src:${PYTHONPATH:-}"
exec python3 -m opal.hte_exact.run "$@"

