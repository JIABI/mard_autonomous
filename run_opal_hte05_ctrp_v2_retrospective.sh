#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_runtime="${PYTHON:-$(command -v python3)}"

exec "${python_runtime}" \
  "${script_dir}/analysis/run_hte05_ctrp_v2_retrospective.py" \
  "$@"
