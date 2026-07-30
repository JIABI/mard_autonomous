#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_runtime="/Users/bella/anaconda3/bin/python3"

if [[ ! -x "${python_runtime}" ]]; then
  python_runtime="$(command -v python3)"
fi

exec "${python_runtime}" \
  "${script_dir}/analysis/run_hte06_ctrp_molecular_policy_v3.py" \
  "$@"
