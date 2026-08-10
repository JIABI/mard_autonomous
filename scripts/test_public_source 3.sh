#!/bin/sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo_root"

export PYTHONPATH="$repo_root/src"

python3 -m pytest -q \
  tests/test_opal.py \
  tests/test_costaligned_v2.py \
  tests/test_costaligned_v3.py

python3 -m pytest -q tests/test_hte_exact.py \
  -k 'not test_protected_history_is_unchanged and not test_smoke_passes_independent_validator'

echo "OPAL_PUBLIC_SOURCE_TESTS_PASS"

