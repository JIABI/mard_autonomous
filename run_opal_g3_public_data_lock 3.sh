#!/usr/bin/env bash
# Phase 0: pin repos, hash, enumerate benchmarks/tasks, snapshot facilities,
# freeze the deterministic eligible pool, run Phase-0 tests, emit PASS/BLOCKED.
source "$(dirname "$0")/scripts/_common.sh"
REPO_ROOT="${1:-${ROOT_DIR}}"
CACHE="${2:-${ROOT_DIR}/data/raw_external}"
"$PY" -m publicdata.phase0 "$REPO_ROOT" "$CACHE"
"$PY" -m unittest discover -s "${ROOT_DIR}/tests" -p 'test_opal.py' -k Phase0
echo "PHASE0_COMPLETE — see reports/OPAL_PUBLIC_DATA_PREFLIGHT.json for PASS/BLOCKED"
