#!/usr/bin/env bash
# Stage-1 D2-v4 selector-aggressiveness risk-return frontier — read-only exploratory reanalysis.
#   --freeze-check    verify (write if absent) the plan/config/source freeze manifest only
#   --audit-only      run the 7-class input audit; NO lambda-specific value computed
#   --scan            run the frontier scan (only if the audit PASSED)
#   --validate-only   validate existing Stage-1 outputs
#   --all             freeze-check -> audit -> scan -> validation -> tests
# Never runs generate_d2/D3/D3B/S2/D4; never mutates the frozen source; fails closed without audit PASS.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
PY="${PYTHON:-python3}"
cd "${HERE}"

AUDIT_REPORT="${ROOT}/outputs/d2_v4_selector_frontier_stage1_v1/reports/frontier_input_audit.json"

freeze_check() {
  if [[ -f "${HERE}/STAGE1_PLAN_FREEZE_MANIFEST.json" ]]; then
    "${PY}" freeze_stage1.py --verify
  else
    "${PY}" freeze_stage1.py --write
  fi
}

audit_only() {
  "${PY}" audit_frontier_inputs.py
}

audit_passed() {
  [[ -f "${AUDIT_REPORT}" ]] && \
    "${PY}" -c "import json,sys;sys.exit(0 if json.load(open('${AUDIT_REPORT}'))['status']=='STAGE1_FRONTIER_INPUT_AUDIT_PASS' else 1)"
}

scan() {
  if ! audit_passed; then
    echo "REFUSED: input audit did not PASS; run --audit-only first (no scan outputs produced)."
    echo "STAGE1_FRONTIER_INPUT_AUDIT_FAILED"
    exit 3
  fi
  "${PY}" run_frontier_scan.py
}

validate_only() {
  "${PY}" validate_frontier_stage1.py
}

run_tests() {
  "${PY}" -m pytest tests/test_frontier_stage1.py -q
}

MODE="${1:-}"
case "${MODE}" in
  --freeze-check) freeze_check ;;
  --audit-only)   freeze_check >/dev/null; audit_only ;;
  --scan)         scan ;;
  --validate-only) validate_only ;;
  --all)
    echo "== [1/5] freeze-check =="; freeze_check
    echo "== [2/5] input audit =="; audit_only
    echo "== [3/5] frontier scan =="; scan
    echo "== [4/5] validation =="; validate_only
    echo "== [5/5] tests =="; run_tests
    echo "STAGE1_ALL_STEPS_COMPLETE"
    ;;
  *)
    echo "usage: $0 [--freeze-check|--audit-only|--scan|--validate-only|--all]"; exit 2 ;;
esac
