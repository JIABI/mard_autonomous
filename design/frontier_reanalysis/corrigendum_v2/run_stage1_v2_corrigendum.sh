#!/usr/bin/env bash
# Stage-1 v2 Baseline-Cost-Estimand Reconciliation Corrigendum — read-only reanalysis of frozen D2-v4.
#   --freeze-check    verify (write if absent) the v2 plan/config/source freeze
#   --audit-only      baseline-identity + cost + model-dependency audit (no lambda-specific frontier)
#   --reanalyze       E1/E2/E3 reanalysis + full-lambda executed replay (only if audit PASSED)
#   --validate-only   validate existing v2 outputs
#   --all             freeze-check -> audit -> reanalyze -> validate -> tests
# Never runs any generator / new experiment; never mutates v1, frozen D2, or any D1..D4 artifact.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
PY="${PYTHON:-python3}"
cd "${HERE}"

AUDIT="${ROOT}/outputs/d2_v4_selector_frontier_stage1_v2_corrected/reports/baseline_identity_audit.json"

freeze_check() {
  if [[ -f "${HERE}/V2_PLAN_FREEZE_MANIFEST.json" ]]; then "${PY}" freeze_v2.py --verify
  else "${PY}" freeze_v2.py --write; fi
}
audit_only()  { "${PY}" audit_baseline_cost_estimand.py; }
audit_passed() {
  [[ -f "${AUDIT}" ]] && \
    "${PY}" -c "import json,sys;sys.exit(0 if json.load(open('${AUDIT}'))['status']=='STAGE1_V2_BASELINE_IDENTITY_AUDIT_PASS' else 1)"
}
reanalyze() {
  if ! audit_passed; then
    echo "REFUSED: baseline-identity audit did not PASS; run --audit-only first (no reanalysis)."
    echo "STAGE1_V2_BASELINE_COST_ESTIMAND_CORRIGENDUM_FAILED"; exit 3
  fi
  "${PY}" reanalyze_v2.py
}
validate_only() { "${PY}" validate_stage1_v2.py; }
run_tests() { "${PY}" -m pytest tests/test_stage1_v2.py -q; }

MODE="${1:-}"
case "${MODE}" in
  --freeze-check) freeze_check ;;
  --audit-only)   freeze_check >/dev/null; audit_only ;;
  --reanalyze)    reanalyze ;;
  --validate-only) validate_only ;;
  --all)
    echo "== [1/5] freeze-check =="; freeze_check
    echo "== [2/5] baseline-identity audit =="; audit_only
    echo "== [3/5] reanalysis (E1/E2/E3 + full-lambda replay) =="; reanalyze
    echo "== [4/5] validation =="; validate_only
    echo "== [5/5] tests =="; run_tests
    echo "STAGE1_V2_ALL_STEPS_COMPLETE"
    ;;
  *) echo "usage: $0 [--freeze-check|--audit-only|--reanalyze|--validate-only|--all]"; exit 2 ;;
esac
