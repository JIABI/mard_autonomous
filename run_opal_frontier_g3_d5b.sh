#!/usr/bin/env bash
# OPAL-FRONTIER G3-D5B — finite-grid independent corrective validation runner.
#   --design-power                enumerate pool + freeze model bundle + two-stage power design + validate + freeze
#   --smoke-only                  NON-EVIDENTIARY smoke (only if the design is feasible)
#   --independent-validation --gate-check-only   check the independent-validation gate
#   --independent-validation      run exactly ONE independent validation (only if feasible; refuses overwrite)
#   --validate-only <output>      validate an output directory
# Design-stage fail-closed: when the design is NOT feasible, every downstream mode is blocked.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/design/frontier_d5b:${PYTHONPATH:-}"
READINESS="governance/OPAL_FRONTIER_G3_D5B_DESIGN_READINESS.json"
OUT="outputs/opal_frontier_g3_d5b_independent_validation"

_permitted() {
  "${PY}" - "$@" <<'PYCHK'
import json, sys
p = "governance/OPAL_FRONTIER_G3_D5B_DESIGN_READINESS.json"
try:
    r = json.load(open(p))
except Exception:
    print("false"); sys.exit(0)
print("true" if r.get("independent_validation_permitted") is True else "false")
PYCHK
}

mode="${1:-}"; sub="${2:-}"
case "${mode}" in
  --design-power)
    echo "== enumerate unused pool + model freeze ==";  "${PY}" design/frontier_d5b/enumerate_unused_fixture_pool.py
    echo "== two-stage power design ==";                "${PY}" design/frontier_d5b/compute_d5b_power.py || true
    echo "== validate design ==";                       "${PY}" design/frontier_d5b/validate_d5b_design.py
    echo "== freeze design + adjudication ==";          "${PY}" design/frontier_d5b/freeze_d5b_design.py
    ;;
  --smoke-only)
    if [ "$(_permitted)" != "true" ]; then
      echo '{"status":"D5B_SMOKE_BLOCKED_DESIGN_NOT_FEASIBLE"}'; exit 3
    fi
    echo "smoke would run here (design feasible)"
    ;;
  --independent-validation)
    if [ "$(_permitted)" != "true" ]; then
      echo '{"status":"D5B_INDEPENDENT_VALIDATION_BLOCKED_DESIGN_NOT_FEASIBLE","independent_validation_permitted":false}'
      [ "${sub}" = "--gate-check-only" ] && exit 0 || exit 3
    fi
    if [ -d "${OUT}" ]; then
      echo '{"status":"D5B_INDEPENDENT_VALIDATION_ALREADY_EXISTS_REFUSING_TO_OVERWRITE"}'; exit 3
    fi
    if [ "${sub}" = "--gate-check-only" ]; then
      echo '{"gate_check":"PASS","independent_validation_permitted":true,"output_created":false}'; exit 0
    fi
    echo "one independent validation would run here (design feasible)"
    ;;
  --validate-only)
    [ -z "${sub}" ] && { echo "usage: $0 --validate-only <output_dir>"; exit 2; }
    echo "validate ${sub}" ;;
  *)
    echo "usage: $0 [--design-power|--smoke-only|--independent-validation [--gate-check-only]|--validate-only <dir>]"
    exit 2 ;;
esac
