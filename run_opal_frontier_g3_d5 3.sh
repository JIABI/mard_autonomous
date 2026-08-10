#!/usr/bin/env bash
# OPAL-FRONTIER G3-D5 Stage-2 v3 experiment runner.
#   --audit-only                 Step-0 contract audit + fixture/seed freeze (no data)
#   --smoke-only                 NON-EVIDENTIARY smoke: generate -> reduce -> validate (separate fixtures/seeds)
#   --validate-only <output_dir> run the 47-check validator on an output directory
#   --development --gate-check-only  verify the readiness gate; create NO development output; run NO generator
#   --development                run the formal 144-campaign / 28,800-bank study (only if the gate is READY)
#   --lock-validation --gate-check-only  verify the lock-validation gate (blocked until adjudication+model freeze)
#   --lock-validation            external shadow validation (blocked here)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
SMOKE_CFG="config/opal_frontier_g3_d5_smoke_v3.json"
DEV_CFG="config/opal_frontier_g3_d5_development_v3.json"
LOCK_CFG="config/opal_frontier_g3_d5_lock_validation_v3.json"
SMOKE_DIR="outputs/opal_frontier_g3_d5_smoke_v3"
DEV_DIR="outputs/opal_frontier_g3_d5_development_v3"

mode="${1:-}"; sub="${2:-}"
case "${mode}" in
  --audit-only)
    "${PY}" src/opal/audit_frontier_d5_contract.py
    "${PY}" src/opal/freeze_frontier_d5_fixtures.py
    ;;
  --smoke-only)
    echo "== smoke generate =="; "${PY}" src/opal/generate_frontier_d5.py "${SMOKE_CFG}"
    echo "== smoke reduce ==";   "${PY}" src/opal/reduce_frontier_d5.py "${SMOKE_DIR}"
    echo "== smoke validate =="; "${PY}" src/opal/validate_frontier_d5.py "${SMOKE_DIR}"
    ;;
  --validate-only)
    [ -z "${sub}" ] && { echo "usage: $0 --validate-only <output_dir>"; exit 2; }
    "${PY}" src/opal/validate_frontier_d5.py "${sub}"
    ;;
  --development)
    if [ "${sub}" = "--gate-check-only" ]; then
      "${PY}" src/opal/frontier_d5_gate.py --dev-gate-check
    else
      # completed development must never be re-run / overwritten / appended
      if [ -d "${DEV_DIR}" ]; then
        echo '{"status":"DEVELOPMENT_ALREADY_COMPLETED_REFUSING_TO_OVERWRITE","dir":"'"${DEV_DIR}"'"}'
        exit 3
      fi
      # formal run: hard-gated on the implementation readiness marker
      "${PY}" - <<'PYCHK'
import json, sys
sys.path.insert(0, "src")
from opal import frontier_d5_gate as G
out = G.dev_gate_check()
if not out["development_permitted"]:
    print(json.dumps({"status": "DEVELOPMENT_BLOCKED", "reason": out["conditions"]}, indent=2)); sys.exit(3)
PYCHK
      echo "== formal development generate =="; "${PY}" src/opal/generate_frontier_d5.py "${DEV_CFG}"
      echo "== formal development reduce ==";   "${PY}" src/opal/reduce_frontier_d5.py "${DEV_DIR}"
      echo "== formal development validate =="; "${PY}" src/opal/validate_frontier_d5.py "${DEV_DIR}"
    fi
    ;;
  --corrective-audit-v1)
    "${PY}" src/opal/corrective_reanalysis_v1.py --snapshot
    ;;
  --corrective-reanalysis-v1)
    "${PY}" src/opal/corrective_reanalysis_v1.py --reanalyze
    "${PY}" design/frontier_pc1_corrective_v1/analyze_pc1_fixture_level_feasibility.py
    ;;
  --validate-corrective-v1)
    "${PY}" src/opal/validate_frontier_d5_v2.py --corrective "${DEV_DIR}" outputs/opal_frontier_g3_d5_development_v3_corrective_reanalysis_v1
    ;;
  --lock-validation)
    ADJ="governance/OPAL_FRONTIER_G3_D5_DEVELOPMENT_ADJUDICATION_V3.json"
    FRZ="governance/OPAL_FRONTIER_G3_D5_LOCK_MODEL_FREEZE_V3.json"
    if [ ! -f "${ADJ}" ] || [ ! -f "${FRZ}" ]; then
      echo '{"status":"LOCK_VALIDATION_BLOCKED","reason":"missing development adjudication and/or model/config freeze"}'
      [ "${sub}" = "--gate-check-only" ] && exit 0 || exit 3
    fi
    echo "lock-validation gate present" ;;
  *)
    echo "usage: $0 [--audit-only|--smoke-only|--validate-only <dir>|--development [--gate-check-only]|--lock-validation [--gate-check-only]|--corrective-audit-v1|--corrective-reanalysis-v1|--validate-corrective-v1]"
    exit 2 ;;
esac
