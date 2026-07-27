#!/usr/bin/env bash
# OPAL-FRONTIER G3-D5 Stage-2 V3: Independent Outer Monte Carlo & Fixture-Split Power Corrigendum.
# Design + power only: NO experiment generator/reducer, NO development/lock/confirmatory run.
#   --audit-v2       write the v2 outer-MC audit (supersede; v2 readiness untouched)
#   --build-fixtures pre-freeze axis grid, oracle-only classification, pool feasibility
#   --power-screen   coarse screen of the candidate design grid (report 06)
#   --power-certify  full independent outer MC + CP certification + cost-based sample size
#   --validate-only  run the 40-check design validator
#   --freeze         write v3 config + freeze manifest + readiness
#   --all            audit -> fixtures -> certify -> config -> validate -> tests -> freeze/readiness
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
cd "${HERE}"
case "${1:-}" in
  --audit-v2)       "${PY}" freeze_stage2_v3.py --audit ;;
  --build-fixtures) "${PY}" build_expanded_fixture_grid.py ;;
  --power-screen)   STAGE2_V3_SCREEN_ONLY=1 "${PY}" compute_outer_study_power_v3.py ;;
  --power-certify)  "${PY}" compute_outer_study_power_v3.py ;;
  --validate-only)  "${PY}" validate_stage2_v3.py ;;
  --freeze)         "${PY}" freeze_stage2_v3.py --config && "${PY}" freeze_stage2_v3.py --freeze && "${PY}" freeze_stage2_v3.py --readiness ;;
  --all)
    echo "== [1/9] v2 outer-MC audit =="            ; "${PY}" freeze_stage2_v3.py --audit
    echo "== [2/9] expanded fixture grid (pre-freeze + oracle classification + feasibility) ==" ; "${PY}" build_expanded_fixture_grid.py
    echo "== [3/9] independent outer MC certification + sample-size search ==" ; "${PY}" compute_outer_study_power_v3.py
    echo "== [4/9] frozen v3 config =="              ; "${PY}" freeze_stage2_v3.py --config
    echo "== [5/9] design validator (40 checks) =="  ; "${PY}" validate_stage2_v3.py
    echo "== [6/9] tests (new v3) =="                ; "${PY}" -m pytest tests/test_stage2_v3.py -q
    echo "== [7/9] freeze manifest =="               ; "${PY}" freeze_stage2_v3.py --freeze
    echo "== [8/9] readiness =="                     ; "${PY}" freeze_stage2_v3.py --readiness
    echo "== [9/9] done =="                          ; "${PY}" -c "import json,stage2_v3_common as C;print(json.load(open(C.READINESS_V3))['status'])"
    ;;
  *) echo "usage: $0 [--audit-v2|--build-fixtures|--power-screen|--power-certify|--validate-only|--freeze|--all]"; exit 2 ;;
esac
