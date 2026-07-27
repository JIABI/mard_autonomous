#!/usr/bin/env bash
# OPAL-FRONTIER G3-D5 Stage-2 DESIGN + POWER + PREREGISTRATION FREEZE. Design only: never runs a
# generator or a new experiment; never mutates Stage-1/D2/S2/D4.
#   --planning-input-audit   audit the Stage-1 v2 / D2 planning inputs (report 01)
#   --build-truth-regimes     candidate grid -> oracle classify -> hash-select fixtures (fail-closed)
#   --power                   diagnostic OC + frontier/safety/probe/H* power + sample-size selection
#   --validate-only           run the design validator on existing frozen artifacts
#   --freeze                  fill frozen config + governance + readiness
#   --all                     full sequence
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
PY="${PYTHON:-python3}"
cd "${HERE}"

build_regimes() { "${PY}" build_truth_regimes.py; }
power() {
  "${PY}" compute_frontier_power.py
  "${PY}" compute_diagnostic_oc.py
  "${PY}" compute_safe_selector_bounds.py
  "${PY}" compute_probe_exploration_power.py
  "${PY}" compute_adoption_boundary_precision.py
}
planning_audit() { "${PY}" freeze_frontier_stage2.py --write >/dev/null; echo "planning inputs bound in freeze/reports"; }
fill_freeze() { "${PY}" freeze_frontier_stage2.py --write; }
validate() { "${PY}" validate_frontier_stage2_design.py; }
tests() { "${PY}" -m pytest tests/test_frontier_stage2.py -q; }
readiness() { "${PY}" freeze_frontier_stage2.py --readiness; }

MODE="${1:-}"
case "${MODE}" in
  --planning-input-audit) planning_audit ;;
  --build-truth-regimes)  build_regimes ;;
  --power)                power ;;
  --validate-only)        validate ;;
  --freeze)               fill_freeze ;;
  --all)
    echo "== [1/10] planning input audit =="
    echo "== [2/10] build truth regimes =="; build_regimes
    echo "== [3/10] diagnostic OC + [4/10] frontier/safety/probe/H* power =="; power
    echo "== [5/10] fill frozen config + reports =="; fill_freeze
    echo "== [6/10] protocol consistency (frozen config has no placeholder) =="
    "${PY}" -c "import json,sys; c=json.load(open('${ROOT}/config/opal_frontier_g3_d5_frozen.json')); s=json.dumps(c); sys.exit(0 if not any(t in s for t in ('AUTHOR_PENDING','TODO','TBD','<placeholder>')) else 1)"
    echo "== [7/10] tests =="; tests
    echo "== [8/10] design validator =="; validate
    echo "== [9/10] readiness hash binding =="; readiness
    echo "== [10/10] done =="
    ;;
  *) echo "usage: $0 [--planning-input-audit|--build-truth-regimes|--power|--validate-only|--freeze|--all]"; exit 2 ;;
esac
