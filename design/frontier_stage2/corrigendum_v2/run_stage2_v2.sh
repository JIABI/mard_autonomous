#!/usr/bin/env bash
# OPAL-FRONTIER G3-D5 Stage-2 POWER/INFERENCE CORRIGENDUM V2. Design only: no generator, no experiment.
#   --audit         write the v1 audit record + mark v1 readiness failed
#   --power         corrected cluster/max-t/CP power + sample-size re-selection
#   --freeze        frozen config v2 + freeze manifest
#   --validate-only corrected design validator
#   --all           audit -> power -> freeze -> tests -> validate -> readiness
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
cd "${HERE}"
case "${1:-}" in
  --audit)         "${PY}" freeze_stage2_v2.py --audit ;;
  --power)         "${PY}" compute_power_inference_v2.py ;;
  --freeze)        "${PY}" freeze_stage2_v2.py --write ;;
  --validate-only) "${PY}" validate_stage2_v2.py ;;
  --all)
    echo "== [1/6] audit v1 =="; "${PY}" freeze_stage2_v2.py --audit
    echo "== [2/6] corrected power + sample-size =="; "${PY}" compute_power_inference_v2.py
    echo "== [3/6] freeze v2 config =="; "${PY}" freeze_stage2_v2.py --write
    echo "== [4/6] tests =="; "${PY}" -m pytest tests/test_stage2_v2.py -q
    echo "== [5/6] validator =="; "${PY}" validate_stage2_v2.py
    echo "== [6/6] readiness =="; "${PY}" freeze_stage2_v2.py --readiness
    ;;
  *) echo "usage: $0 [--audit|--power|--freeze|--validate-only|--all]"; exit 2 ;;
esac
