#!/usr/bin/env bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

MODE="paper_v5_2_complete"
CONFIG="configs/paper_v5.yaml"
RUN_DIR=""
REFERENCE=""
SKIP_FIGURES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --reference) REFERENCE="$2"; shift 2 ;;
    --skip-figures) SKIP_FIGURES=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--mode frozen_v5_compat|paper_v5_2_complete] [--config FILE] [--run-dir DIR] [--reference DIR] [--skip-figures]"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$RUN_DIR" ]]; then
  RUN_DIR="runs/${MODE}_$(date -u +%Y%m%dT%H%M%SZ)"
fi

ARGS=(--config "$CONFIG" --mode "$MODE" --through r4 --run-dir "$RUN_DIR")
if [[ "$SKIP_FIGURES" -eq 1 ]]; then
  ARGS+=(--skip-figures)
fi
"$PYTHON_BIN" -m mrad.paper_v5.cli "${ARGS[@]}"

"$PYTHON_BIN" analysis_code/check_manuscript_numbers.py \
  --statistics "$RUN_DIR/statistics" \
  --report "$RUN_DIR/reports/manuscript_numbers.json" \
  --allow-versioned-differences

if [[ -n "$REFERENCE" ]]; then
  STRICT=()
  if [[ "$MODE" == "frozen_v5_compat" ]]; then
    STRICT=(--strict)
  fi
  "$PYTHON_BIN" analysis_code/reconcile.py \
    --generated "$RUN_DIR/statistics" \
    --reference "$REFERENCE" \
    --output "$RUN_DIR/reports/reconciliation.json" \
    "${STRICT[@]}"
fi

echo "Completed run: $RUN_DIR"
