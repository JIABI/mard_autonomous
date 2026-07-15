#!/usr/bin/env bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 /path/to/output/statistics /path/to/data_corrections [run_dir]" >&2
  exit 2
fi
FROZEN_STATS="$1"
CORRECTIONS="$2"
RUN_DIR="${3:-runs/frozen_analysis_$(date -u +%Y%m%dT%H%M%SZ)}"
REFERENCE="$RUN_DIR/reference/frozen_v5_1"
mkdir -p "$RUN_DIR/statistics" "$RUN_DIR/figures" "$RUN_DIR/tables" "$RUN_DIR/reports"

"$PYTHON_BIN" analysis_code/prepare_reference.py \
  --frozen-statistics "$FROZEN_STATS" \
  --corrections "$CORRECTIONS" \
  --output "$REFERENCE"
cp "$REFERENCE"/*.csv "$RUN_DIR/statistics/"

"$PYTHON_BIN" analysis_code/build_summaries.py \
  --statistics "$RUN_DIR/statistics" \
  --config configs/paper_v5.yaml \
  --mode frozen_v5_compat \
  --output "$RUN_DIR/generated_summaries" \
  --reference "$REFERENCE" \
  --report "$RUN_DIR/reports/summary_comparison.json" \
  --promote
"$PYTHON_BIN" plot_code/revised_figures.py --statistics "$RUN_DIR/statistics" --output "$RUN_DIR/figures"
"$PYTHON_BIN" analysis_code/build_tables.py --statistics "$RUN_DIR/statistics" --output "$RUN_DIR/tables"
"$PYTHON_BIN" analysis_code/check_manuscript_numbers.py \
  --statistics "$RUN_DIR/statistics" \
  --report "$RUN_DIR/reports/manuscript_numbers.json"
echo "Completed frozen analysis reproduction: $RUN_DIR"
