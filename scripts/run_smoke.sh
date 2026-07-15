#!/usr/bin/env bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
RUN_DIR="${RUN_DIR:-runs/smoke_$(date -u +%Y%m%dT%H%M%SZ)}"
exec "$PYTHON_BIN" -m mrad.paper_v5.cli \
  --config configs/paper_v5.yaml \
  --mode paper_v5_2_complete \
  --through r4 \
  --run-dir "$RUN_DIR" \
  --smoke \
  "$@"
