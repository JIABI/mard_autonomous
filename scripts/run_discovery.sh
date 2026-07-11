#!/usr/bin/env bash
# N1 ridge-discovery entry point (GPU-batched, two-stage admission).
#   ./scripts/run_discovery.sh {bench|adjudicate|all|<assay>|sens|report} \
#                              [--smoke] [--force] [--device auto|cpu|cuda] [--batch-pairs N]
#   controls: contrast_matching | fixed_peak_distractor | hidden_qstar_accumulation |
#             dose_limited_transient | distractor_ffmin
# Seed via DISCOVERY_SEED (default 0). Device auto-detects (cuda->cpu; MPS is
# excluded because the fp64 invariant needs double precision). Resumable:
# per-assay JSON checkpoints are skipped if present unless --force.
#
# RUN `adjudicate` (distractor physics) and `bench` (ETA) FIRST.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/discovery/logs results/discovery/figs results/discovery/adjudication

STAGE="${1:-all}"; shift || true
SEED="${DISCOVERY_SEED:-0}"
echo "[run_discovery] stage=$STAGE seed=$SEED"
# Device-aware wall-time expectations:
#   A100 (cuda, fp64, batched): bench <10s | per-assay ~1-3 min | sens ~5-10 min |
#                               all ~8-12 min total (GPU actually loaded, ~40-80% util)
#   CPU (fallback, batched)   : per-assay ~8-20 min | sens ~30-60 min | all ~1.5-2.5 h
echo "[run_discovery] A100 ETA: bench <10s | per-assay ~1-3min | sens ~5-10min | all ~8-12min"
echo "[run_discovery] CPU  ETA: per-assay ~8-20min | sens ~30-60min | all ~1.5-2.5h"

set +e
if [ "$STAGE" = "adjudicate" ]; then
    python -m scripts.discovery_adjudicate ${@+"$@"} \
        > >(tee "results/discovery/logs/${STAGE}.stdout") 2>&1
else
    python -m scripts.discovery_run "$STAGE" ${@+"$@"} \
        > >(tee "results/discovery/logs/${STAGE}.stdout") 2>&1
fi
RC=$?
set -e
if [ "$RC" -ne 0 ]; then
    echo "[run_discovery] stage=$STAGE FAILED with exit $RC" >&2; exit "$RC"
fi
