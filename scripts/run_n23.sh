#!/usr/bin/env bash
# N2 (admission-estimator quality) + N3 (bank-level certificate) entry point.
#   ./scripts/run_n23.sh {anchor|n2|n3a|n3b|n3c|verdict|all} [--smoke] [--force]
# Seed via the mrad episode seeds (deterministic). Resumable: ground_truth.json,
# estimator.json, and per-stage JSONs are reused unless --force.
#
# ONE gate chain: the certified gate LCB(1-delta) >= TAU_B; N2 selects its
# (budget, delta) on the value-safety frontier. Every stage JSON embeds a config
# block; `verdict` REFUSES to render (exit 2) if any stage is a smoke run or its
# config disagrees with the registered full-run config -> re-run that stage with
# --force. This is the in-artifact stale-smoke guard.
#
# The bank GROUND-TRUTH stage dominates wall-time (oracle + open-loop over ~21
# banks x 60 eval + 120 pool episodes x 3 noise). Run `--smoke` first (<5 min).
# NOTE: to refresh n3b/n3c after a smoke run, pass --force (or delete their JSONs).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/n23/logs results/n23/figs

STAGE="${1:-all}"; shift || true
echo "[run_n23] stage=$STAGE"
# Wall-time expectations (CPU-bound; the mrad simulator is numpy, GPU idle):
#   smoke      : <5 min (3 banks, tiny seeds)
#   anchor     : ~2-5 min
#   n2 (+gt)   : ground-truth dominates; ~20 banks -> see the printed ETA
#   n3a        : reuses estimator pools (cheap once gt/estimator cached)
#   n3b        : ~5-15 min (evidence-monitor over thresholds x conditions)
#   n3c        : ~10-20 min (12 banks x oracle/OL/MRAD eval)
echo "[run_n23] NOTE: run --smoke first; the ground-truth stage prints its own ETA."

set +e
python -m scripts.n23 "$STAGE" ${@+"$@"} \
    > >(tee "results/n23/logs/${STAGE}.stdout") 2>&1
RC=$?
set -e
if [ "$RC" -ne 0 ]; then
    echo "[run_n23] stage=$STAGE FAILED with exit $RC" >&2; exit "$RC"
fi
