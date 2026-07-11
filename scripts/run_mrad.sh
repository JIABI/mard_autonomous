#!/usr/bin/env bash
# MRAD single entry point.
#   Usage: ./scripts/run_mrad.sh {smoke|main|ablations|mismatch|report|all}
# Deterministic seeds via MRAD_SEED (default 0). Device auto-detects CUDA->CPU.
# Stages are idempotent (skip if the JSON output exists) unless --force.

set -euo pipefail
# propagate the Python exit code through `tee`
set -o pipefail

STAGE="${1:-all}"
shift || true
EXTRA=("$@")
SEED="${MRAD_SEED:-0}"
N_EP="${MRAD_N_EPISODES:-30}"
N_NOISE="${MRAD_N_NOISE:-3}"

cd "$(dirname "$0")/.."
mkdir -p results/mrad/logs results/mrad/figs

# Estimated wall-times (single A100 CPU-side; MRAD is CPU-heavy analytic physics):
#   smoke     :  ~1  min
#   main      :  ~5-10 min  (30 eps x 3 noise, ~10 arms)
#   ablations :  ~3-5  min  (3 arms)
#   mismatch  :  ~10-15 min (6 conditions x 3 arms)
#   report    :   <10 s
#   all       :  ~20-30 min total
echo "[run_mrad] stage=$STAGE seed=$SEED n_ep=$N_EP n_noise=$N_NOISE"
echo "[run_mrad] estimates: smoke ~1min | main ~5-10min | ablations ~3-5min | mismatch ~10-15min"
echo "[run_mrad] all ~20-30 min on the A100 box (CPU-bound analytic assay)."

case "$STAGE" in
  audit3)
    # Final iteration: admission-gated MRAD (conditional dominance), sequential
    # certificate, criterion-5 relative to oracle, report-label fixes.
    echo "[run_mrad] audit3 stage: admission-gated MRAD / sequential certificate / relative corr"
    set +e
    python -m scripts.mrad_audit3 "${EXTRA[@]}" > >(tee "results/mrad/logs/audit3.stdout") 2>&1
    RC=$?
    set -e
    if [ "$RC" -ne 0 ]; then echo "[run_mrad] audit3 FAILED $RC" >&2; exit "$RC"; fi
    exit 0
    ;;
  audit2)
    # Round-3 follow-ups: fair open-loop tuning, bank robustness, structure power
    # (--seeds 9 = ~810 pairs), certificate redesign (evidence-rate monitor).
    echo "[run_mrad] audit2 stage: fair tuning / bank robustness / structure power / certificate redesign"
    set +e
    python -m scripts.mrad_audit2 "${EXTRA[@]}" \
        > >(tee "results/mrad/logs/audit2.stdout") 2>&1
    RC=$?
    set -e
    if [ "$RC" -ne 0 ]; then
        echo "[run_mrad] audit2 FAILED with exit code $RC" >&2; exit "$RC"
    fi
    exit 0
    ;;
  audit)
    # Audit stage: leakage + canonical-config diff + canonical rerun + paired
    # power + certificate diagnosis + reconciliation. HALTS before rerun if
    # leakage or config drift is detected.
    echo "[run_mrad] audit stage: leakage / canonical config / canonical rerun / paired / mismatch"
    set +e
    python -m scripts.mrad_audit "${EXTRA[@]}" \
        > >(tee "results/mrad/logs/audit.stdout") 2>&1
    RC=$?
    set -e
    if [ "$RC" -ne 0 ]; then
        echo "[run_mrad] audit halted with exit code $RC (2=leakage, 3=drift)" >&2
        exit "$RC"
    fi
    exit 0
    ;;
  patch)
    # Patch-round rerun: consistency check first, then rerun EVERY stage from
    # scratch (all four patches touched every stage — random-seeding bug + eval-
    # seed alignment + learned arms + paired stats + alarm + unsafe-resolve def).
    echo "[run_mrad] patch stage: consistency check + full rerun of main/ablations/mismatch/report"
    python -m scripts.mrad_consistency || { echo "[run_mrad] consistency FAILED — STOP" >&2; exit 2; }
    rm -f results/mrad/{main,ablations,mismatch,REPORT.md}.json results/mrad/REPORT.md 2>/dev/null || true
    for s in main ablations mismatch report; do
        "$0" "$s" ${EXTRA[@]+"${EXTRA[@]}"}
    done
    exit 0
    ;;
  smoke|main|ablations|mismatch|report|all)
    LOGFILE="results/mrad/logs/${STAGE}.stdout"
    # run and capture exit code portably (pipefail can vary by shell)
    set +e
    python -m scripts.mrad_experiment --stage "$STAGE" \
        --n-episodes "$N_EP" --n-noise "$N_NOISE" --seed "$SEED" \
        --device auto ${EXTRA[@]+"${EXTRA[@]}"} \
        > >(tee "$LOGFILE") 2>&1
    RC=$?
    set -e
    if [ "$RC" -ne 0 ]; then
        echo "[run_mrad] stage=$STAGE FAILED with exit code $RC" >&2
        exit "$RC"
    fi
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    echo "Usage: $0 {smoke|main|ablations|mismatch|report|all} [--force]" >&2
    exit 2
    ;;
esac
