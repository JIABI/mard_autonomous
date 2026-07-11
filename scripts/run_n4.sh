#!/usr/bin/env bash
# N4 — generality (2nd assay, N4a) + real-data replay (N4b) entry point.
#   ./scripts/run_n4.sh {fcheck|discovery|admission|mrad|report|all} [--smoke]
#   N4b DANOISE (one command):
#   ./scripts/run_n4.sh real-all            # download->preprocess->validate->admit->replay->n4b-report
#   sub-stages: real-download|real-preprocess|real-validate|real-admit|real-replay|n4b-report
# Seeded/deterministic. Every stage JSON embeds a config block; reports record
# file timestamps. Stages are idempotent/resumable; pass --force to redo.
#
# N4a is a NEW assay (XRD moving Bragg peak); the discovery library is UNCHANGED.
# N4b downloads the DANOISE operando XAS dataset (Zenodo 10.5281/zenodo.14922524,
# CC-BY 4.0, md5-verified) and runs the full real-data experiment end-to-end. If NO
# series clears the validation gate it emits an honest NOT_QUALIFIED and stops.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/n4/logs results/n4/figs data/real/danoise/processed

STAGE="${1:-all}"; shift || true
echo "[run_n4] stage=$STAGE"
# Wall-time (CPU-bound; data is 6.8 MB):
#   real-download    : seconds (6.8 MB, md5-verified, idempotent)
#   real-preprocess  : ~1-3 min (parse + XANES normalize + E0 bootstrap per frame)
#   real-validate    : <1 min
#   real-admit/replay: <2 min
#   real-all         : ~5 min total
#   N4a all          : ~20-40 min (episode banks)
echo "[run_n4] N4b: ./scripts/run_n4.sh real-all  (~5 min). Run --smoke first (<3 min)."

set +e
python -m scripts.n4 "$STAGE" ${@+"$@"} \
    > >(tee "results/n4/logs/${STAGE}.stdout") 2>&1
RC=$?
set -e
if [ "$RC" -ne 0 ]; then
    echo "[run_n4] stage=$STAGE FAILED with exit $RC" >&2; exit "$RC"
fi
