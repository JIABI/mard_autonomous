#!/usr/bin/env bash
# Reproduce every figure + SI + theory constants in order. --smoke = fast wiring.
#   ./scripts/run_all.sh --smoke     # ~8-10 min, every path exercised
#   ./scripts/run_all.sh             # full paper numbers (hours; see per-fig ETAs)
#   ./scripts/run_all.sh --real      # + DANOISE download for the real N4b replay
set -euo pipefail
cd "$(dirname "$0")/.."
ARGS="$*"
echo "[run_all] fig1 conditional value";  python -m experiments.fig1_conditional_value.run $ARGS
echo "[run_all] fig2 discovery";           python -m experiments.fig2_discovery.run $ARGS
echo "[run_all] fig3 certificate";         python -m experiments.fig3_certificate.run $ARGS
echo "[run_all] fig4 dominance";           python -m experiments.fig4_dominance.run $ARGS
echo "[run_all] fig5 generality";          python -m experiments.fig5_generality.run $ARGS
echo "[run_all] si reproductions";         python -m experiments.si.run $ARGS
echo "[run_all] theory constants";         python -m scripts.theory_constants ${ARGS/--real/}
echo "[run_all] done -> paper/figures/ , paper/numbers.json"
