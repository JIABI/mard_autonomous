#!/usr/bin/env bash
# Reproduce every figure + theory constants. --quick = reduced-scale (labelled,
# NOT paper-final). Full scale is the default; fig5 downloads the real dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
ARGS="$*"
echo "[run_all] fig1"; python -m experiments.fig1_conditional_value.run $ARGS
echo "[run_all] fig2"; python -m experiments.fig2_discovery.run $ARGS
echo "[run_all] fig3"; python -m experiments.fig3_certificate.run $ARGS
echo "[run_all] fig4"; python -m experiments.fig4_dominance.run $ARGS
echo "[run_all] fig5"; python -m experiments.fig5_generality.run $ARGS
echo "[run_all] theory"; python -m scripts.theory_constants $ARGS
echo "[run_all] done -> paper/figures/ , paper/numbers.json"
