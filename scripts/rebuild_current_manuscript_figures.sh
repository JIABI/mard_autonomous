#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
manuscript_root="$repo_root/manuscript"
cd "$manuscript_root"

python figure_code/build_data_dense_figures_1_2_6.py
python figure_code/build_data_dense_figure4.py
python figure_code/build_sa_figures_3_5_and_supp.py
python figure_code/build_supp_fig_s1_estimand_audit.py
python figure_code/build_supp_fig_s10_cell_painting_real_data.py
python figure_code/build_supp_fig_s11_ctrp_diagnostics.py
python figure_code/validate_publication_values.py
python figure_code/qa_data_dense_text_collisions.py
if [[ -f main.tex && -f supplementary.tex ]]; then
    python figure_code/qa_results_release.py
else
    printf '%s\n' 'RESULTS_RELEASE_LATEX_QA_SKIPPED_NO_SUBMISSION_TEX'
fi

printf '%s\n' 'CURRENT_MANUSCRIPT_FIGURE_RELEASE_PASS'
