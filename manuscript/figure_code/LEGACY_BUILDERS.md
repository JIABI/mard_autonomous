# Figure builder status

The authoritative six-figure build route is:

1. `build_data_dense_figures_1_2_6.py` (Main Figs. 1, 2, 5 and 6)
2. `build_data_dense_figure4.py` (Main Fig. 4)
3. `build_sa_figures_3_5_and_supp.py` (Main Fig. 3 and the finite-campaign
   Supplementary displays)
4. `build_supp_fig_s1_estimand_audit.py`,
   `build_supp_fig_s10_cell_painting_real_data.py` and
   `build_supp_fig_s11_ctrp_diagnostics.py`
5. `validate_publication_values.py`, `qa_data_dense_text_collisions.py` and
   `qa_results_release.py`
6. `qa_pdf_renderability.py` after LaTeX compilation

`sa_figstyle.py` supplies the common visual system.

`select_cell_painting_sites.py` documents and reproduces the outcome-blind
display-site selection. The release already contains its locked 40-file site-5
manifest and assets, so it is not rerun by the default figure rebuild.

All other main-figure builders in this directory and in `reference/` reproduce
superseded layouts. They are retained for provenance only. Do not run them in
the current release because they can overwrite filenames used by the active
six-figure manuscript. The upload-oriented Overleaf archive excludes these
legacy builders.
