# Manuscript figure source data

This directory contains the compact, author-derived tables used by the current
Nature Communications figure builders. It covers all seven main figures,
Supplementary Figures 2--9 and the compact Table 1 contract/block-sensitivity
summary.

The tables are derived summaries or sealed analysis records. Raw CTRP,
cpg0012 and Causal Chambers archives are not redistributed. The original
public sources, pinned versions and redistribution boundaries are documented
in `../../DATA_AVAILABILITY.md`.

`main_fig_selector_bank_reconciliation.csv` is the compact derived ledger for
the paired 720-bank selector comparison. It is included so that the final
figure rebuild is self-contained; it is not a raw external archive.

Primary rebuild commands from the repository root are:

```bash
python manuscript/figure_code/build_nc_main_figures.py
python manuscript/figure_code/plot_extended_data_figure2.py
python manuscript/figure_code/plot_extended_data_figure3.py
python manuscript/figure_code/plot_split_external_outcomes.py
```

Generated figures are written under `manuscript/figs_v2/` and are not part of
the source release.
