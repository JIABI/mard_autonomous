# Figure source-data map

This directory contains the staged, publication-facing data used by the current
*Science Advances* manuscript. Some filenames retain figure numbers from an
earlier layout so that archived provenance records remain valid. The map below
uses the figure numbers in the current compiled manuscript and is authoritative
for Main Figs. 1–6 and Supplementary Fig. S5.

## Main Fig. 1 — Cell Painting population, burden and archive decisions

### Panel A: all measured Cell Painting outcomes

- `cell_painting_final_preoutcome_assignments.csv` contains all 11,265 frozen
  assignments. The plotted decision-time fields are
  `predicted_gain`, `predicted_null_probability`,
  `predicted_positive_probability`, `ood_percentile` and
  `opal_v5_final_test_active`.
- `cell_painting_final_outcomes.csv` contains the 11,265 outcome records. It is
  joined one-to-one to the assignment table by `unit_id`, `partition` and
  `feature_complete`; plotted outcome fields are `outcome_status`, `truth` and
  `gain`.
- Of the 11,265 held-out compounds, 11,002 have measured outcomes and 263 are
  technical outcome failures. The measured population comprises 10,416
  nonselected compounds and 586 selected compounds. The 586 selected measured
  compounds comprise 384 POSITIVE, 197 measured-NULL and 5 AMBIGUOUS outcomes.
- The formal sparse assignment selected 595 compounds: the 586 measured
  selections above plus 9 selected technical failures. Technical failures are
  counted but are not assigned invented measured gains in the plot.
- `main_fig2c_d_exemplar_selection.csv` identifies the two post-lock exemplars
  annotated in the population panel.

### Panel B: all six frozen comparator rules

- `main_fig6d_cpg0012_comparators.csv` supplies all six rows and the plotted
  columns `false_activation_95_ucb` and `additional_wells_authorized`; it also
  preserves activation, FDP, sensitivity and executed-value fields.
- The sparse rule has a false-activation upper bound of 0.051776 and assigns
  1,190 added wells. The registered false-activation limit is 0.075. The
  highest-value rule in this battery assigns 21,630 added wells, an 18.2-fold
  burden difference relative to the sparse rule.
- The zero-well fallback is retained as an exact zero and is not displaced to a
  fictitious positive value on the symmetric-log burden axis.

### Panel C: archive-level selected fractions

- Cell Painting: 595/11,265 selected (5.2818%), authorization withheld.
- LINCS–LJP: `lincs_partition_aggregates_publication.json`, FINAL
  `selected_primary_episodes`, 860/860 selected (100%), broad acquisition under
  the stated point-estimate criteria.
- CTRP: `extended_data_fig7b_score_headroom.csv`, 0/254 active (0%), fallback.
- These fractions share a display axis but not an inferential model; each
  archive retains its own frozen rule and criteria.

## Main Fig. 2 — Cell Painting microscopy and registered criteria

### Panels A and B: two traceable exemplars and all five channels

- `main_fig1_2_compound_smiles.csv` supplies the two compound identifiers and
  frozen SMILES used to redraw the structures.
- `main_fig2c_d_exemplar_selection.csv` supplies predicted and realized gains,
  outcome class and post-lock exemplar selection records for one selected
  POSITIVE and one selected measured-NULL compound.
- `main_fig2c_d_role_map.csv` supplies 8 exact image roles: 2 compounds × 4
  replicate roles (`DECISION_TIME_BASE`, two authorized increments and
  `HELDOUT_VERIFIER`).
- `main_fig2_selected_raw_asset_manifest.csv` binds 40 real archive TIFFs: 2
  compounds × 4 roles × 5 channels at the common display site 5. The raw
  channels are W1–W5; `main_fig2_data_dense_channel_transform.json` maps them
  to DNA, ER, RNA, AGP and Mito, respectively. No channel or image is
  AI-generated.
- `main_fig2_site_selection_scores.csv` contains all 6 candidate sites;
  `main_fig2_site_selection_image_metrics.csv` contains 48 well–site records
  (8 wells × 6 sites). Site 5 was selected using display-only pixel quality
  metrics without predicted gain, realized gain or outcome class.
- `main_fig2_data_dense_channel_transform.json` fixes a centered 520 × 520
  pixel crop, 0.2th–99.8th pooled per-channel display limits across the 40
  bound files, gamma 0.82 and 0.656 µm per pixel. Full-field views carry a
  calibrated 50-µm scale bar. The same transform is applied within channel;
  there is no local contrast adjustment, deletion or stitching.

### Panel C: all four registered Cell Painting criteria

`main_fig6c_cpg0012_final_contract.csv` supplies each point estimate, one-sided
bound, criterion and status:

| Metric | Point | One-sided bound | Criterion | Status |
|---|---:|---:|---:|---|
| False activation | 0.0462609 | 0.0517761 UCB | ≤ 0.075 | pass |
| False discovery | 0.3462185 | 0.3796602 UCB | ≤ 0.35 | not met |
| Positive sensitivity | 0.0587695 | 0.0540537 LCB | ≥ 0.05 | pass |
| Executed value | 0.00194819 | 0.00122861 LCB | > 0 | pass |

The frozen multicriterion assignment required predicted NULL probability
≤ 0.395, predicted POSITIVE probability ≥ 0.633333, predicted gain ≥ 0.053625
and OOD percentile ≤ 1.0. These are selection-rule thresholds; the acquisition
cost is 0.02 and must not be substituted for the predicted-gain threshold.

## Main Fig. 3 — Exact finite-population boundary

- `main_fig4a_n_alpha_phase_map.csv` contains all 21,901 design cells: 121
  campaign sizes (`N=8,…,128`) × 181 one-sided test sizes. It contains 18,956
  feasible and 2,945 infeasible cells.
- `main_fig4b_selected_alpha_boundaries.csv` contains 484 boundary records: 121
  campaign sizes × 4 displayed alpha levels.
- `main_fig4c_n16_exact_slice.csv` contains all 15 pilot sizes at `N=16`.
- The complement target is ρ=1/2 and the registered test size is
  α=0.02/7=0.002857142857…. No `N=16` pilot qualifies. The first design not
  excluded by the noiseless best-case boundary is `N=25, q=14`; it is a
  necessary boundary, not a sufficient deployment condition.

## Main Fig. 4 — Executed-value reversal across all banks

- `main_fig4_bank_reconciliation_compact.csv` contains all 720 paired bank
  contrasts: 45 mechanism cells × 16 bank replicates. The plotted fields are
  `Uexec_selK`, `Uexec_fixedK2` and
  `executed_gain_selector_vs_fixed2`; `mechanism_cell_id` and `bank_id` retain
  the matrix structure.
- Exact sign counts are 159 selector-lower, 487 unchanged and 74
  selector-higher. The signed range is −0.0923802 to 0.0531375 and the mean is
  −0.000814371.
- `main_fig2b_reconciliation.csv` supplies all five signed accounting stages:
  surrogate 0.005549, value-source correction +0.006397, policy-rule
  correction +0.000101, comparator correction −0.012862 and executed result
  −0.000814.
- `main_fig2a_frontier.csv` supplies all six simultaneous max-t intervals, each
  based on 2,000 registered bootstrap replicates. Only λ=0 overlaps zero; all
  six simultaneous lower bounds are nonpositive.
- `main_fig4_bank_reconciliation_compact.provenance.json` records the compact
  table provenance.

## Main Fig. 5 — LINCS–LJP broad acquisition

- `lincs_calibration_candidates_publication.csv` contains all 29 frozen
  calibration candidates and all plotted activation, FDP, value and five-pass
  predicate fields. Fourteen candidates are eligible under the final
  point-estimate rule.
- Candidate index 11 is the frozen selection: τ=−0.06, 706 acquisitions across
  21 activated components, component-equal activation 0.9407096, FDP point
  estimate 0.4266582, uncertainty-only FDP UCB 0.6860570 and aggregate value
  0.0370371.
- `lincs_partition_aggregates_publication.json` contains the complete aggregate
  design: 4,049 episodes and 105 components, split by component as
  42/21/21/21 and by episode as 1,649/750/790/860 for
  LEARN/CALIBRATION/CERTIFICATION/FINAL.
- The final criteria include FDP point estimate ≤ 0.45, mean value > 0, at
  least 14 activated components, component-equal activation ≥ 0.5395375,
  support across 2 batches and 6 cell lines, at least 8 technical groups,
  finite accepted metrics and maximum absolute group-contribution share
  ≤ 0.50.
- Certification selected 790/790 episodes; FDP point estimate was 0.355480 and
  mean value 0.0435806. FINAL selected 860/860; FDP point estimate was 0.399174
  and mean value 0.0429490. The corresponding uncertainty-only FDP UCBs were
  0.619882 and 0.661106, and value LCBs were −1.024704 and −1.025335.
- The staged aggregate publication record does **not** contain the 105
  component identities, the 4,049 episode-level rows or per-component values.
  Therefore Fig. 5 names no component and fabricates no heatmap. It displays
  the 29 available candidate rows, aggregate partition counts and aggregate
  certification/FINAL evidence only.

## Main Fig. 6 — CTRP fallback and measured pharmacology

- `main_fig6b_score_headroom.csv` contains all 254 locked families and the
  plotted fields `family_id`, `score`, `truth_stratum_evaluation_only`,
  `oracle_headroom`, `active` and `fallback`. The strata are 244 NULL, 7
  POSITIVE and 3 AMBIGUOUS families.
- `oracle_headroom` is the frozen legacy column name. The current manuscript
  and figures describe this measured response-derived quantity as **measured
  opportunity**; it is not an unobserved oracle intervention.
- The frozen threshold is τ=0.5. All 254 families fall below it; 245 scores are
  exactly zero, 9 are positive and the maximum is 0.345424. Thus 0/254 families
  activate and all 254 fall back.
- `extended_data_fig7a_frozen_compound_structures.csv` supplies frozen SMILES
  for all 4 compounds: paclitaxel, doxorubicin, bortezomib and vorinostat.
- `main_fig6_ctrp_all_positive_dose_response.csv` contains all 433
  archive-reported dose-level averages for 28 curves: 7 named POSITIVE
  families/cell lines × 4 frozen compounds. Twenty-five curves have 16 points;
  the remaining three have 15, 10 and 8 points. Lines connect measured averages
  as visual guides and are not fitted response models.
- Raw dose-response rows are available for the 7 POSITIVE families, not for
  all 254 locked families. The figure does not imply otherwise.

## Supplementary Fig. S5 — Complete finite-campaign value distributions

- `main_fig3_unit_level_campaigns.csv.gz` contains 52,094 campaign-look rows:
  7,442 campaigns × 7 registered pilot sizes (`q=2,4,6,8,10,12,14`). Panel A
  uses `delta_lcb` and the final-look opportunity classes derived from
  `G_M_D_true` and `G_A_D_true`.
- At `q=14`, the complete 7,442-campaign composition is 2,132 nonpositive,
  1,646 positive full-state-only and 3,664 deployable-positive campaigns.
- `main_fig3_campaign_values.csv.gz` contains the same 52,094 campaign looks.
  Panel B displays selected-action and oracle gross-gain summaries from all
  104,188 values (2 per campaign look) together with the signed information
  bill from `C_info_total`.
- The smallest campaign-normalized information bill is 0.06875, which exceeds
  the maximum oracle gross gain of 0.05. Every one of the 52,094 lower bounds
  is negative; the largest is −0.06875.
- `main_fig3_exact_observation_states.csv` contains 1,113 exact states and is
  read by the finite-campaign validation/build path. Those individual states
  are displayed in Supplementary Fig. S4; Supplementary Fig. S5 displays the
  complete campaign-look and gross-gain distributions described above.

## Post-hoc Cell Painting score diagnostic

The Supplementary score-ranking diagnostic uses
`cpg0012_posthoc_score_sweep.csv` and `cpg0012_posthoc_score_summary.csv`,
generated deterministically by
`../figure_code/build_cpg0012_posthoc_score_sweep.py`. The two scalar top-n
sweeps are descriptive diagnostics and are stored separately from the frozen
multicriterion OPAL assignment.

## Export and quality-control records

- Main Figs. 1, 2, 5 and 6 are built by
  `../figure_code/build_data_dense_figures_1_2_6.py`; Main Fig. 4 is built by
  `../figure_code/build_data_dense_figure4.py`; Main Fig. 3 and Supplementary
  Fig. S5 are built by `../figure_code/build_sa_figures_3_5_and_supp.py`.
- Build records are stored in `../figures/` beside the outputs. Each figure is
  exported on a 7.20 × 6.45 inch canvas as editable-text PDF/SVG, 600-dpi PNG
  and grayscale PNG. Recorded raster size is 4,320 × 3,870 pixels and the
  minimum text size is 7.0 pt.
- Per-figure `*_qa.json` files record source bindings, sample counts, export
  dimensions and zero text objects outside the canvas. The current collision
  audit is `../visual-composer/data-dense-text-collision-qa.json` and reports
  zero exported-text collisions for the redesigned archive figures and
  executed-value figure.
- `../figure_code/validate_publication_values.py` checks the principal Cell
  Painting, LINCS–LJP and CTRP publication values. PDF renderability, vector
  fonts, final-size colour, grayscale legibility, scale bars, molecular
  structures and label/data separation are checked before release.

Legacy filenames must not be interpreted as current figure numbers and should
not be renamed without updating the builders and provenance records.
