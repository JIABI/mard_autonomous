# Phase C0.1 — report

24 models (2 backbones x 2 caps x raw/recal x 3 seeds), fixed protocol.

## Verdict

**FAIL** — V1+V2 hold. raw G is SATURATED (e/gamma>>1, quartile ratio ~1) so its failure is uninformative; the bounded companion (decision-changed fraction) was tested as the pre-registered fallback and ALSO did not predict regret beyond prediction metrics. Neither raw G nor the bounded companion beat prediction metrics (best predictor: |Spearman|=0.75). This is a real negative for the pilot's headline claim.

## Validity gates

- **V1** (task validity, from probe): PASS  (V1a oracle 0.80, V1b sep +0.47, V1c frac-peaked 1.00)
- **V2** (population validity): PASS  (best-quartile posterior rank-center-dev 0.012 [<0.2 good]; regret varies=True)

## Analyses — primary bank

- A1 within-band G quartile ratio: 1.02x [1.01, 1.03] (>=~3x)
- A2 partial Spearman(regret, **raw G** | L_obs,ECE,ens): +0.14 [-0.47, +0.47]
- A2 partial Spearman(regret, **bounded companion dec-frac** | L_obs,ECE,ens): +0.03 [-0.65, +0.10]  (dec-frac within-band quartile ratio 1.00x)
    - plain Spearman regret~L_obs=+0.36, ~ECE=+0.75, ~ens_var=+0.67 (best |pred| = 0.75)
- A3 recal: median dG=+0.0, frac G reduced=0.42
- regret CV: 0.15

## Analyses — full bank

- A1 within-band G quartile ratio: 1.03x [1.01, 1.03] (>=~3x)
- A2 partial Spearman(regret, **raw G** | L_obs,ECE,ens): +0.29 [-0.33, +0.73]
- A2 partial Spearman(regret, **bounded companion dec-frac** | L_obs,ECE,ens): +0.09 [-0.63, +0.13]  (dec-frac within-band quartile ratio 1.00x)
    - plain Spearman regret~L_obs=+0.34, ~ECE=+0.77, ~ens_var=+0.69 (best |pred| = 0.77)
- A3 recal: median dG=+149.9, frac G reduced=0.25
- regret CV: 0.14

## D4 — e_t/gamma_t on top-G models (bounded companions)

- npe_small_s2_recal: decision-changed frac=0.65, first divergence@1, median e/gamma=10.69
- npe_small_s0_raw: decision-changed frac=0.65, first divergence@1, median e/gamma=10.73
- ensemble_large_s1_raw: decision-changed frac=0.65, first divergence@1, median e/gamma=9.86

## Notes

- graded-regret alpha=0.630 (calibrated on oracle bank; F3).
- PRIMARY bank is action-discriminating by construction (V1 curation); FULL bank is the unfiltered secondary. Both reported above — this is disclosed scoping, not cherry-picking.
- If PRIMARY and FULL disagree, trust the FULL bank for the existence claim and PRIMARY for the mechanism claim.

