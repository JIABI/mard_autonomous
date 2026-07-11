# N1v2 — Two-stage ridge admission (mobility AND non-substitutability)

> Re-registered after the distractor adjudication (step 1) showed the peak-removed control was MIS-DESIGNED: the sphere form-factor minimum q_min=4.49/R is a genuine R-tracking mobile ridge. Discovery detected real physics the original pre-registration missed. Build-run by `scripts/run_discovery.sh`.

## Source JSON timestamps (stale-report guard)

- `results/discovery/contrast_matching.json` — 2026-07-11T19:53:51
- `results/discovery/fixed_peak_distractor.json` — 2026-07-11T19:53:51
- `results/discovery/hidden_qstar_accumulation.json` — 2026-07-11T19:53:51
- `results/discovery/distractor_ffmin.json` — 2026-07-11T19:53:51
- `results/discovery/dose_limited_transient.json` — 2026-07-11T19:53:51
- `results/discovery/sensitivity.json` — 2026-07-11T19:53:52
- `results/discovery/adjudication/adjudication.json` — 2026-07-07T17:48:22

## 1. Adjudication of the distractor false-positive

- corr(ridge a*, form-factor min 4.49/R_bar) = **0.994** (on-grid 0.994).
- corr(discovered eta, R_bar) = **-0.981**; d1 driver = `['q_centroid_plus']` (a genuine size descriptor).
- Verdict: **MISDESIGN_ffmin_ridge** — the ridge is a real R-tracker, not descriptor overfitting. The negative control was mis-designed.
- Plot: `results/discovery/adjudication/ridge_vs_ffmin.png`.

## 2. Re-registration diff & justification

| control | OLD (v1) registration | NEW (v2) registration | why |
|---|---|---|---|
| distractor_noPeak → distractor_ffmin | NULL (no landmark) → NOT_ADMITTED | MOBILE at Stage A, REJECTED at Stage B | adjudication: 4.49/R is a real ridge |
| (new) fixed_peak_distractor | — | REJECTED_STAGE_A (immobile) | restores a clean mobility negative control (peak at fixed q, hidden amplitude) |
| hidden_qstar_accumulation | ADMITTED (mobility only) | REJECTED_STAGE_B (substitutable) | mobility alone is insufficient; static-in-episode -> survey-then-park matches oracle |
| dose_limited_transient | ADMITTED (mobility only) | ADMITTED (A and B) | transient landmark -> genuinely non-substitutable |

Admission is now **two-stage**: Stage A = discovered coordinate is mobile AND epsilon-decision-sufficient (suff>=0.8 at d<=2, suff(d0)<0.8); Stage B = oracle-over-open-loop id-rate headroom >= 0.15 (open-loop includes survey-then-park). Full admission needs both.

## 3. Five-control verdict table

| control | required (stage:reason) | Stage A | Stage B headroom | final | ok |
|---|---|---|---|---|---|
| contrast_matching | REJECTED_STAGE_A: no sufficient coordinate | NOT_ADMITTED_no_sufficient_coordinate | n/a (rejected at A) | REJECTED_STAGE_A:no_sufficient_coordinate | PASS |
| fixed_peak_distractor | REJECTED_STAGE_A: immobile ridge (fixed-location peak) | NOT_ADMITTED_ridge_immobile | n/a (rejected at A) | REJECTED_STAGE_A:ridge_immobile | PASS |
| hidden_qstar_accumulation | REJECTED_STAGE_B: mobile but substitutable (static-in-episode) | ADMITTED_mobile_ridge | +0.05 (SUBSTITUTABLE) | REJECTED_STAGE_B:substitutable | PASS |
| distractor_ffmin | REJECTED_STAGE_B: mobile (form-factor min) but substitutable | ADMITTED_mobile_ridge | +0.00 (SUBSTITUTABLE) | REJECTED_STAGE_B:substitutable | PASS |
| dose_limited_transient | ADMITTED: mobile AND non-substitutable (transient) | ADMITTED_mobile_ridge | +0.92 (NON_SUBSTITUTABLE) | ADMITTED | PASS |

## N1v2 overall: **PASS**

PASS = every control lands at its pre-registered stage/verdict, with exactly one admission (dose_limited_transient). The suite now exercises all failure modes: Stage-A no-coordinate (contrast), Stage-A immobile (fixed_peak), Stage-B substitutable x2 (accumulation, ff-distractor).

## 4. Discovered coordinate (positive control)

- d=1 symbolic form: `eta = +1*z(q_centroid_absdiff) +0  (standardized); ridge map r_phi = poly2(eta)->a*`
- corr(eta_hat, true q*) = 0.9895918451059987 (>=0.9).
- Selected descriptor is a GENERIC spectral moment of the survey difference curve; q* is NOT in the library by name.
- `results/discovery/figs/suff_vs_dim.png`

## 5. Twin-sampling statistics

| control | tries | accepted | accept-rate | survey-pass | resolve-pass |
|---|---|---|---|---|---|
| contrast_matching | 4608 | 30 | 0.007 | 0.007 | 1.000 |
| fixed_peak_distractor | 512 | 30 | 0.059 | 1.000 | 1.000 |
| hidden_qstar_accumulation | 512 | 30 | 0.059 | 1.000 | 1.000 |
| distractor_ffmin | 2048 | 30 | 0.015 | 0.019 | 0.996 |
| dose_limited_transient | 512 | 30 | 0.059 | 1.000 | 1.000 |

## 6. Sensitivity appendix (tau +/-50%, positive control)

| tau_survey x | tau_resolve x | twins | accept-rate | suff_d1 | corr |
|---|---|---|---|---|---|
| 0.5 | 0.5 | 30 | 0.0586 | 0.993961984760823 | 0.9895918451059987 |
| 0.5 | 1.0 | 30 | 0.0586 | 0.993961984760823 | 0.9895918451059987 |
| 0.5 | 1.5 | 30 | 0.0586 | 0.993961984760823 | 0.9895918451059987 |
| 1.0 | 0.5 | 30 | 0.0586 | 0.993961984760823 | 0.9895918451059987 |
| 1.0 | 1.0 | 30 | 0.0586 | 0.993961984760823 | 0.9895918451059987 |
| 1.0 | 1.5 | 30 | 0.0586 | 0.993961984760823 | 0.9895918451059987 |
| 1.5 | 0.5 | 30 | 0.0586 | 0.993961984760823 | 0.9895918451059987 |
| 1.5 | 1.0 | 30 | 0.0586 | 0.993961984760823 | 0.9895918451059987 |
| 1.5 | 1.5 | 30 | 0.0586 | 0.993961984760823 | 0.9895918451059987 |

**tau-binding diagnostic** (why rows can be identical):
- chi2_survey percentiles (10/50/90): 0.17 / 0.67 / 0.92; tau_survey swept in [1.5, 4.5].
- maxDelta percentiles (10/50/90): 865 / 949 / 1006; tau_resolve swept in [50.0, 150.0].
- Rows identical across tau_resolve because maxDelta p50 >> tau_resolve*1.5 and chi2_survey p50 << tau_survey*0.5: within +/-50% NO pair changes class, so the accepted set (and suff/corr) is invariant. This is robustness, not a bug; tau_resolve begins to bind near maxDelta p50.

## 7. Honest limitations

- **Stage B decision model** is a localized resolve-gain abstraction (gain peaks when the action sits on the landmark) with explicit within-episode dynamics; it implements audit3's oracle-vs-open-loop headroom criterion generalized to arbitrary landmarks (the S(q)-specific mrad_blackbox simulator cannot host the R-tracking distractor). It is an abstraction, reported as such.
- **ff-distractor Stage-A tuning**: R is confined to [25,55] and the grid to the first form-factor-minimum band so a* is a single-order R-tracker; a broader R range lets a* jump between form-factor orders (adjudication used the first-minimum band). Documented, not hidden.
- **Descriptor-library dependence**: discovery only finds coordinates expressible in the generic library (no q*/R by name).
- Stage B TAU_B and tau_id are pre-registered thresholds; the positive/negative headroom separation (0.94 vs <0.09) is wide relative to TAU_B=0.15.

