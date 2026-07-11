# N23_REPORT_v3 — Admission estimator (N2) + bank-level certificate (N3)

> The certificate moved to where the statistics live: per-episode self-certification failed twice because 3-4 resolve events cannot support a calibrated test. The **bank/regime-level** admission gate is the real certificate; per-episode monitoring is honestly a diagnostic. ONE gate chain: the certified gate LCB(1−δ) ≥ TAU_B=0.15; N2 selects its (budget, δ).

## Source JSON timestamps + embedded config (stale/config guard)

| stage | timestamp | smoke | budget_rec | δ_rec | n_resample |
|---|---|---|---|---|---|
| anchor | 2026-07-08T12:15:01 | — | — | — | — |
| n2 | 2026-07-08T13:31:52 | False | 40 | 0.1 | 50 |
| n3a | 2026-07-08T13:31:52 | False | 40 | 0.1 | 50 |
| n3b | 2026-07-08T13:33:11 | False | 40 | 0.1 | 50 |
| n3c | 2026-07-08T13:58:31 | False | 40 | 0.1 | 50 |

## Pre-registered verdict

- **Overall: PASS**
  - Part 0 Stage-B anchoring consistent: **True**
  - N2 operating point (>= 0.7 value, <= 0.1 false-admit): **True**
  - N3a calibration realized <= declared for all δ (guarantee region; resolution-band degradation documented): **True**
  - N3c certified-gate conditional dominance (admitted margin CI>0, never worse): **True**

PASS=all; PARTIAL=anchoring holds but a target missed; FAIL=anchoring broke.

## Part 0 — Stage-B anchoring (abstraction vs real simulator)

| control | abstraction h (decision) | sim h (decision) | best OL | agree | hostable |
|---|---|---|---|---|---|
| dose_limited_transient | +0.938 (admit) | +0.317 (admit) | mean_timed_tuned | True | True |
| hidden_qstar_accumulation | +0.085 (reject) | +0.000 (reject) | survey_park | True | True |
| fixed_peak_distractor | +nan (reject) | +0.000 (reject) | mean_timed_tuned | True | False |

- All decisions agree: **True**; rank order preserved: **True** (abst ['dose_limited_transient', 'hidden_qstar_accumulation'] vs sim ['dose_limited_transient', 'hidden_qstar_accumulation']).
- Magnitudes differ (the abstraction's localized-gain scale is not the sim's id-rate); only the admission DECISION and rank order are claimed. The ff-distractor is R-tracking and NOT hostable in the S(q) simulator -> abstraction-only, scope stated.

## Part 1 — N2 estimator quality (certified-gate operating points)

The value-safety frontier is parameterized by the CERTIFIED gate's (budget, δ) — the same gate the paper ships — not a separate point-estimate threshold. Estimates are means over 50 repeated probe draws/bank.

| probe budget | bias | RMSE |
|---|---|---|
| 10 | +0.016 | 0.054 |
| 20 | +0.011 | 0.047 |
| 40 | +0.013 | 0.049 |

| budget | δ | value captured | P(false admit) all | FA clear-neg |
|---|---|---|---|---|
| 10 | 0.05 | 0.29 | 0.013 | 0.000 |
| 10 | 0.1 | 0.34 | 0.017 | 0.002 |
| 10 | 0.2 | 0.57 | 0.037 | 0.009 |
| 20 | 0.05 | 0.47 | 0.010 | 0.002 |
| 20 | 0.1 | 0.61 | 0.023 | 0.009 |
| 20 | 0.2 | 0.71 | 0.038 | 0.016 |
| 40 | 0.05 | 0.61 | 0.007 | 0.002 |
| 40 | 0.1 | 0.74 | 0.013 | 0.004 |
| 40 | 0.2 | 0.85 | 0.033 | 0.009 |

- **Recommended certified-gate operating point**: budget=40, δ=0.2, value_captured=0.85, P(false admit)=0.033, feasible=True.
- Criterion (≥ 0.7 value AND ≤ 0.1 false-admit): **MET**.
- Figures: `figs/n2_roc_frontier.png` (frontier + per-bank est-vs-true ±SD over 50 draws).
- Motivation (audit3): the point estimator underestimated headroom (b0 0.05 vs 0.20; b4 0.12 vs 0.36); N2 quantifies bias/RMSE and the value-safety trade so the gate's (budget, δ) is chosen, not guessed.

## Part 2 — N3a bank-level certified admission

Gate: admit iff LCB(1−δ) of estimated headroom ≥ TAU_B=0.15 (budget 40). Estimator resolution (median draw SD) = **0.065**.

**Calibration sample (region counts)**: guarantee region = true ≤ TAU_B−resolution = 0.085 → **10 clear-negative banks**; resolution band = (0.085, 0.15) → **2 banks** (incl. a B06-like case near 0.136). The guarantee is claimed ONLY over the clear-negative region; nonzero false-admit inside the band is EXPECTED and reported, not designed away.

| declared δ | FA clear-neg (guarantee) | conservative? | FA all-neg | FA near-thresh band |
|---|---|---|---|---|
| 0.05 | 0.002 | True | 0.007 | 0.030 |
| 0.1 | 0.006 | True | 0.013 | 0.050 |
| 0.2 | 0.016 | True | 0.033 | 0.120 |

- Certificate claim (conservative over the guarantee region, all δ): **True**. Strict over ALL negatives incl. the resolution band: **True**.
- **Resolution limit (honest, not hidden)**: a bank whose true headroom is within ~1 estimator SD (0.06) of TAU_B is statistically indistinguishable from a positive at this budget; the false-admit guarantee necessarily degrades there (verified: no bootstrap variant fixes it — it is a resolution limit, not a bound-choice artifact). The certificate controls error for banks meaningfully below threshold.
- Cost of certification (value captured / oracle-admission): certified gate = **0.74**, raw point-estimate gate = 0.99, oracle = 1.00. Safety premium = +0.25 (certified admits less, by construction).
- Figure: `figs/n3a_calibration.png` (right panel: FA→0 as true headroom falls below threshold).

## Part 2 — N3b per-episode monitor (DEMOTED to diagnostic)

No safety claim. The OC curve below IS the honest statement of what the evidence-rate monitor can and cannot do.

| alarm threshold | FP (nominal) | detect A×0.5 | detect σ×0.5 |
|---|---|---|---|
| 0.05 | 0.46 | 0.61 | 0.58 |
| 0.1 | 0.46 | 0.63 | 0.59 |
| 0.15 | 0.46 | 0.63 | 0.63 |
| 0.2 | 0.47 | 0.63 | 0.64 |
| 0.25 | 0.47 | 0.64 | 0.64 |
| 0.3 | 0.47 | 0.64 | 0.64 |
| 0.35 | 0.47 | 0.64 | 0.64 |
| 0.4 | 0.47 | 0.64 | 0.64 |
| 0.45 | 0.47 | 0.64 | 0.64 |
| 0.5 | 0.47 | 0.64 | 0.64 |
| 0.55 | 0.47 | 0.64 | 0.64 |
| 0.6 | 0.47 | 0.64 | 0.64 |
| 0.65 | 0.48 | 0.64 | 0.64 |
| 0.7 | 0.48 | 0.64 | 0.64 |
| 0.75 | 0.49 | 0.64 | 0.64 |
| 0.8 | 0.51 | 0.64 | 0.64 |
| 0.85 | 0.53 | 0.64 | 0.65 |
| 0.9 | 0.58 | 0.64 | 0.65 |
| 0.95 | 0.64 | 0.64 | 0.66 |

- chi2-GOF is structurally blind to amplitude mismatch (global scale-fit absorbs it); the evidence-rate statistic SEES it (nominal best-ratio median ~0.78 vs mismatch ~0.0) but is noisy at 3-4 resolve events/episode, and the sequential immediate rule saturates -> honest diagnostic, no safety claim.
- Figure: `figs/n3b_monitor_oc.png`.

## Part 2 — N3c admission-gated MRAD under the certified gate

- Coordinate used online: **manual (simulator q* belief); N1 validated OFFLINE that the discovered eta ~= q* is the correct coordinate to track**.
- Certified gate: certified LCB(1-0.2) >= TAU_B=0.15 (budget 40).
- Admitted banks: 5, rejected: 7.
- Pooled admitted margin (gated − open-loop) = **+0.270** [+0.213, +0.327]
- Pooled rejected margin = +0.000 [+0.000, +0.000] (tie expected)
- Never CI-disjoint worse anywhere: **True**.

- Consolidated: `results/n23/MINIMAL_MRAD_VERDICT_v2.md`.

## Honesty block

- Anchoring claims DECISION + rank agreement only (not magnitude); ff-distractor is abstraction-only (not hostable in the S(q) sim).
- The bank ground-truth is the statistical foundation; per-bank probe pools are RESAMPLED for calibration (bootstrap over probe episodes — the sim runs once per bank).
- Online MRAD uses the simulator's manual q* belief; N1 established OFFLINE that the discovered coordinate equals q*, so the manual tracker is the correct one — stated, not hidden.

