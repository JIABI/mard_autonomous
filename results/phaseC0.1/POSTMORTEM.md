# C0.1 POSTMORTEM — comparative trap FALSIFIED, universal incoherence survives

**The C0.1 FAIL is accepted as real.** V1+V2 held; the pre-registered bounded
companion also failed. No metric shopping, no re-running A1–A4 with new
statistics. This document records what died, what survived, and the two anchor
numbers for the revised story that Phase D now tests.

## 1. What was falsified (the comparative trap claim)

> "Naturally trained models spread in G, and G predicts closed-loop failure
> beyond prediction metrics."

**Falsified in this assay at achievable model quality.** With valid task (V1)
and valid population (V2):

- raw G partial Spearman with graded regret: +0.14 [−0.47, +0.47] (primary),
  +0.29 [−0.33, +0.73] (full) — CIs span 0.
- bounded companion (decision-changed fraction) partial Spearman: +0.03 / +0.09
  — even weaker.
- best prediction metric (ECE) plain Spearman with regret: +0.75 / +0.77.

Coherence, however measured, did not rank models for closed-loop failure;
a calibration metric did.

## 2. What survived (the universal form — the revised thesis)

Coherence has **no natural variance** — that is *why* G could not rank models,
and it reframes the claim from comparative to universal:

- **Every** observation-trained model is identifiability-incoherent, including
  the best-calibrated (posterior rank-center-dev 0.012):
  - decision-changed fraction ≈ **0.63–0.65 for all 24 models**,
  - first divergence at **step 1**,
  - median **e/γ ≈ 10** at the top-G models (≫ 1 everywhere).
- **Recalibration does not touch it** (A3: median ΔG = 0 on primary bank;
  fraction of pairs with G reduced 0.42 ≈ chance).
- The variance that *does* exist (ECE → regret, ρ = 0.75) is **within-cluster
  posterior quality**, not coherence — and at the population level it is largely
  a backbone confound (ensembles worse at everything; see [gateC_postmortem.md](../gateC_postmortem.md)).

So the scientific object is no longer "the spread of G across models." It is the
**coherence gap between the entire model population and the oracle ceiling**,
which the A4/C0 substitution showed is carried by the interface `I[·]`.

## 3. Anchor number (1) — the absolute population→oracle gap

Graded regret (α = 0.630), oracle-interface controller vs the raw model
population, both eval banks:

| bank | oracle id | pop id (range) | **id gap** | oracle regret | pop regret | **regret gap** |
|---|---:|---:|---:|---:|---:|---:|
| primary | 0.75 | 0.41 [0.00, 0.88] | **+0.34** | 18.0 | 41.8 | **+23.8** |
| full | 0.77 | 0.40 [0.00, 0.77] | **+0.37** | 16.5 | 41.0 | **+24.5** |

The population sits ~0.35 id-rate below the oracle ceiling. This gap — not
cross-model G variance — is the quantity Phase D tries to close.

## 4. Anchor number (2) — A4 substitution repair (graded regret)

Oracle-interface substitution repair, on 3 models chosen by ECE (G does not
rank, so we pick best / median / worst calibration), primary bank:

| pick | model | ECE | model regret | oracle-sub regret | **repair** |
|---|---|---:|---:|---:|---:|
| best ECE | npe/small/s1 | 0.014 | 41.8 | 18.0 | **+23.8** |
| median ECE | npe/small/s2 | 0.038 | 38.4 | 18.0 | **+20.4** |
| worst ECE | ensemble/large/s0 | 0.264 | 48.4 | 18.0 | **+30.4** |

The interface substitution repairs the closed loop for **all three**, including
the best-calibrated model. Incoherence is not a calibration artifact — a model
with ECE 0.014 still has a +23.8 regret gap that only the interface substitution
closes. This is the load-bearing evidence that the failure lives in `I[b̂]`.

## 5. The revised falsifiable claim (Phase D pilot)

> Predictive training leaves the identifiability functional uncontrolled —
> uniformly, invisibly to prediction-space metrics. **Coherence-regularized
> training closes a substantial fraction of the model→oracle gap; recalibration
> does not.**

This is an **intervention** test (paired, same backbone/data/seed, ± coherence
terms), not a correlation test — far higher power than C0's 24-model correlation.
See `results/phaseD_pilot/REPORT.md`.
