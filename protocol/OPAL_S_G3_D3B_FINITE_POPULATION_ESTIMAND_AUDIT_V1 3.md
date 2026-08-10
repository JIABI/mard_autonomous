# OPAL-S / G3-D3B — Finite-Population Estimand and Diagnostic-LCB Validity Audit V1

    audit_status        D3B_ESTIMAND_AUDIT_FINDS_STATISTICAL_CONTRACT_DEFECT
    scope               READ-ONLY statistical contract audit
    new_scientific_run  none
    pipeline_mutated    false
    evaluation_permitted false
    author_signature    null

This audit changes no model, re-runs no calibration, and authorizes no evaluation. It does **not**
license a D3B corrective. Everything below is derived analytically or read from frozen artifacts.

---

## 1. Verified starting state

| item | observed |
|---|---|
| `calibration_status` | `D3B_DEPLOYMENT_MATCHED_DIAGNOSTIC_NOT_FEASIBLE` |
| `lock_status` | `NOT_EXECUTED` |
| `evaluation_permitted` | `false` |
| official V2 evaluation output | does not exist |
| `--pilot-v2-development --gate-check-only` | refuses, exit 4 |

OC curve at `tau_high = 0` (matches the charter to 1e-15):

| q | H1 | H2 | H3 | H1 count |
|---|---|---|---|---|
| 4 | 0.672222… | 0.974444… | 0.951111… | 605/900 |
| 6 | 0.651111… | 0.994444… | 0.985555… | 586/900 |
| 8 | **0.896666…** | 0.984444… | 0.962222… | **807/900** |

q=8 is **807/900**, i.e. *not* passing. H1 target remains 0.90. Eligible thresholds across all q: **0**.

---

## 2. What the score actually estimates

Three candidate estimands were traced through protocol and code:

- **E1** — mean over the fixed 16-bank fleet, `Ḡ₁₆`.
- **E2** — mean over the remaining deployment cohort, `Ḡ_deploy` (the `16−q` banks the policy acts on).
- **E3** — superpopulation expectation for a new bank.

### Findings

**`G_M`, `G_X`, `G_A`, `eta` are E3.** `d3b_environment.build_cell` computes them as expectations over
the k\* **mixture prior** (`sum(prior[k] · …)`), not over realized banks. These define the truth
strata and therefore the H1/H2/H3 denominators.

**`V(π_D3B)`, `V(K0)`, `V(oracle)` are E2.** `generate_d3b._eval_cell` iterates `drows` (the deployment
complement) and divides by `nb = len(dep)`. H4, H5 `ρ_A`, lifecycle utility and H\* all inherit this
denominator.

**`combined_score` is the pilot mean; `combined_lcb` uses the E3-form standard error.**
`d3_diagnostic.estimate_gx` returns `mean − 1.6448536… · √(s²/q)` — the i.i.d. superpopulation form,
with no finite-population correction and no complement term.

**E1 ≡ E3 numerically for the binding strata, but not universally.** `_assign_kstar` lays a
deterministic quota, so for `R_POSITIVE`/`R_NULL` the realized 16-bank composition equals the prior
exactly. For `R_WEAK` it does not: `round(0.6·16) = 10`, giving realized `0.625/0.375` against a prior
`0.6/0.4`. `LATENT_WEAK` is descriptive and enters no primary denominator, but the discrepancy is
real.

So the pipeline runs **three different populations at once**: strata on E3, the decision statistic on
the pilot, the value on E2, and the pilot cost on the q pilot banks.

---

## 3. Finite-population derivations (exactly verified)

For a fixed population `g₁…g_N`, `S² = Σ(gᵢ − Ḡ_N)²/(N−1)`, SRSWOR of size q:

**Pilot vs full fleet (E1):**

```
Var(ḡ_P − Ḡ_N) = (1 − q/N) · S²/q
```

**Pilot vs remaining deployment cohort (E2):** since `ḡ_D = (N·Ḡ_N − q·ḡ_P)/(N − q)`,

```
ḡ_P − ḡ_D   = N/(N−q) · (ḡ_P − Ḡ_N)
Var(ḡ_P − ḡ_D) = S² · (1/q + 1/(N−q))
```

Both closed forms were verified against **exhaustive enumeration of all C(16,q) samples** on three
populations (`match_E1`, `match_E2` true everywhere, tolerance 1e-12).

On the registered `R_POSITIVE` shape (8 gain-banks, 8 non-gain, `S² = 0.5333…`):

| q | Var(E1) | Var(E2) | naive `S²/q` | naive/E1 | naive/E2 |
|---|---|---|---|---|---|
| 4 | 0.05000000 | 0.08888889 | 0.06666667 | 1.3333 | **0.7500** |
| 6 | 0.02777778 | 0.07111111 | 0.04444444 | 1.6000 | **0.6250** |
| 8 | 0.01666667 | 0.06666667 | 0.03333333 | 2.0000 | **0.5000** |

The naive variance is **conservative for E1** and **anti-conservative for E2 at every q** — at q=8 it
is exactly **half** the correct variance for the decision-relevant target.

### 3.3 The i.i.d. premise is violated by construction

E3 would at least justify `s²/q` if the q per-bank terms were i.i.d. They are not. The registered
feature map sets `freq_bucket = f(own vote, ENTIRE pilot vote multiset)`. Holding a bank's **own vote
fixed at 0** and changing only its company:

| pilot vote multiset | freq_bucket | best_K | ood | resulting `gx` term |
|---|---|---|---|---|
| `[0,2,2,2]` | 0 | 2 | true | **0.000000** |
| `[0,1,2,2]` | 0 | 2 | true | **0.000000** |
| `[0,0,2,2]` | 1 | 0 | false | **0.034840** |
| `[0,0,0,2]` | 1 | 0 | false | 0.034840 |
| `[0,0,0,0]` | 1 | 0 | false | 0.034840 |

The same bank contributes either `0` or `0.03484` depending on the other banks. The terms are
**exchangeable but not independent**, so `s²/q` lacks a valid justification even as an E3 standard
error. (This coupling is also *why* a lone dissenting vote is treated as OOD and routed to K0 — the
behaviour is safe, but it is not i.i.d. sampling.)

---

## 4. Zero variance

When the pilot's per-bank terms coincide, `s² = 0 → SE = 0 → LCB = point estimate`. Verified:
`estimate_gx([0.02]*4) = {ghat_x: 0.02, se: 0.0, lcb: 0.02}`, and a single observation behaves
identically.

Exact probability of a degenerate SE on `LATENT_POSITIVE_ACTIONABLE` cells:

| q | P(SE = 0) | P(SE=0 ∧ actionable) | share of H1 via the SE=0 branch | P(actionable \| SE=0) |
|---|---|---|---|---|
| 4 | **0.347447** | 0.036738 | 5.33% | 0.1057 |
| 6 | 0.082477 | 0.003797 | 0.58% | 0.0460 |
| 8 | 0.096128 | 0.000175 | 0.02% | 0.0018 |

At q=4 **more than one third** of actionable cells produce a "95% lower confidence bound" that applies
no uncertainty discount at all — asserting, from 4 observed banks, zero uncertainty about 12
unobserved ones. For E2 the correct variance is `S²(1/q + 1/(N−q))`, which vanishes only if the
**whole fleet** is homogeneous. A zero *sample* variance is an estimate of `S²`, not a proof that
`S² = 0`; for an ACTIONABLE cell `S²` is in fact maximal (8 gain-banks, 8 non-gain).

The estimator is therefore capable of being **anti-conservative and over-conservative at once**:
anti-conservative on the degenerate branch (no discount, wrong target), over-conservative on
heterogeneous pilots relative to E1 (no FPC).

---

## 5. Exact enumeration of the registered environment

No new environment axis. Two exact nested layers, no sampling: (a) pilot k\* composition ~
multivariate hypergeometric on the fixed 8/8 fleet; (b) the pilot's survey votes ~ categorical under
the registered likelihood, collapsed to the exchangeable multiset. Total probability mass sums to 1.0
for every (stratum, q). Full table: `analysis/d3b_hypergeometric_score_mass_v1.csv`.

Critical composition (k = pilot banks whose optimum differs from K0 = 2):

| q | P(actionable) by k | critical k |
|---|---|---|
| 4 | k=0: 0.004, k=1: 0.074, **k=2: 0.902**, k=3: 0.992, k=4: 0.999 | **≥2 of 4** |
| 6 | k=2: 0.092, **k=3: 0.860**, k=4: 0.985, k=5: 0.999 | **≥3 of 6** |
| 8 | k=2: 0.135, **k=3: 0.867**, k=4: 0.986, k=5: 0.999 | **≥3 of 8** |

Analytic vs observed tuning H1:

| q | analytic | observed | difference | in SE units | within 3 SE |
|---|---|---|---|---|---|
| 4 | 0.689291 | 0.672222 | −0.017069 | −1.11 | yes |
| 6 | 0.659982 | 0.651111 | −0.008870 | −0.56 | yes |
| 8 | 0.904048 | 0.896667 | −0.007381 | −0.75 | yes |

**Decomposition of the difference.** The analytic model already contains pilot-composition
discreteness (hypergeometric), survey randomness (vote law), the value-model prediction (frozen
model replay) and the normal LCB rule. The residual −0.007 to −0.017 is consistent with **finite
calibration sample** alone (900 cells per stratum, all three within 1.2 SE). The non-monotonic dip at
q=6 is fully explained by discreteness: the required fraction is 2/4 = 50%, 3/6 = 50%, 3/8 = 37.5%.

Note that the analytic q=8 value is 0.904 — *above* 0.90 — while the realized tuning draw gave 0.8967.
This is **not** grounds to reclassify q=8: the preregistered rule evaluates the observed point rate,
and re-drawing or enlarging the tuning sample to obtain a different realization is prohibited.

---

## 6. Is `combined_lcb` a confidence bound or a classification feature?

**The protocol asserts both, and the implementation supports only the weaker one.**

*Coverage language exists.* Preregistration Theorem 3 (lines 193–198): "If the diagnostic starts
Safe-OPAL only when the actionable **lower confidence bound** exceeds the frozen threshold and
otherwise routes to `K0`, then, **when the simultaneous confidence band holds**, `V(π_D3B) ≥ V(K0) − ε`."
`d3b_diagnostic.decide` makes `combined_lcb > tau_high` the sole gate for `ACTIONABLE_OPPORTUNITY`.

*But no endpoint's validity actually rests on that coverage:*

- **H1/H2/H3** are operating characteristics estimated by exact binomial on independent calibration
  cells (`d3b_calibrate_v2._oc_at`, `PV2.cp_lower`). A miscalibrated per-cell bound changes the
  classifier, not the validity of its measured OC.
- **H4** explicitly forbids the substitution — preregistration lines 136–140: cohort paired bootstrap
  / maxT, "Per-bank independent LCBs may **not** stand in for the cohort guarantee."
- **Safe-K ε** comes from a cohort **simultaneous** band, `cohort_lcb = m − Z·z_simul·se` with
  `z_simul = 1 + log(n_policy_class)/4` (`d3_safe_k.py:8`, `evaluate_candidates`) — documented as
  "SIMULTANEOUS band over the finite policy class — never a per-bank independent LCB."

So Theorem 3's *conclusion* is carried by machinery that is sound, while its *antecedent* is written
in coverage language that `combined_lcb` does not satisfy for **any** of E1, E2 or E3 (no FPC for E1,
no complement term for E2, non-i.i.d. terms and degenerate SE for E3).

**Verdict: this is Case B in form and Case A in effect** — a genuine statistical contract defect,
because a registered safety theorem is stated in terms of a quantity that has no valid coverage
interpretation, even though no endpoint currently depends on that interpretation.

---

## 7. H1 q=8 boundary — NON-DECISIONAL

807/900 = **0.8966667**, difference vs target **−0.0033333**.

| statistic | value |
|---|---|
| one-sided 95% lower bound | 0.8784438 |
| two-sided 95% interval | [0.8749087, 0.9157847] |
| interval contains 0.90 | **yes** |
| one-sided lower bound reaches 0.90 | no |
| exact `P(X ≥ 807 \| p=0.90)` | 0.6559375 |

The result is **borderline**: the data are compatible with a true rate of 0.90. This changes nothing.
The preregistered tuning rule is a **point-rate** eligibility test; 0.8966667 < 0.90, so q=8 is
ineligible whatever the interval says. Rounding to 0.90, executing the lock, or enlarging tuning n to
reselect are all prohibited.

---

## 8. Safe-K, H4, H\* — denominator audit

Path: pilot score → ACTIONABLE/fallback → remaining deployment banks → `V(π_D3B)` → H4 NI →
lifecycle → H\*.

| question | finding |
|---|---|
| do pilot banks enter `V(π_D3B)`? | **no** — only `drows` (the complement) are valued |
| utility denominator | `nb = len(dep) = N − q` |
| K0 comparator population | same complement (paired, same banks) — consistent |
| when is pilot/diagnostic cost charged? | `diagnostic_cost_per_cell + pilot_cost_per_bank · q` |
| does H4 depend on the per-cell LCB? | **no** — paired bootstrap on cells actually routed to K0 |
| does Safe-K depend on the per-cell LCB? | **no** — cohort simultaneous band |
| does the denominator move with q? | **yes** — utility over `16−q`, cost over `q` |

**Classification of each finding:**

| finding | class |
|---|---|
| `G_A`/strata on the mixture prior (E3) while the policy acts on the complement (E2) | `STATISTICAL_CONTRACT_DEFECT` |
| `s²/q` used for a decision about the complement (anti-conservative, ratio 0.75→0.50) | `STATISTICAL_CONTRACT_DEFECT` |
| non-i.i.d. terms via `freq_bucket` coupling | `STATISTICAL_CONTRACT_DEFECT` |
| zero sample variance read as zero uncertainty at q<N | `STATISTICAL_CONTRACT_DEFECT` |
| pilot cost on q banks, utility over `16−q` banks | `STATISTICAL_CONTRACT_DEFECT` (mixed denominators) |
| Theorem 3 calling `combined_lcb` a "lower confidence bound" | `DOCUMENTATION_AMBIGUITY` → `VALID_BUT_REQUIRES_RENAMING` if the score is re-registered as a classification feature |
| `R_WEAK` quota quantization (0.625 vs 0.6) | `IMPLEMENTATION_DEFECT` (descriptive strata only) |
| H4 / Safe-K resting on invalid per-cell coverage | **not present** — both use cohort/simultaneous machinery |

Nothing was modified in response to any of these.

---

## 9. Method comparison — methodology only

`analysis/d3b_lcb_method_comparison_v1.csv` compares eight candidates (current normal LCB; FPC
interval for E1; remaining-cohort prediction bound for E2; exact hypergeometric/permutation; bounded
empirical-Bernstein; conformal risk control; sequential pilot with alpha spending; cost-aware
stopping) on target estimand, assumptions, small-sample validity, zero-variance handling, cohort-safety
support, data needs, and whether it constitutes a new protocol.

No method was evaluated for whether it would lift H1 above 0.90, and none is selected. Any such
calculation would be labelled `NON_EVIDENTIARY_METHOD_SENSITIVITY / NOT_FOR_MODEL_SELECTION`.

---

## 10. Verdict

```
D3B_ESTIMAND_AUDIT_FINDS_STATISTICAL_CONTRACT_DEFECT
```

Triggered by four of the charter's conditions: a bound named as covering while matching no target
estimand; full-fleet / deployment-complement / superpopulation mixing; zero variance read as zero
uncertainty at q<N; and inconsistent cost/utility denominators.

**This does not authorize a D3B corrective.** Replacing the estimator is a **new preregistered
methodological study** (e.g. OPAL-S2 / D4). It may not be selected using the present tuning results,
and the current calibration may not be re-run under a new estimator.

The author must first choose the registered estimand — **E1**, **E2**, or **E3** — for the diagnostic
score. The audit does not choose on the author's behalf. On the evidence here, E2 is the quantity the
routing decision actually concerns, but that determination is the author's.

The current `D3B_DEPLOYMENT_MATCHED_DIAGNOSTIC_NOT_FEASIBLE` remains scientifically interpretable and
is **not** overturned: under an unbiased pilot of q ≤ 8 of 16 banks, the registered scoring rule does
not reach H1 ≥ 0.90 while holding H2 and H3, and the analytic enumeration reproduces that outcome
from first principles. Correcting the estimand would change the *rule*, not rescue the present run.
