# OPAL-S2 / D4 — Finite-Campaign Adaptive-Pilot Boundary Study

**Study id:** `OPAL_S2_D4_FINITE_CAMPAIGN`  
**Document role:** `FROZEN_DESIGN_IMPLEMENTATION_AUTHORISED_NOT_YET_RUNNABLE`  
**Status:** `AUTHOR_DIRECTED_DESIGN_FREEZE_2026_07_24`  
**Approval basis:** the author's explicit instruction in the Codex task to complete and freeze the
six pre-implementation design items. No handwritten or named signature is fabricated.  
**Scientific role:** new methodological study; not a D3B corrective, continuation, replacement
analysis, or confirmatory rerun.

This document fixes the scientific object before new model code. The exact-coverage certificate,
observation/value contract, final pilot-look grid, risk allocation, campaign-cost contract, and
power/compute report were completed without running the scientific pipeline. Implementation may now
begin, but calibration and evaluation remain prohibited until the implementation fixtures,
validator invariants, tests, and run gate are complete.

---

## 0. Frozen provenance and non-overclaiming boundary

The following D3B findings remain frozen:

1. `D3B_DEPLOYMENT_MATCHED_DIAGNOSTIC_NOT_FEASIBLE`;
2. under the **registered D3B score rule** and unbiased deployment-matched pilots
   `q ∈ {4,6,8}`, no threshold simultaneously met H1/H2/H3;
3. q=8 produced 807/900 = 0.896667 actionable sensitivity against a point target of 0.90 and remains
   ineligible;
4. the D3B finite-population audit found that `combined_lcb` has no valid confidence-bound
   interpretation for the population actually acted upon;
5. no official deployment-isomorphic D3B evaluation was authorised or generated.

The correct frozen statement is:

> `D3B_REGISTERED_DIAGNOSTIC_NOT_FEASIBLE_AT_PILOT_LEQ_8`.

It is **not** evidence that every diagnostic, every valid finite-population procedure, or every pilot
size is impossible. D3B outputs may be used only as labelled planning inputs for conservative power
and compute calculations. They may not be used to select the S2 estimator, pilot-look grid,
thresholds, costs, or a favourable environment.

Primary provenance:

- `protocol/OPAL_S_G3_D3B_FINITE_POPULATION_ESTIMAND_AUDIT_V1.md`;
- `governance/D3B_FINITE_POPULATION_ESTIMAND_AUDIT_V1.json`;
- `outputs/opal_s_g3_d3b_pilot_calibration_v2`;
- `governance/D3B_INVALID_IMPLEMENTATION_PILOT_CALIBRATION_MISMATCH_MANIFEST.json`.

---

## 1. Decision timeline and independent unit

The independent unit is a **finite experimental campaign** of `N` banks/samples. The reference
simulated design uses `N=16`; external validation may use another N only if N and the conversion of
costs and utilities are frozen before outcomes are examined.

For a campaign:

1. a baseline action `K0` is frozen before the campaign;
2. an outcome-independent, replayable sampling design selects pilot banks without replacement;
3. pilot information arrives sequentially at registered looks `q ∈ Q`;
4. at a stopping time `T`, the policy either:
   - safely abstains and assigns `K0` to the remaining cohort, or
   - deploys a learned capacity policy to the remaining cohort;
5. every pilot, latency, information, probe, resource, and opportunity cost is charged;
6. inference and value are evaluated on the same campaign population and time ordering.

The pilot membership rule may depend only on identifiers and frozen randomisation. It may not use
latent class, truth stratum, survey value, model prediction, action, cost outcome, or evaluation
outcome.

---

## 2. Primary estimand: deployment-complement net campaign value

Let:

- `P_q` be the q pilot banks;
- `D_q` be the remaining deployment complement, `|D_q| = N-q`;
- `I_q` be exactly the observable information available after q pilots;
- `π_q(I_q)` be the deployable policy for `D_q`;
- `K0` be the frozen baseline;
- `U_i(a)` be bank i's utility under action a;
- `C_info,total(q)` be the total pilot, diagnostic, resource, latency, probe, and foregone-baseline
  opportunity cost attributable to acquiring `I_q`.

The decision-relevant actionable opportunity is:

```text
G_A,D(q, I_q)
  = E[ mean_{i∈D_q}{U_i(π_q(I_q)) - U_i(K0)} | I_q ].
```

The **primary adoption estimand**, on a fixed original-campaign denominator, is:

```text
Δ_campaign(q, I_q)
  = ((N-q)/N) * G_A,D(q, I_q) - C_info,total(q)/N.
```

This is E2: value for the remaining deployment cohort, normalised to the original N-bank campaign.
It prevents q from silently changing the utility unit.

### 2.1 Required cost identity

The frozen operational cost is `C_info,total(q)=0.1+0.5q`. The 0.5 all-inclusive pilot amount
absorbs resource, setup/decision, latency, and information-acquisition operations; the 0.1 amount is
the fixed campaign diagnostic cost. Pilot banks remain on K0, so their baseline utility cancels,
while `(N-q)/N` already limits adaptive gain to the deployment complement. Action costs remain in
U. Shared model cost is excluded from operational Delta and enters lifecycle reporting only.
The complete no-double-count rules are in `protocol/OPAL_S2_D4_CAMPAIGN_COST_CONTRACT_V1.md`.

### 2.2 Secondary estimands

- **E1 fixed-fleet mean:** descriptive finite-campaign mechanism quantity only.
- **E3 superpopulation mean:** cross-campaign transport/mechanism quantity only.
- Neither E1 nor E3 may replace `Δ_campaign` in the primary deployment decision.

---

## 3. Oracle truth and q-indexed strata

For evaluation only, define on the realised deployment complement:

```text
G_M,D(q) = mean_{i∈D_q}{U_i(π_oracle) - U_i(K0)}
G_A,D(q) = gross operational value attainable on D_q using the legal information I_q,
           before charging information-acquisition costs
η_D(q)   = G_A,D(q) / G_M,D(q), when G_M,D(q) > 0.
```

Truth is therefore indexed by q. Changing q changes both the information and the remaining
population; this is a feature of the scientific problem, not a nuisance to suppress.

Information-acquisition costs enter `Δ_campaign` exactly once through `C_info,total(q)`; they do not
also enter `G_A,D`. Action-dependent operating costs already embedded in `U_i(a)` remain in
`G_A,D` and must not be copied into `C_info,total(q)`.

The frozen truth-band comparability anchors are `g0=0.005`, `g1=0.020`, `η≤0.20`, and `η≥0.60`.
They were inherited prospectively and are evaluated on the realised q-specific complement.

Truth construction may use latent variables only in simulation/evaluation labels. No deployable
score, stopping rule, or cost decision may consume them.

Realised composition, rather than an ideal prior proportion, defines finite-campaign truth. This
eliminates the D3B `LATENT_WEAK` 0.60-prior versus 10/16=0.625 realised-quota discrepancy.

---

## 4. Observation model: finite population plus noisy categorical survey

The observed pilot signal is not assumed to reveal latent `k*`. Let:

- `M=(M_1,…,M_J)` be the fixed but unknown finite-campaign latent composition, `ΣM_j=N`;
- `H_q` be the latent composition drawn into the q-bank pilot;
- `S_q` be the observed categorical pilot survey;
- `Θ` parameterise the survey/measurement channel
  `P(S=s | k*=j, context; Θ)`.

The exact finite-population likelihood is:

```text
P(S_q | M, Θ)
  = Σ_h P(H_q=h | M,N,q)_multivariate-hypergeometric
        × P(S_q | H_q=h, Θ).
```

Plain hypergeometric inversion of observed survey labels is prohibited unless the survey is proved
to reveal latent class without error. D3B's noisy votes cannot be treated as observed `k*`.

### 4.1 Observation-channel uncertainty

For the primary simulator study, `Θ` is known by design:

```text
P(S=s|k*=k,p)=p I(s=k)+(1-p)/3,
p∈{0.70,0.80,0.92}.
```

The source, value table, allowed information, and external-transport limitation are frozen in
`protocol/OPAL_S2_D4_OBSERVATION_VALUE_CONTRACT_V1.md`. External validation must instead estimate
Θ on an independent calibration population and propagate a simultaneous confidence set; it may not
inherit the simulator's known-channel claim.

---

## 5. Registered inference family

The frozen primary inference family is **exact finite-population likelihood/test inversion with
measurement error**, selected for mathematical validity rather than its performance on D3B.

At each registered q:

1. invert exact tests for M and an exact conditional prediction set for realised H_q, using the
   known registered Θ, to obtain a pair set `C_q`;
2. map every admissible `(M,H_q)` to complement `R_q=M-H_q` and its value under each legal action;
3. define the lower confidence bound:

```text
LCB_Δ(q)
  = inf_{(M,H_q)∈C_q} Δ_campaign(q, I_q; M,H_q).
```

The bound must remain non-degenerate when all observed pilot values coincide, unless the finite
campaign is fully enumerated or the observation model logically identifies the entire campaign.

### 5.1 Proof-before-code gate

The design supplement `design/opal_s2_d4_exact_coverage_certificate_v1.json` exhaustively verifies:

- finite-sample coverage for every registered finite composition;
- coverage under every admissible `Θ`;
- correct treatment of sampling without replacement;
- validity under the registered sequential looks;
- non-degeneracy at zero sample variance;
- correct campaign-value and cost units.

It enumerates all 153 finite compositions for every q and registered channel p. The minimum observed
pair coverage is 0.9973927735 against a required 0.9971428571 per look, and the frozen union-bound
sequential coverage is at least 0.98. No sample-variance estimate is used. Any replacement method
would require a new prospective protocol and may not be selected because it improves H1.

---

## 6. Sequential pilot and anytime safety

The frozen look set is:

```text
Q = {2,4,6,8,10,12,14},  N=16.
```

`q=N` is prohibited because the deployment complement would be empty.

At each look:

- if `LCB_Δ(q) > 0` and the separate policy-safety gate passes, deploy the active policy;
- if an exact futility condition proves that no later registered look can become economically
  feasible under the remaining cost budget, stop and use `K0`;
- otherwise continue to the next registered look;
- at the final look, unresolved/indeterminate campaigns route to `K0`.

Repeated looks require an anytime-valid confidence sequence or a frozen alpha-spending schedule.
Pointwise 95% intervals reused at multiple looks are prohibited.

The familywise error budget is 0.05: 0.020 for joint finite-composition/pilot-sequence coverage,
0.015 for H1/H2/H3 over seven q values, and 0.015 for net value/safety over seven q values. The
primary value function is known by design and receives zero nuisance alpha. Full spending and
multiplicity are frozen in `protocol/OPAL_S2_D4_SEQUENTIAL_RISK_CONTRACT_V1.md`.

---

## 7. Feasibility is a set, not an assumed monotone threshold

D3B demonstrated non-monotone operating characteristics across q. S2 therefore makes no monotonicity
assumption.

Define:

```text
Q_OC =
  {q ∈ Q:
      H1(q) ≥ S_min,
      H2(q) ≥ Sp_min,
      H3(q) ≥ A_min}

Q_net =
  {q ∈ Q:
      simultaneous LCB of E[Δ_campaign(q,I_q)] > 0}

Q_adopt = Q_OC ∩ Q_net.
```

Only when a set is nonempty may its minimum be reported:

```text
q*_OC    = min Q_OC
q*_adopt = min Q_adopt.
```

All q values and simultaneous uncertainty are reported even when a minimum exists. A disconnected
feasible set is valid and must not be replaced by a smooth monotone curve.

If `Q_OC` is empty, report `NO_OC_FEASIBLE_PILOT_SIZE_IN_REGISTERED_Q`.  
If `Q_OC` is nonempty but `Q_adopt` is empty, report
`DIAGNOSTICALLY_FEASIBLE_BUT_NOT_ECONOMICALLY_ADOPTABLE`.  
Neither outcome permits post-hoc q additions or relaxed targets.

---

## 8. Primary scientific objectives

The new study is an estimation/boundary study, not a wager that a complex policy must win.

### P1 — Finite-sample validity

Demonstrate simultaneous coverage of the registered E2/campaign lower bound over the frozen
composition and observation-channel design space. Significant undercoverage is a primary failure.

### P2 — OC-feasibility set

Estimate `Q_OC` with simultaneous confidence bands for:

- actionable sensitivity H1;
- null safe-specificity H2;
- nonactionable safe-abstention H3.

The frozen comparability targets are 0.90/0.95/0.95. Exact one-sided Clopper–Pearson bounds use
alpha `0.015/(3×7)`. Targets were frozen before S2 outcomes and may not be changed after development.

### P3 — Economic adoption set

Estimate `Q_net`, `Q_adopt`, and the campaign-normalised net-value curve, including all pilot and
opportunity costs.

### P4 — Sequential safety

Estimate the probability and magnitude of harm relative to `K0` under the stopping rule, with an
anytime-valid simultaneous guarantee directly on `Δ_campaign`.

### P5 — Information recovery

On campaigns with positive oracle deployment-complement headroom, estimate:

```text
ρ_D(q) =
  Δ_campaign(q) /
  Δ_campaign,oracle(q)
```

only where the denominator clears a registered headroom gate. Undefined ratios remain in the
primary reporting table with conservative status; they are never deleted.

The one-sided directions, zero net-value/safety margin, family membership, and Bonferroni
multiplicity are frozen by the risk contract. P1–P5 become active only when the future run gate
confirms an implementation exactly matches these contracts.

---

## 9. Frozen safety theorem

Theorem:

> Let T be a stopping time over the frozen look set Q. If the joint confidence process covers every
> finite-campaign composition, observation-channel parameter, and learned value nuisance with
> probability at least `1-α`, and the active policy is selected only when the worst-case
> campaign-normalised incremental value exceeds zero, then
>
> `P{Δ_campaign(T,I_T) ≥ 0} ≥ 1-α`.

**Proof.** For each frozen look q, the exact construction covers the finite campaign composition M
and realised pilot composition H_q. Thus it covers the realised complement `R_q=M-H_q` and its
costed `Delta_campaign`. Bonferroni spending over all q makes this simultaneous with probability at
least `1-alpha_composition`. On that event the infimum over the covered pair set is no greater than
the realised `Delta_campaign`; therefore a strictly positive infimum implies nonnegative realised
value at any stopping time T. The separate OC and net/safety families are also simultaneous over
their registered selections. A union bound gives total failure probability at most 0.05. The first
part is design-based over pilot sampling and channel noise conditional on a fixed finite campaign;
the OC/net evaluation adds independent campaign sampling. Pilot acquisition cost is present through
`C_info,total(q)` before the infimum. No iid per-bank normal approximation or sample variance is
used. ∎

---

## 10. Multiplicity and selection

The final protocol must control:

1. multiple q looks;
2. multiple OC endpoints;
3. selection of `Q_OC` and `Q_adopt`;
4. learned nuisance/value models;
5. any mechanistic secondary family.

Required principles:

- simultaneous bands before q selection;
- no ordinary pointwise intervals after selecting a favourable q;
- no deleting empty/undefined endpoints;
- no treating a significant adverse result as inconclusive;
- no reusing development cells in internal validation;
- no using D3B tuning cells as S2 evaluation cells.

The numeric multiplicity table is frozen in
`governance/OPAL_S2_D4_SEQUENTIAL_RISK_CONTRACT_V1.json`.

---

## 11. Development, validation, and stopping governance

Frozen maximum:

- design/proof phase: no scientific data generation;
- development iteration 1: observation-channel and exact-inference calibration;
- development iteration 2: sequential stopping/value-policy calibration;
- one independent internal validation;
- one confirmatory evaluation;
- one external minimum-claim validation.

D2/D3B may contribute frozen variance/range inputs to power planning only, labelled
`HISTORICAL_PLANNING_INPUT_NOT_EVIDENCE`.

Mandatory stopping:

- coverage proof fails → no implementation;
- power or compute cap infeasible → `DESIGN_NOT_FEASIBLE`;
- development `Q_OC` empty → freeze boundary result; no target/q changes;
- internal-validation P1 or safety failure → no confirmatory deployment claim;
- `Q_adopt` empty → report no economically adoptable pilot size;
- confirmatory failure → no S2 corrective rerun.

---

## 12. External validation

Minimum external claim:

> In a finite experimental campaign, an information-limited policy can quantify when the available
> pilot evidence is sufficient to justify changing the remaining-cohort action, while otherwise
> safely retaining the baseline.

Priority:

1. facility shadow/pilot with registered pilot randomisation and observation propensities;
2. Causal Chambers or another real-dynamics benchmark with campaign grouping;
3. beamline logs for descriptive transport only when propensity and time ordering are unavailable.

External data may validate coverage, abstention, and cost accounting without requiring superiority.

---

## 13. Design-freeze and implementation gates

The exact proof/certificate, observation/value contract, q/risk contract, campaign-cost contract,
primary family/multiplicity, power/assurance calculation, compute/storage plan, and author-directed
freeze are complete. Their hashes are bound by the design-freeze manifest.

Implementation is authorised. Before any calibration or evaluation run, implementation must still
add and pass:

1. frozen simulation fixtures covering null, positive-actionable, nonactionable, transition, and
   registered channel cases;
2. validator invariants for estimand, information set, denominator, time order, exact-set coverage,
   costs, hashes, and CRN replay;
3. behaviour/integration tests and a smoke gate;
4. a runner that refuses stale contracts or unapproved phases.

Current permissions are:

```text
implementation_permitted = true
calibration_permitted = false
evaluation_permitted = false
```

No `.sh` run command is authorised by the design freeze alone.
