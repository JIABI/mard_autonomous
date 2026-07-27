# OPAL-S / G3-D3 — Opportunity-aware Safe OPAL: Preregistration (DRAFT for author review)

Status: DRAFT — NOT frozen. This document may reach at most
`READY_FOR_AUTHOR_SELECTION_OF_D3_DESIGN_INPUTS`. It becomes a frozen bundle ONLY after the
author has selected, on scientific/facility grounds, every threshold and margin that is `null`
in the JSON mirror, and only after the ordered preconditions of §0 complete. No formal D3
generator, Safe-K policy, Safe-Probe deployment policy, reducer, validator, or experiment code
may be written before freeze. Machine-readable mirror: `config/opal_s_g3_d3.template.json`
(`schema_version = opal_s_g3_d3_prereg_template_2`).

Identity: OPAL-S is a NEW preregistered study, not an amendment to D2. All v21/G2/D2
forbidden-fix rules carry forward verbatim (no post-outcome threshold changes, no
rerun-until-pass, no relabeling phases, no modification of frozen outputs, shrink-only
amendments). A distinct additional rule for OPAL-S: **no scientific threshold may be chosen by
what is easy to power.** Power analysis checks whether an author-chosen scientific threshold is
*feasible*; it never selects the threshold.

Lineage: v21 (gate) → G2 (fixed-8 qualifier) → G3-D2 v3/v4 (full OPAL) — three architectures
producing the same signature (oracle K=2 majority, ghost K=1 class, probes rarely change
actions, experts collapse to global). D3's premise: this signature is a HYPOTHESISED PROPERTY OF
THE ENVIRONMENT (low routing opportunity), and a deployable system must diagnose it, degrade
safely under it, and exploit opportunity where it exists. Whether D2-v4 is actually a null-
opportunity environment is decided by the §2.4 adjudication, not assumed here.

## 0. Preconditions and correct ordering (must complete BEFORE any D3 freeze)

Four independent preconditions:

- **P1 — D2-v4 mechanical repair.** The probe gross-maximum initialisation, the multiplicity-
  family bug, the status semantics (significant adverse result = FAIL, not INCONCLUSIVE), and the
  reducer/validator rerun all PASS on the frozen D2-v4 raw. The 7 GB raw generation is NOT
  regenerated.
- **P2 — C2 v3→v4 flip decomposition + provenance corrigendum.** The four §7 contrasts are
  computed where computable; the erroneous manifest is NOT silently overwritten — the original
  manifest hash is preserved and a provenance corrigendum records the V1→V2 contract-path label
  fix and the gate.phase correction.
- **P3 — D2-v4 five-category separated-hash freeze** (raw, summaries, reports, config, code
  tree). D3 may cite but NEVER modify or re-select these results.
- **P4 — D3 design-stage power/feasibility analysis + AUTHOR scientific-threshold selection +
  design-bundle freeze.** The power analysis (§11) is design-only; the author then selects
  every scientific threshold/margin on scientific/facility grounds; only then is the bundle
  hashed.

Correct ordering (this document enforces it; steps may not be reordered to make a later step
easier):

1. Revise this preregistration and its JSON mirror.
2. Run the design-only power/feasibility analysis (§11, §D-tooling).
3. Author selects thresholds/margins (`g0, g1, ε_max, ρ_min, S_min, Sp_min, τ policy inputs,
   r_max, exploration inputs, H interval …`) on scientific/facility grounds.
4. Complete the D2-v4 mechanical repair (P1), the C2 decomposition + provenance corrigendum
   (P2), the §2.4 negative-control adjudication, and the P3 freeze.
5. Freeze the D3 preregistration bundle (this doc + JSON + power report + hashes).
6. ONLY after freeze may formal D3 experimental code be written and run.

**Development iteration definition (governance).** A *development iteration* is ONE pre-hashed,
non-partially-restartable, complete calibration/pilot-design batch executed with the D3
generator once it exists post-freeze. It is NOT one Monte-Carlo replicate inside such a batch,
and it is NOT a design-only analytic power calculation (which is unlimited and never counts). A
complete batch that uses the generator to calibrate the diagnostic threshold or to calibrate the
pilot design counts as one iteration. At most **two** development iterations are permitted; each
must record an input hash, a seed registry, an output hash, and an explicit stop reason.

**Pre-freeze code policy.** Forbidden before freeze: any formal *experimental* code (D3
generator, Safe-K / Safe-Probe deployment policy, reducer, validator, full experiment). Allowed
before freeze: isolated *design-only* tooling — analytic/simulated power calculation,
preregistration schema validation, deterministic consistency tests, and read-only extraction of
D2 variance/provenance. Design-only tooling MUST NOT implement or call any final OPAL-S policy,
and MUST live in an isolated `design/` directory that the (future) formal D3 runner never
imports.

## 1. Scientific object and primary claims

OPAL-S = a three-stage deployable system: (1) a costed pilot DIAGNOSTIC estimates routing
opportunity; (2) if opportunity is insufficient or undetermined, the system deploys the
fixed-capacity baseline (safe fallback); (3) if opportunity is sufficient, it deploys Safe-K
(LCB-gated deviation from the fixed baseline) with Safe-Probe (action-change-gated information
purchase).

Registered primary claims (each has an EXPLICIT direction; evaluated on the confirmatory tier
only):

- **PC1 — Diagnostic validity (multi-endpoint operating-characteristic gate).** The opportunity
  diagnostic meets ALL of the registered §3 operating characteristics on held-out generator
  truth. Directional per endpoint (sensitivity ≥ S_min, safe-routing specificity ≥ Sp_min,
  false-positive rate ≤ F_max, missed-opportunity rate ≤ M_max).
- **PC2 — Safe fallback (one-sided non-inferiority).** In the NULL stratum,
  V(Safe-OPAL) − V(K0) is non-inferior to 0 at margin −ε_max: the cohort-level simultaneous
  lower bound ≥ −ε_max AND the registered theorem bound ε_registry ≤ ε_max (§4). One-sided.
- **PC3 — Opportunity recovery (one-sided recovery-superiority over a floor).** In the POSITIVE
  stratum, restricted to cells passing the §8 denominator gate, the recovered-fraction lower
  confidence bound exceeds the registered floor ρ_min. One-sided.
- **PC4 — Cost-aware adoption (PRIMARY ESTIMATION OBJECTIVE, default).** The staged-vs-direct
  adoption boundary H*(φ, G_M, pilot size) is estimated with simultaneous bands and a
  preregistered precision forecast (§11). By default PC4 is an estimation objective and does NOT
  enter the F1 claim gate (§10). It becomes a falsifiable hypothesis only if the author registers
  the §B11 criteria before freeze.

Secondary/mechanistic (F2): C2 four-way decomposition (§7); MoE activation pattern (E=0 is a
valid output); probe action-change mechanism; friction-response slope.

Non-claims: no "full OPAL is universally best"; no real-facility monetary break-even; no
prospective-deployment claim; the external layer supports only the §12 minimum claim.

## 2. Opportunity quantities, truth strata, and D2-v4 adjudication

### 2.1 Formal definitions (common to truth, oracle, and D3)

- **Population.** The registered (AXIS-R × AXIS-T) grid of mechanism cells (§6); the independent
  sampling / cluster unit is the **mechanism cell / fleet replicate**, NOT a bank within a cell.
  Bank-level quantities are aggregated to the cell before inference.
- **Value / utility scale.** Operational utility in the D2 v4 cost contract units
  (success_value = 1.0; utility = value·success − operational_resource_cost). Every quantity
  below is on this single scale. Where lifecycle utility is used it is stated explicitly and the
  shared-cost / H convention is the D2 v4 convention.
- **Baseline K0.** The cross-fitted global best fixed capacity, K0 = argmax_k V̂(k) on the
  calibration fold (§4). K0 is a member of the oracle routing action class.
- **Oracle routing action class.** The finite set of per-cell capacity actions the oracle may
  choose from; it NESTS {deploy K0 everywhere}. Fixed pre-freeze.
- **Available information.** X = pre-commitment survey information; Z_q = probe-q result.
- **Cost inclusion.** Operational quantities exclude shared model R&D; lifecycle quantities add
  shared training/characterisation/H per the D2 v4 contract. Each opportunity quantity below is
  reported on BOTH scales where the cost enters.

Truth / oracle quantities (simulator truth only; deterministic replay):

    G_M   = V(oracle routing over the full action class) − V(K0)          [truth only]
    G_X   = V(oracle routing using only X)              − V(K0)           [truth only]
    G_XZ  = V(oracle routing using X and purchased Z_q) − V(K0)           [truth only]

Estimable analogues (Ĝ_X, Ω̂) use pilot-cohort data with known exploration propensities (§5, §9).

### 2.2 Gross vs net opportunity (probe option value)

Per candidate probe q, the GROSS (raw) per-probe opportunity is

    Ω_q^raw = V(mandatory post-probe action) − V(pre-probe action) − c_q − c_latency

**Ω_q^raw MAY BE NEGATIVE** (an individual probe can destroy value net of its cost/latency). The
optimised NET option value includes the explicit `no_probe` choice:

    Ω*  = max{ 0 , max_q Ω_q^raw }

**Only Ω\*, which contains the `no_probe` option, is guaranteed non-negative.** Any claim of
non-negativity attaches to Ω\*, never to Ω_q^raw or to max_q Ω_q^raw without the 0 floor.

### 2.3 Monotonicity identity (truth/oracle only)

    0 ≤ G_X ≤ G_XZ ≤ G_M

is a registered identity of the SIMULATOR TRUTH / ORACLE only, and holds only under: (i) nested
action classes; (ii) the no-information / no-probe action is retained in every class; (iii)
identical utility and cost scale across the three quantities; (iv) identical population; (v) a
preregistered numerical tolerance `tol_identity`. On **estimators**, a slight violation is
reported as a sampling diagnostic (finite-sample noise), NOT automatically a simulator bug. The
identity is fail-closed only when the deterministic TRUTH/ORACLE replay violates it beyond
`tol_identity`.

### 2.4 Truth strata and D2-v4 adjudication (identity NOT prejudged)

Truth strata by generator truth (boundaries g0 < g1 are AUTHOR-selected on scientific/facility
grounds, §11/§B4, before any D3 run):

- NULL:     G_M < g0
- WEAK:     g0 ≤ G_M < g1
- POSITIVE: G_M ≥ g1

OC pass criteria (§3) are BINDING on NULL and POSITIVE only; WEAK results are descriptive.

D2-v4 has been ADJUDICATED by the formal capacity-routing G_M (cell-balanced operational, CI-based, paired cell bootstrap): point 0.0199, simultaneous CI [0.0173, 0.0228], which STRADDLES g1=0.020 -> stratum **INDETERMINATE_BOUNDARY_UNCERTAINTY**, so it freezes as `D2_V4_FROZEN_LEGACY_EVIDENCE_GM_INDETERMINATE` (legacy evidence, NOT a null/negative control; the point-only classification would have said WEAK but the CI does not confidently place it). The adjudication rule was: It is
**not** called a negative/null control until adjudicated by the following rule, which uses the
IDENTICAL G_M definition as D3 (best fixed K in the oracle action class; same utility, cost,
population, CRN):

- if G_M < g0  → freeze as the NULL exemplar;
- if g0 ≤ G_M < g1 → freeze as a WEAK exemplar (descriptive only);
- if G_M ≥ g1  → it is NOT a negative/null control; freeze in its actual stratum.

Under every outcome, D2-v4 is neither deleted nor rerun. The D2-v4 `11_oracle_gap_summary.csv`
cell-balanced information-oracle regret (≈0.0202 operational on the full development data,
simultaneous [0.0172, 0.0232]) is provided read-only as a *provenance* anchor for the adjudication
step; it is NOT used to choose g0/g1.

## 3. Opportunity diagnostic: operating characteristics (registered schema)

The deployable diagnostic uses ONLY pilot-cohort data (§9 pricing): Ĝ_X, Ω̂ and their
uncertainty. The decision rule (thresholds on LCB/UCB of Ĝ_X, Ω̂) is trained and FROZEN on
INDEPENDENT calibration simulations before the confirmatory tier; it may never be adjusted on
the final phase diagram. Diagnostic states: OPPORTUNITY / NO_OPPORTUNITY / INDETERMINATE.

**Independent unit** for every OC below is the mechanism cell / fleet replicate. **WEAK** cells
are excluded from all binding OC (descriptive only).

INDETERMINATE handling (registered):

- Deployment routing: INDETERMINATE → fixed-K0 (conservative).
- **Sensitivity** counts only `OPPORTUNITY` as a success in the POSITIVE stratum; INDETERMINATE
  is a MISS.
- **Safe-routing specificity** (the deployment-relevant endpoint) counts `NO_OPPORTUNITY` OR
  `INDETERMINATE` as safe in the NULL stratum (both route to fixed-K0).
- **Strict three-state specificity** is ALSO reported, where only `NO_OPPORTUNITY` is correct;
  it is a diagnostic, not a binding endpoint by itself.

Because the diagnostic is three-state, the false-positive and missed-opportunity rates are
ARITHMETIC COMPLEMENTS of the two binding rates — they are NOT independent hypotheses and are NOT
re-counted in the F1 Holm gate. Only TWO diagnostic endpoints enter F1 (author values 2026-07-23:
S_min = 0.90, Sp_min = 0.95):

| F1 diagnostic endpoint | Definition | Registered limit | Test |
|---|---|---|---|
| H1 Sensitivity | P(diagnostic = OPPORTUNITY \| POSITIVE) | ≥ S_min = 0.90 | one-sided exact CP |
| H2 Safe-routing specificity | P(diagnostic ∈ {NO_OPPORTUNITY, INDETERMINATE} \| NULL) | ≥ Sp_min = 0.95 | one-sided exact CP |

Derived consistency reports (NOT F1 hypotheses; F3 descriptive):

    FPR = P(OPPORTUNITY | NULL)         = 1 − safe-routing specificity  ≤ 1 − Sp_min = 0.05
    MOR = P(not OPPORTUNITY | POSITIVE) = 1 − sensitivity               ≤ 1 − S_min  = 0.10

The validator checks the arithmetic identities FPR = 1 − Sp̂ and MOR = 1 − Ŝ; it never forms a
second, duplicate p-value for them. Required cell counts n per stratum derive from the one-sided
exact-binomial assurance calculation in the power report. Any quantity of the form `P(truly NULL | OPPORTUNITY call)` is
**prevalence-dependent** and, if reported at all, is labelled a descriptive PPV / false-omission
diagnostic at a FIXED, registered NULL/POSITIVE sampling prevalence — it is never presented as an
inherent operating characteristic and never enters a binding endpoint.

## 4. Safe-K: safe deviation from the fixed baseline (theorem + assumptions)

    K0 = argmax_k V̂(k)   (cross-fitted, calibration fold; K0 ∈ oracle action class)
    Π_switch = { π_τ : deviate from K0 for cell x only if LCB_α[τ_k(x)] > τ },
    τ_k(x) = V(k|x) − V(K0|x)

A SINGLE global threshold τ is selected on an independent calibration fold and frozen. The
guarantee is COHORT-LEVEL via a simultaneous lower confidence band over the FINITE, pre-freeze-
enumerated policy class Π_switch:

    P[ V(π̂_safe) ≥ V(K0) − ε ] ≥ 1 − α.

**Three distinct ε quantities (do not conflate):**

1. **ε_max** — the fixed confirmatory safety tolerance. AUTHOR-selected on scientific/facility
   grounds before freeze; the maximum acceptable fallback harm.
2. **ε_registry(τ, α, r_max) = r_max · δ_harm(τ, α)** — the preregistered *theorem* bound, where
   `r_max` is a switch-rate cap FIXED before freeze and δ_harm is the registered per-deviation
   harm bound implied by the simultaneous band. This bound is what PC2 must satisfy.
3. **ε_realized = r_switch,UCB · δ_harm(τ, α)** — a post-hoc REPORTABLE tighter bound, where
   `r_switch,UCB` is a one-sided/simultaneous UPPER confidence bound on the realised switch rate
   (never the raw realised rate). It may be reported but MUST NOT relax any decision threshold.

**PC2 SUPPORT requires BOTH:** the cohort-level effect lower bound ≥ −ε_max AND
ε_registry(τ, α, r_max) ≤ ε_max. A higher observed switch rate can NEVER auto-loosen the NI
margin (that is the whole point of fixing r_max and ε_max pre-freeze).

Assumptions (state in the theorem): bounded outcomes; cross-fitting independence; strict
separation of K0 selection / policy training / τ calibration / evaluation folds; finite
enumerated policy class; simultaneous-band validity (bootstrap maxT or union bound — fixed in the
power report). K0 selection, policy training, τ calibration, and evaluation use DISJOINT
folds/seeds; how K0 is frozen and migrated across stages is stated explicitly. Per-bank
independent LCBs WITHOUT the simultaneous construction are FORBIDDEN as a basis for PC2. Expected
NULL-stratum behaviour: near-zero switch rate. MoE remains an increment-only layer; E=0 /
GLOBAL_ONLY is a normal, reportable output.

## 5. Safe-Probe: forced exploration + action-change gate

Purchase gate (deployment): buy probe q only if BOTH
    P̂(probe changes action | X) ≥ p_min   AND
    LCB[ V(K_after) − V(K_before) − c_q − c_latency ] > 0.

The action-change model CANNOT be trained from D2 data (10 purchases / 2 changes on the full run;
the realised probe gain is CONSISTENT_WITH_ZERO, point ≈ −0.00053). Three DISJOINT data roles
(never mixed):

- **development calibration exploration data** — trains the action-change and net-gain models;
- **staged-deployment costed pilot** — the priced pilot cohort in ARM-STAGED (§9);
- **confirmatory policy-evaluation data** — scores the frozen policy.

Registered forced-exploration design:

1. Stratified randomised forced exploration; every eligible bank has a KNOWN propensity with a
   positive registered lower bound `propensity_floor`.
2. The action-change model (Bernoulli) and the net-gain model (continuous, bounded) are both fit
   on exploration data; policy evaluation uses independent folds/seeds.
3. The power calculation (§11) OUTPUTS the minimum randomised exploration fraction and pilot bank
   count for BOTH a Bernoulli action-change-rate detection and a continuous minimum-net-gain
   detection — the exploration rate is DERIVED, not hand-set.
4. Registered outputs: exploration rate, pilot n, propensity floor, total probe-cost cap, and an
   early-stop rule. Early stop may trigger ONLY on safety, cost-cap, or futility (no-hope)
   boundaries — NEVER because interim results are temporarily unattractive.
5. ALL exploration cost enters the ARM-STAGED cost and H* (§9).

## 6. Environment: two registered opportunity axes (not a 5-D grid)

- **AXIS-R (routing headroom):** capacity marginal cost × K-class heterogeneity, jointly indexing
  G_M.
- **AXIS-T (information timing):** survey/probe informativeness × commitment deadline, jointly
  indexing G_X/G_M and Ω.

A SMALL number of candidate levels per axis is registered; ALL other mechanism parameters are
frozen fixtures with a facility interpretation and a `source` field (each fixture cites the
structural anchor it instantiates). Per-cell truth-stratum labels are computed from
**oracle-only truth construction** (which may run before any OPAL-S policy) and are FROZEN before
any policy run. Nothing here constrains OPAL-S performance; changing a cell label or an axis
range on the basis of OPAL-S performance is forbidden. Design-time constraint: each oracle-K
class has a minimum support in POSITIVE cells (so the estimands are defined) — this does NOT
require OPAL-S to succeed. D2-v4 enters the phase diagram in the stratum assigned by §2.4.

## 7. C2 decomposition (mechanistic secondary; four contrasts, one identity)

    Δ_structural_locked = V(reversible; π_locked) − V(hard; π_locked)      [locked-policy contrast]
    Δ_structural_oracle = V(reversible; oracle_nested) − V(hard; oracle)   [oracle nested-set contrast]
    Δ_policy            = V(reversible; π_rev) − V(hard; π_hard)           [learned-policy total contrast]
    Δ_mediation         = Δ_policy − Δ_structural_oracle

Only **Δ_structural_oracle** carries a non-negativity identity, and only under ALL of: the
reversible feasible-action set NESTS the hard set; the outcome law is unchanged; identical
utility scale; the reversible policy executing the SAME hard action incurs no extra unavoidable
cost (per-action cost dominance); identical information set; identical CRN; oracle optimisation
error below the registered tolerance. Under these, Δ_structural_oracle ≥ 0, and a deterministic-
replay violation beyond tolerance is adjudicated as a simulator/contract defect (never a
scientific finding). The plain `Δ_structural_locked` contrast is NOT claimed non-negative from
action-set nesting alone — it is non-negative only if per-action cost dominance also holds. The
D2-v4 C2 reversal is re-read through this decomposition; the working hypothesis
(policy-regret-dominates) is confirmed or refuted by `Δ_structural_oracle` and `Δ_mediation`.

## 8. Recovered fraction ρ (joint inference, not a point ratio)

    ρ = [V(Safe-OPAL) − V(K0)] / [V(oracle routing) − V(K0)]

ρ is NEVER formed as a direct ratio of point estimates. Registered inference:

- a DENOMINATOR simultaneous lower-confidence gate: report ρ only in cells with LCB(G_M) > g0
  (simultaneous over the reported-cell family); cells failing the gate output
  `UNDEFINED_INSUFFICIENT_ORACLE_HEADROOM`;
- JOINT numerator/denominator resampling (paired, same CRN);
- Fieller-style inversion (or an equivalent joint confidence-set inversion) for the ρ interval,
  with simultaneous coverage over the reported-cell family;
- a NEGATIVE numerator is allowed to produce a negative ρ — no truncation;
- PC3 compares the ρ LOWER confidence bound to the frozen ρ_min (one-sided).

## 9. Cost accounting: the diagnostic is never a free oracle

Registered comparison for the adoption boundary:

    ARM-DIRECT: deploy fixed-K0 for the whole fleet, no pilot.
    ARM-STAGED: pilot cohort (registered size from the power calc, fully charged) → diagnostic →
                Safe-OPAL or fixed-K0 per §3 routing.

Pilot data cost, forced-exploration cost, model training and deployment costs ALL enter lifecycle
utility and the staged-vs-direct boundary. The registered H reference grid carries over from D2
unchanged; H sensitivity is a labelled family, never promoted post hoc.

The incremental adoption boundary is

    H* = ( C_staged,fixed − C_direct,fixed ) / ΔV_per-deployment

where C_staged,fixed includes the pilot, forced-exploration, training and diagnostic FIXED costs.
If ΔV_per-deployment ≤ 0 (staged deployment does not add per-deployment value) the boundary is
`NO_FINITE_ADOPTION_H` — never a negative H and never an artificial truncation.

## 10. Estimand registry and multiplicity families

**There is no single raw bootstrap max-t over heterogeneous primary endpoints.** The primary
family F1 is a UNIFIED FWER gate built as follows:

1. Each F1 endpoint first produces a valid ONE-SIDED p-value in its own natural test:
   - H1 sensitivity, H2 safe-routing specificity → one-sided exact-binomial p-values;
   - H3 PC2 continuous paired NI effect → a bootstrap/maxT-derived one-sided p-value (the maxT here
     is an INTERNAL simultaneous construction over the finite policy class, NOT the outer
     heterogeneous-family correction);
   - H4 PC3 ρ recovery → a joint-inversion-derived one-sided p-value;
   - PC4 (estimation objective by default) → NOT in the F1 gate.
2. The OUTERMOST correction over these heterogeneous endpoint p-values is a preregistered
   **Holm / closed-testing** procedure controlling F1 FWER at α = 0.05.

F1 endpoint registry — EXACTLY FOUR independent endpoints (author values 2026-07-23):

| # | Endpoint | Limit | Direction | p-value | conservative planning α |
|---|---|---|---|---|---|
| H1 | sensitivity | ≥ 0.90 | greater | exact binomial | 0.0125 |
| H2 | safe-routing specificity | ≥ 0.95 | greater | exact binomial | 0.0125 |
| H3 | PC2 safe fallback | NI at −0.005 | non-inferior | bootstrap/maxT | 0.0125 |
| H4 | PC3 recovery | ρ_LCB > 0.50 | greater | joint inversion | 0.0125 |

FPR (= 1 − specificity ≤ 0.05) and MOR (= 1 − sensitivity ≤ 0.10) are DERIVED consistency
reports, NOT F1 hypotheses, and are never re-counted in Holm. Conservative planning uses
α/4 = 0.0125 per endpoint (Bonferroni); the Holm-aware joint simulation reports expected power but
may never shrink the design below the Bonferroni n. Missing/undefined endpoints (e.g. ρ gate fails
everywhere) are `NOT_EVALUABLE_*` and handled by the registered closed-testing rule, not dropped
silently. A statistically significant result in the ADVERSE direction is a **FAIL**, never
INCONCLUSIVE.

Family F2 (secondary/mechanistic, FDR): C2 four-way decomposition, MoE activation, probe
action-change, friction slope. Family F3 (descriptive, no error control): phase diagram, H*
surface, WEAK-stratum diagnostics, prevalence-dependent PPV/FOD. Status vocabulary: SUPPORT /
FAIL / NOT_EVALUABLE_* / UNDEFINED_*.

## 11. Design-stage power / feasibility analysis (computed BEFORE freeze; blocking; design-only)

The power analysis is DESIGN-ONLY (it runs in `design/`, imports no D3 experiment code, and does
not count as a development iteration). For a GRID of author-candidate scientific thresholds it
outputs, from analytic/calibration inputs + registered variance inputs only:

(a) for each candidate (g0, g1): the required per-stratum cell counts meeting the §3 one-sided
    exact-binomial OC assurance;
(b) for each candidate ε_max and variance/switch-rate scenario: the required n / MDE for PC2's
    paired non-inferiority;
(c) for each candidate ρ_min and oracle-headroom scenario: the required n for PC3's ratio
    recovery under joint inversion;
(d) the minimum forced-exploration fraction and pilot size for BOTH a Bernoulli action-change
    rate and a continuous minimum-net-gain, at candidate detection targets;
(e) simultaneous-band width forecasts for H*(φ) at the registered grid;
(f) total compute/episode budget and feasibility against the registered cap;
(g) a feasible/infeasible flag and a trade-off table per candidate.

The power analysis NEVER selects a threshold. **The author has specified the scientific thresholds
on 2026-07-23** (g0 = 0.005, g1 = 0.020, ε_max = 0.005, r_max = 0.20, ρ_min = 0.50, S_min = 0.90,
Sp_min = 0.95, α = 0.05, p_min = 0.10, min action-change = 0.10, min net gain = 0.010, propensity
floor = 0.20; τ grid frozen, numeric τ/K0/threshold still future-calibration outputs). The
corrected V2 report (`protocol/OPAL_S_G3_D3_POWER_ANALYSIS_V2.md`), computed with the conservative
Bonferroni α/4 = 0.0125 per F1 endpoint and a Holm-aware joint simulation, returns
`AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE`. If a future refinement made the author design infeasible,
the only permitted output is `D3_AUTHOR_SPECIFIED_DESIGN_POWER_BLOCKED` with a minimal resource /
scientific-change recommendation — never a silent margin loosening or endpoint deletion.

## 12. External validation (minimum claim only)

One external system (candidate: one Causal Chambers task under the existing license audit and
data-selection protocol; DS02 registry row). Registered minimum claim: the deployable diagnostic
(Ĝ_X, Ω̂) is estimable on real dynamics and the fallback routing triggers correctly; NO
performance-superiority claim. Runs ONCE against the locked specification. Public-data naming
discipline of `OPAL_DATA_SELECTION_PROTOCOL.md` applies ("public physical-system evaluation",
never "confirmatory").

## 13. Governance and iteration budget

- Tiers: development (≤ 2 iterations per the §0 definition, INCLUDING calibration-simulation and
  pilot-design batches) → one internal validation → one confirmatory (new seeds, unseen cells) →
  one external run.
- Stopping rule (registered now): if PC1 or PC2 fails at confirmatory, OPAL-S claims demote to the
  diagnostic + negative-control measurement layers; no D4 is created from this lineage.
- The diagnostic threshold, τ, g0, g1, p_min, ρ_min, ε_max, r_max, the ε formulas, the propensity
  floor, and the φ/H grids are frozen at bundle freeze; the ONLY permitted amendments are
  shrink-only with hash + written reason.
- Freeze bundle: this document, the JSON mirror, the power report, calibration-sim hashes, the
  environment truth-strata registry, and the D2-v4 candidate-control hashes. The validator
  re-verifies all hashes into every run manifest.
- Deliverable gate: no formal D3 generator/policy/reducer/validator code until the bundle is
  FROZEN. Design-only `design/` tooling is exempt and must never be imported by the formal runner.

## 14. Current status

`READY_FOR_AUTHOR_SELECTION_OF_D3_DESIGN_INPUTS` is the maximum status this document may declare.
It is NOT frozen and NOT ready to run. The blocking author decisions (each with power/cost
consequences) are listed in `protocol/OPAL_S_G3_D3_POWER_ANALYSIS.md` and mirrored as
`author_decision_blockers` in the JSON.
