# OPAL-G3 D2 Power & Feasibility Report (FREEZE CANDIDATE — NOT AUTHOR-APPROVED)

Status: `DRAFT_D2_FREEZE_CANDIDATE`. Margins in `config.d2_inference` are
`PENDING_AUTHOR_FREEZE`. Numbers below are **worst-case Bernoulli** derivations; they were
**not** chosen from any smoke effect size. This report supersedes the placeholder
`OPAL_D2_POWER_PLAN_DRAFT.md`.

## 1. Design under evaluation

| Parameter | Value |
|---|---|
| Independent analysis unit | **bank** (episodes/seeds within a bank are repeated observations) |
| Mechanism cells | 45 (5 execution/process ratio × 3 normalized drift × 3 substitutability) |
| Banks per cell | 16 (proposed) |
| In-support banks | 720 = 45 × 16 |
| OOD banks | 90 (separate stratum; excluded from training / primary estimand / threshold selection) |
| Episodes per bank–seed | 96 (operative field `episodes_per_bank_seed`) |
| Label (cross-fit) seeds | 4 (indices 0–3) |
| Evaluation seeds | 4 (indices 4–7), disjoint from label |
| Episodes per bank per K (eval) | 96 × 4 = 384 |
| Commitment modes | 4 (fully_reversible, soft, strong, hard) |
| Executors | 2 (MRAD, tracker_running_mean) |
| Friction grid | 7 φ ∈ {0, .25, .5, .75, 1, 1.5, 2} |
| Familywise α | 0.05 |
| Target power | 0.80 |

## 2. Simultaneous correction

Bonferroni critical z (two-sided) over the inference family:
- **Cell-level** (45 cells × 7 φ = 315 contrasts): z ≈ **3.78**
- **Pooled** (7 φ contrasts): z ≈ **2.69**

## 3. Worst-case Bernoulli precision (guaranteed bound)

Outcome ∈ [0,1] ⇒ worst-case between-bank sd = 0.5. Bank is the unit.

| Quantity | Worst-case value |
|---|---|
| Within-bank Bernoulli SE (384 episodes, ρ=0) | 0.0255 |
| SE of a **cell** mean (16 banks) | 0.125 |
| SE of the **pooled** mean (720 banks) | 0.0186 |
| Min. detectable effect @80%, **cell-level** simultaneous | **0.577** |
| Min. detectable effect @80%, **pooled** simultaneous | **0.066** |

**Design effect.** Episodes and seeds within a bank are correlated repeated observations,
not independent banks. All CIs use the **bank** as the resampling unit (cell-balanced
bootstrap, `reduce_d2._cell_balanced_boot`); within-bank episode averaging only reduces
the 0.0255 within-bank term, never the between-bank term that dominates.

## 4. Feasibility verdict (honest)

To detect the registered fine margins **simultaneously** under worst-case Bernoulli:

| Target effect | Banks/cell needed (cell-level) | Pooled banks needed |
|---|---|---|
| `minimum_success_difference` = 0.0075 | ≈ 94,700 | ≈ 55,400 |
| `minimum_cell_balanced_regret` = 0.01 | ≈ 53,300 | ≈ 31,200 |
| 0.05 | ≈ 2,132 | ≈ 1,247 |
| 0.10 | ≈ 533 | ≈ 312 |

**16 banks/cell cannot support per-cell claims at 0.0075–0.01, and neither can any feasible
cohort.** This is a property of the margins, not of the proposed size.

### Resolution (item J fallback — adopted)

1. **Cell-level per-cell effects are DESCRIPTIVE.** The 45-cell K\*(x,φ) map is reported as a
   descriptive phase map, not a set of 315 powered hypothesis tests.
2. **PRIMARY inference is POOLED and cell-balanced**: the equal-total-resource frontier and
   the **phase-boundary location**. The scientifically load-bearing effects there are large —
   the adaptation-gain sign transition spans ≈ −0.25 → +0.39 across the ratio axis (O(0.6)),
   and the hard-vs-flexible commitment utility gap is O(0.1) — both **above** the 0.066 pooled
   worst-case floor and therefore powered at 720 banks even under the conservative bound.
3. The tiny 0.0075 value is the underwriter's **K-switching decision threshold**, not an
   inference target; it does not need to be "detected."
4. `minimum_cell_balanced_regret` = 0.01 is a **non-inferiority** margin. Worst-case, the
   development run cannot *certify* regret ≤ 0.01 (CI half-width 0.066 ≫ 0.01). It is therefore
   **not** a development-run claim. It is deferred to confirmatory sizing (§5).

## 5. Development vs future confirmatory sizing (explicit distinction)

- **This D2 development run (720 banks, single run)**: recover the descriptive phase map,
  establish the *large* pooled claims (boundary exists; adaptation-gain sign flips; hard
  commitment underperforms flexible), and — critically — **measure the realized between-bank
  variance**. It does not certify fine margins.
- **Future IV / confirmatory run**: size is **UNSET**. It will be powered from the *measured*
  D2 between-bank variance (typically ≪ the 0.5 worst-case bound), against author-frozen
  margins, on an unseen seed. Do not reuse the worst-case bound for confirmatory sizing.

## 6. Abstention / evidence-cost feasibility

- OOD (90 banks) evaluated only for abstention and transport; never enters training or the
  primary estimand. Selective-risk curve reported on the OOD stratum separately.
- **Probe evidence cost**: at the registered probe cost (0.12 resource units) and success value
  (1.0), decision-focused EVOI ≤ 0.008 for all banks in the non-evidentiary smoke ⇒ probes are
  never purchased. This is a genuine "information not worth its cost" result, **not** tuned. The
  author must decide before freeze whether to (a) accept a descriptive/inactive probe layer at
  these costs, or (b) re-register a cheaper probe or a higher-stakes decision context. The probe
  machinery is fully wired and unit-tested (observation → posterior → K), so either choice is
  executable.

## 7. Author decisions required before `AUTHOR_FROZEN_D2`

1. Confirm or revise the §1 sizes (banks/cell, episodes, seeds).
2. Confirm the §4 resolution (cell-level descriptive; pooled primary) or fund a larger cohort.
3. Confirm or revise `d2_inference` margins; set `margin_status = AUTHOR_CONFIRMED`.
4. Decide the probe-layer disposition (§6).
5. Decide whether the four commitment modes must be economically distinct (the smoke shows
   {reversible, soft, strong} coincide because the executor leaves no idle capacity; only hard
   differs). Distinguishing them requires an idle-capacity or spot-purchase scenario — an author
   design choice, not an auto-fix.
