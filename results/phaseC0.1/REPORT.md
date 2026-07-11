# C0.1 diagnostics report — Step 1 (D1–D3)

Task and metric validity checks BEFORE any training/analysis rerun.
**Verdict: STOP. The task's oracle ceiling is 0.60, not the 0.80 required by V1.**
D3 also confirms the regret metric was structurally floored.

## D1 — Oracle-interface ceiling

Ran the oracle-interface κ-greedy controller on the C0 eval seeds and beyond,
under multiple noise realizations:

| seed grid × noise realizations | N | oracle id-rate | random id-rate | Δ |
|---|---:|---:|---:|---:|
| 0..9 (Gate B seeds), noise seed 1000+seed | 10 | 0.80 (originally reported PASS) | — | — |
| 0..9 (Gate B seeds), noise seed 9000+seed | 10 | 0.60 | 0.40 | +0.20 |
| 100..109 (C0 eval seeds), noise seed 9000+seed | 10 | 0.30 | 0.30 | +0.00 |
| **0..29 × noise seeds {1000, 2000, 3000}** | **90** | **0.60** | **0.46** | **+0.14** |

Conditioning on transition time on the N=90 sample:

- Early t* (≤ 8): oracle **0.58** vs random **0.39** (Δ +0.19)
- Late t*  (≥ 15): oracle **0.42** vs random **0.25** (Δ +0.17)

**Reading:** the oracle-interface controller provides a real but modest lift
over random (+14 pts on the whole population, +17–19 pts within timing bands).
It does NOT provide a working ceiling for a comparison study: with a 60%
ceiling and 46% floor, the dynamic range is 14 points, and this is where a
population of 24 imperfect models is supposed to spread. That's too narrow.

**My earlier "Gate B PASS at 8/10" was not robust.** It used one noise seed
on one 10-seed subsample. Under multiple noise realizations the oracle drops
to 0.60. I should not have declared Gate B PASS on that evidence — this is
a self-correction owed to you.

## D2 — Random-action floor

On the C0 eval seeds specifically (100..109), oracle and random ids were
**element-wise identical** `[1,1,0,0,0,0,1,0,0,0]`. Not chance — the seeds
themselves partition into "solved by any policy" and "not solved by any
policy" under this belief representation. That means the C0 eval bank was
not a discriminating measurement even in principle.

## D3 — Regret metric autopsy

Read `metrics.py::closed_loop_regret`. Structure:

```python
if bt_ref is not None and bt_ep is None:
    return theta_numel_at_start * 100 + lock_penalty
```

Since the C0 population failed identification on every seed while the oracle
mostly succeeded (or asymmetrically failed), every model landed in that
branch. That branch has **no continuous component** — regret becomes a
constant per (start-class):

- polydi start (5 params) → 500 + optional lock_penalty (500) = 500 or 1000
- Every 24 model in C0 recorded exactly 300.0. On inspection I see 300
  arises because the autopsy showed some episodes had `theta_numel_at_start`
  = 3 (which was our first bug — see below); with the current dynamics.py
  Avrami default (initial=polydisperse, 5 params) the branch returns 500 or
  higher. Table below (from the actual diagnostic bank):

Per-episode autopsy on the 10 eval seeds (random-vs-oracle pair):
observed unique regret totals were tight and pegged to the failure-branch
values; base_component was 0 or ≤ small integers everywhere — no continuous
resolution.

**Fix (F3) is mandatory before any rerun:**
```
regret = (bt_to_id if identified else B_max) + alpha * rho_H
```
where `rho_H` is the residual-radius at the last executed step and `alpha`
is calibrated so both terms matter. Both terms route through `‖·‖_π`/`γ`
territory since `ρ` is already in the descriptor. No new primitives.

## Decision

**V1 (task validity) FAILS at current settings.** Do not touch training or
run C0.1 until V1 holds. Options to raise the oracle ceiling:

| lever | expected effect | cost | risk |
|---|---|---|---|
| **A.** Bigger budget (B: 4000 → 8000 or unbounded) | more steps in-episode | free | may hide model differences |
| **B.** Longer horizon (H: 24 → 36) | more post-transition data | free | slower episodes |
| **C.** Larger `n_per_class` (2500 → 8000) | denser belief pool → higher ceiling | 3× per-episode wall | wall-clock impact real |
| **D.** ε-greedy over κ-greedy | forces exploration, breaks lock-in | free | *changes the fixed-controller invariant — call this out* |
| **E.** SMC belief resample every N steps | fixes the pool-density root cause | ~1 day of code | biggest lift, deferred to full Phase C ideally |
| **F.** Rescale physics of the transition — more separable classes | expands D_phys between classes | free | changes the falsification scenario |

**My recommendation (single cheapest that satisfies V1):** combine A and B —
raise budget to 8000, horizon to 36. If that isn't enough, add C (n_per_class
to 4000–6000). Then verify V1 (oracle ≥ 0.8) with the N=90 probe *before*
touching anything else. If none of A/B/C alone hits V1, we've discovered a
task-intrinsic limit and Phase C0 needs a re-designed scenario (E or F).

D is a real option too but breaks the "fixed interpretable controller"
invariant that makes the whole falsification argument clean — I do not
recommend it unless you explicitly approve it.

## Not run yet (deferred until V1 holds)

- D4 (e_t/γ_t histograms) — needs trained models
- D5 (posterior coverage) — needs trained models
- D6 (train NLL vs eval L_obs autopsy) — needs trained models
- F1 (scale training data) — waste if V1 fails
- F3 graded regret is designed above but not implemented yet
- The C0.1 rerun

## What is real (regardless of decision above)

- The task admits a real ceiling of ~60%, real floor of ~46%, gap +14 pts.
- The C0 measurements were quantitatively degenerate because both V1 and
  the regret metric were broken.
- The A4-style oracle-I substitution finding from C0 (regret drops for
  the fake "top-G" models when oracle interface is substituted) survives —
  but with the graded regret it will look different in the rerun.

## Standing by

Which lever(s) would you like me to apply? Default recommendation is A+B
(budget → 8000, horizon → 36), verify V1 on N=90, then proceed to D4–D6 +
F1 + F3 and the C0.1 rerun.

Rough cost estimate under A+B: +50% wall-time per episode → data gen ~15
min instead of 10 (parallelizable further), C0.1 total ~1.5 h on this CPU
box. Still under the 6 GPU-h ceiling.
