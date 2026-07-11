# Phase D pilot — intervention test

## Verdict: **FAIL**

Coherence-regularized training does **not** close the model→oracle gap in this
assay. It closes an *apparent* regret gap only by **wrecking prediction accuracy
and closed-loop identification** — the pre-registered FAIL condition ("achieved
only by wrecking L_obs"). The on-policy coherence measure did not even improve.
Per the consequence map, the method does not work in its own home assay: **STOP
and rethink before spending anything further.**

(The auto-verdict emitted AMBIGUOUS; that was a logic bug — the "one backbone
passes" branch checked the regret gap but not the L_obs tolerance or whether
identification collapsed. Overridden to FAIL after inspection; the logic is
patched in `scripts/phase_d_pilot.py`.)

## What actually happened (arm3 = L_obs + λĜ + μR, warm-started)

| model | id-rate | dec-frac (coherence) | L_obs | regret | "gap closed" |
|---|---|---|---|---|---|
| npe/s0 | 0.75 → **0.38** | 0.628 → 0.634 | 1358 → **50954 (×37)** | 38.9 → 22.4 | +0.79 |
| npe/s1 | 0.75 → **0.31** | 0.628 → 0.678 | 1201 → **46633 (×39)** | 37.7 → 21.2 | +0.84 |
| npe/s2 | 0.88 → **0.19** | 0.628 → 0.663 | 1210 → **66333 (×55)** | 33.4 → 24.7 | +0.57 |
| ens/s0 | 0.00 → 0.00 | 0.628 → 0.647 | 4100 → 14906 (×3.6) | 48.4 → 29.9 | +0.61 |
| ens/s1 | 0.00 → 0.00 | 0.644 → 0.637 | 3362 → 29057 (×8.6) | 42.8 → 26.1 | +0.67 |
| ens/s2 | 0.25 → 0.00 | 0.628 → 0.637 | 1150 → 3406 (×3.0) | 46.0 → 31.8 | +0.51 |

Population means: **id −0.29**, **dec-frac +0.019** (worse), **L_obs +2340%**.

## Why the "regret gap closed" is an artifact (three independent tells)

1. **Identification collapsed** (id −0.29). The closed loop got *worse*, not
   better. npe models that matched the oracle id-ceiling fell to 0.19–0.38;
   ensembles fell to 0.
2. **The coherence measure did not improve.** On-policy decision-changed
   fraction went from 0.63 to 0.63–0.68 (slightly *up*). The teacher-forced
   soft-Ĝ trained down (99.9% in the smoke), but that reduction **did not
   transfer to on-policy behavior** — which is the only thing evaluation counts.
3. **L_obs was destroyed** (×3 to ×55). Every sweep cell — even the gentlest
   (λ=3e-3, 400 steps) — degraded L_obs ≥ 192%. The feasible set (gap-closing
   *and* within the 10% L_obs tolerance) is **empty** at every setting tried.

So the +0.5–0.8 "regret gap closed" is graded regret's `α·ρ_H` term being gamed:
minimizing soft-Ĝ collapses the model's posterior to a **tight (small-ρ) but
wrong** consistent set. Small ρ_H lowers graded regret even while the model is
confidently misidentifying. **This also exposes a flaw in the F3 graded-regret
metric: it is gameable by overconfidence.**

## Ablations (npe/large, primary)

- **λ-only** (Ĝ term): gap +0.73, L_obs +43× — same pathology as arm3.
- **μ-only** (R_contract term): gap +0.72, L_obs +43× (one seed +121×) — also
  wrecks prediction.

Neither term is benign; both drive the same posterior collapse.

## Recalibration control (arm2 vs arm1)

Recal regret-gap closed ≈ 0 (the cheap fix does not help) — consistent with
C0.1. Moot here: the coherence arm also fails, so there is no
coherence-beats-recal story to tell.

## Mechanism (the real finding)

The coherence objective is **optimizable** (soft-Ĝ has gradient and trains down
teacher-forced) but optimizing it is **incompatible with a predictive belief**
in this assay:

- Driving `I[b̂] → I[b*]` by gradient on the model's pool weights reshapes those
  weights toward a tight, oracle-like consistent set — but the model reaches
  that by **collapsing its posterior**, which destroys the calibrated density
  L_obs depends on and the correct-class mass identification depends on.
- The teacher-forced reduction does not transfer on-policy, so even the coherence
  it was trained on does not improve where it is measured.

In short: **you cannot make the interface coherent by gradient on the belief
without destroying the belief.** Coherence and prediction accuracy are in direct
conflict under this operationalization.

## Consequence-map recommendation: STOP and rethink

Per the pre-registered consequence map, D-pilot FAIL means the method does not
work in its home assay and we stop before spending on Phases E–H. Before any
further compute, the approach needs a rethink on at least one of:

1. **The training signal.** Teacher-forced soft-Ĝ does not transfer on-policy
   and conflicts with L_obs. A coherence signal that is (a) on-policy and
   (b) compatible with prediction would be a different object — likely a
   constrained/multi-objective formulation that keeps the belief accurate while
   nudging the interface, not a scalar penalty that trades one against the other.
2. **The extraction.** If `I[b̂]` can only be made coherent by collapsing b̂,
   the canonical extraction (I applied to a predictive posterior) may be the
   wrong place to intervene. Training the interface as its own object would break
   canonical extraction and the "no learned interface head" commitment — a
   genuine design decision, not a tweak.
3. **The metric.** Graded regret (F3) is gameable by overconfidence (ρ_H term).
   Any future outcome metric must penalize confident-but-wrong, e.g. an
   identification-gated regret that does not reward small ρ when the class is
   wrong.

## Honest bottom line

The revised universal-incoherence *description* (C0.1) stands: every predictive
model is incoherent, invisibly to prediction metrics, and the interface carries
the failure. But the *intervention* the revised thesis needs — coherence-
regularized training closing the gap — **does not work here**. As operationalized,
it trades prediction for a gamed regret improvement and does not reduce on-policy
incoherence at all. Without a working intervention, the NMI framing does not
survive on this evidence. This is a real negative; I am stopping for go/no-go
rather than proceeding to E–H.
