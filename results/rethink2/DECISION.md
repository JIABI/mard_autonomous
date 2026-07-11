# Rethink 2 — decision record

Approved direction: train the identifiability interface as its **own object**
(a decision-aware distilled head), separate from the predictive belief.

## Why this is licensed

- The canonical-extraction commitment (`ŝ^id = I[b̂]`, no learned head) existed
  to make the C0 natural-trap experiment well-defined. **That experiment is
  complete**; its results stand (C0.1 FAIL on the comparative claim; universal
  incoherence confirmed and interface-carried). The commitment's purpose is
  served, so lifting it now does not retro-weaken any earlier finding.
- The D-pilot established that **belief-mediated** coherence training
  structurally fails: `I[·]` is a tail/extreme-value functional of the belief
  (consistent-set + witness), so gradients through the belief crush the bulk
  that prediction and identification need (L_obs ×3–55, id −0.29, on-policy
  coherence unchanged). That negative is *evidence for* the architectural
  claim we now test.

## Revised method thesis (pre-registered)

A decision-aware distilled interface head `Φ_head(D_t) → (κ̂(a) field, ρ̂,
witness summary)`, trained on oracle traces with the decision-pushforward
seminorm as its loss (+ DAgger for on-policy robustness), recovers most of the
population→oracle closed-loop gap that neither prediction training nor
belief-space regularization could touch.

## Pre-registered verdict (Step 2)

- PASS = head closes ≥ 50% of the (C0.1 population → oracle) id-rate AND gated
  regret gap on BOTH banks, on held-out episodes, dec-frac clearly below the
  I[b̂] incumbent.
- FAIL = head ≤ incumbent, or gains vanish held-out (memorization), or gains
  need no DAgger shift (not on-policy robust).
- AMBIGUOUS = one bank only / 20–50% closure — locate the miss (κ vs ρ vs
  witness) by per-field substitution against the oracle.

Metric: identification-gated regret (primary), graded regret (secondary).
Honesty rules in force: held-out episodes, dual-bank disclosure, no softening.
If PASS, STOP and write the revised paper skeleton — do NOT rebuild E–H.
