# Full Gate A — dose-limited transient assay (30 episodes × 3 noise)

## Verdict: A2 PASS; A3 partial; non-substitutability qualified

Adaptivity dominates (A2 passes with margin), but the COMPLETE history-independent
family exposes a nuance the smaller pre-probe family hid: one distribution-
exploiting open-loop policy (mean-timed) reaches 0.53, so non-substitutability is
PARTIAL, not near-total. Reported without softening.

## Results

| policy | id-rate |
|---|---|
| **oracle (adaptive)** | **0.92** |
| mean-timed (scan fixed q at ~mean onset) | **0.53** |
| periodic | 0.13 |
| best constant / k1 / k2 / k3-switch | 0.07 |
| survey-then-park / first-obs / randomized open-loop | 0.02 |

- **A2 (adaptivity dominance):** oracle − best-of-family = 0.92 − 0.53 =
  **+0.39** (≥ 0.25, oracle ≥ 0.7) → **PASS**.
- **A3 (state-contingency):** oracle scans-during-live-window = **0.72** vs a
  timing-blind base rate of 0.25 (2.9× — strongly state-contingent); corr(oracle
  scan q-center, true q*(t)) = **+0.37** (positive but below the 0.5 bar).
  → A3 partial.
- Genie ceiling = 1.00; residual oracle inference gap = 0.08 (permanent reported
  quantity). Every episode is winnable → primary bank = full bank (no curation).

## The honest qualification — non-substitutability is PARTIAL

The pre-probe's smaller family gave best-history-independent = 0.07, implying
near-total non-substitutability. The full family reveals **mean-timed = 0.53**: a
policy that scans a fixed q-window at ~the mean onset time exploits the
distributions of onset time and q* to catch ~half the episodes without any
history. So:

- The **core claim holds**: identifiability-aware ADAPTIVE measurement dominates
  the entire open-loop family (+0.39 gap, robust over 90 episodes).
- But non-substitutability is **partial**: most open-loop policies fail
  (≤ 0.13), yet a distribution-timed one reaches 0.53. The "≤ 0.15" strong-form
  target holds against every open-loop family MEMBER except mean-timed.

This is the more truthful characterization: the regime makes adaptivity
*decisively better*, not the trivial family *useless*. Suppressing mean-timed
(wider/less-predictable onset and q* spread) would require another tuning pass —
forbidden by the binding exit condition, and unnecessary for the A2 claim.

## Disposition

Gate A PASSES its pre-registered A2 criterion. A3 is partial (strong timing
contingency, moderate q*-tracking correlation). The mean-timed = 0.53 datapoint
qualifies the non-substitutability strength and belongs in the paper as-is.
Stopping after Gate A per protocol for the user's read before Gate B
(observability probes).
