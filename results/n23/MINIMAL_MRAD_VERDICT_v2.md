# MINIMAL_MRAD_VERDICT_v2 — certified-gate admission

Overall N23 verdict: **PASS**.

## Conditional dominance under the certified gate

- Admitted banks (5): margin **+0.270** [+0.213, +0.327] (dominance iff CI_lo > 0: True).
- Rejected banks (7): margin +0.000 [+0.000, +0.000] (tie expected — routed to the safe open-loop).
- Never CI-disjoint worse anywhere: True.

## Certified-admission calibration

| declared δ | realized false-admit | conservative? |
|---|---|---|
| 0.05 | 0.007 | True |
| 0.1 | 0.013 | True |
| 0.2 | 0.033 | True |

Value captured: certified 0.74 vs raw 0.99 vs oracle 1.00 (safety premium +0.25).

## Diagnostic (per-episode monitor)

Evidence-rate monitor kept as a DIAGNOSTIC only; OC curve in `figs/n3b_monitor_oc.png`. chi²-GOF is structurally blind to amplitude mismatch; the evidence statistic sees it but is noisy at 3-4 events/episode.

## Honesty block

- Online coordinate: manual simulator q* belief (N1 validated offline that discovered η ≈ q*). The gated evaluation does NOT swap in the learned coordinate for the online tracker.
- The certified gate admits strictly less than the raw point gate; the premium is the price of the P(false admit) ≤ δ guarantee.

