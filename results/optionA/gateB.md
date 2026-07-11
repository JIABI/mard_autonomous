# Gate B — observability probes + value decomposition

## Value decomposition of the +0.39 adaptivity gap (90 episodes)

| policy | knows WHEN | knows WHERE | id |
|---|---|---|---|
| mean-timed | ✗ | ✗ | 0.53 |
| timing-only | ✓ | ✗ | 0.78 |
| targeting-only | ✗ | ✓ | **0.88** |
| full oracle | ✓ | ✓ | 0.92 |

- Marginal value of **WHERE (q*-tracking) = +0.34** (dominant — targeting-only
  alone reaches 0.88).
- Marginal value of **WHEN (window detection) = +0.24**.
- Both load-bearing; they are partially redundant (full oracle only +0.04 over
  targeting-only). **For R3: the continuous q*-tracking field is the head's
  primary load-bearing output; window-detection is secondary but real.**

## Gate B — does D_t carry the signal? (history vs time-only, bootstrap CIs)

| probe | history | time-only | history ≫ time-only? |
|---|---|---|---|
| D_t → q*(t), R² (all steps) | 0.06 [0.03, 0.09] | 0.00 [−0.01, 0.01] | yes (diluted by pre-window steps) |
| D_t → q*(t), R² (LIVE steps) | **0.21 [0.10, 0.30]** | −0.01 [−0.06, 0.01] | **yes, CI-disjoint** |
| D_t → window-live, AUC | **0.84 [0.80, 0.87]** | 0.64 [0.60, 0.68] | **yes, CI-disjoint** |

**Verdict: PASS** on both targets, CI-disjoint, against the nontrivial time-only
baseline (onset ~ U gives live a time profile; mean-timed catches ~half on timing
alone — its AUC 0.64 confirms time carries real but insufficient signal).

Honest reading of the magnitudes:
- **Window-live is strongly observable** from history (AUC 0.84) — matches the
  WHEN value (+0.24) and the strong scans-in-window contingency (A3, 0.72).
- **q*(t) is modestly observable** (live R² 0.21) — the non-localizing survey
  (FC5c) makes q* deliberately hard to read, so history localizes it only
  partially. Yet that partial signal is enough to drive targeting-only to 0.88,
  because scanning at the noisy posterior-mode q* still lands on-peak often
  enough. This is the honest picture: the WHERE signal is real but noisy by
  design, not a clean readout.

## Consolidated Option-A status (dose-limited transient assay)

- FC1–FC5: PASS (ridge-mobility corr 1.000; non-substitutability from dose +
  transient window + non-localizing survey).
- Full Gate A: A2 PASS (oracle 0.92 − best-of-family 0.53 = +0.39); A3 partial
  (timing contingency strong, q*-correlation moderate). Non-substitutability
  PARTIAL (mean-timed 0.53) — disclosed.
- Gate B: PASS (history beats time-only on both targets, CI-disjoint).
- Genie ceiling 1.00; residual oracle inference gap 0.08.

The existence proof is complete: in a physically natural dose-limited transient
regime satisfying both admission criteria, identifiability-aware adaptive
measurement dominates the full open-loop family (+0.39), the required signals are
observable from history (Gate B), and the value splits into a strong WHEN
component and a noisier-but-larger WHERE component.

## Disposition

Stopping after Gate B per protocol. R3 (continuous q*(d,t)-field head) remains
gated on explicit go. If authorized, the value decomposition says the head's
priority output is the continuous q*-tracking field (ridge ground truth q*(d,t)),
with a secondary window-onset/live head.
