# Option A Gate-A pre-probe — INCONCLUSIVE (belief artifact), F-check stands

## Verdict: pre-probe is NOT trustworthy; do NOT conclude on Option A from it

The pre-probe returned STOP (oracle id 0.55 < best-constant id 0.95), but that
result is a **belief-implementation artifact**, confirmed by diagnostic, and
contradicts the analytic F-check. Per the standing oracle-dominance rule and the
P0–P3 lesson (do not conclude from a confounded probe), the pre-probe is set
aside pending a corrected belief. **The F-check (FC-PASS on all four criteria)
remains the trustworthy result.**

## The artifact (confirmed)

- Episodes have q* concentrated at LOW values (per-episode first-step q* =
  0.016, 0.019, 0.031, 0.059, 0.011, 0.013 …) because q*=2π/d with d uniform →
  q* mass at large d / low q*.
- Yet the best "constant" is qc = 0.100 (HIGH q), identifying 0.95 — a window
  far from essentially every episode's actual peak. If it were detecting the
  structure peak, it could not identify those low-q* episodes.
- Cause: qc ≈ 0.10 sits near the sphere form-factor **minimum** (q ≈ 4.49/R ≈
  0.112), where the intensity is tiny. The pre-probe's throwaway belief fits the
  non-interacting twin's scale **per-window by least squares**; in that
  low-signal trough the scale fit is noise-dominated, so interacting and twin
  diverge spuriously and the belief declares "interacting" for the wrong reason.
- This is the same class of confound caught before (Gate B noise-seed fragility;
  contrast-matching pool density): an episode-level probe artifact masquerading
  as a verdict.

## Why the F-check is not similarly confounded

The F-check computes twin discriminability **directly** with the twin scale fit
ONCE under the broad survey (not per high-res window), and measures
‖F−F_twin‖²_Σ analytically. It showed, unambiguously:
- FC2 ridge-mobility corr(peak, q*) = **+1.000** — discrimination peaks at q*(d)
  and tracks the hidden landmark (the criterion contrast-matching failed);
- FC1 twin exists under survey; FC3 constant pays a real penalty (30%);
- FC4 with within-episode drift, park-at-q*(0) gets only 36% of continual
  tracking.

Those curves are physics, not belief bookkeeping, so they are not vulnerable to
the scale-fit artifact.

## The specific fix the pre-probe needs (bounded next step)

The pre-probe belief must be made robust so "identify interacting" can only be
earned by detecting the S(q) peak, not by a low-signal form-factor-minimum
artifact:

1. **Restrict the action window to the informative S(q) band** (q < ~0.09, below
   the form-factor minimum), OR add the form-factor minimum region's instability
   to the noise model, so a window in the trough carries no spurious
   discriminability.
2. **Fit the twin scale globally** (from the survey), not per high-res window, so
   the twin is a fixed alternative — matching the F-check construction exactly.
3. Re-run oracle / best-constant / first-obs / survey-then-park under the fixed
   belief. Expectation from the F-check: a constant window cannot cover the
   factor-10 q* range, so oracle (tracking q*) should dominate — but that must be
   SHOWN, not assumed (standing rule).

## Status

- **F-check: FC-PASS** — a genuine positive; the first assay design meeting the
  hidden-landmark ridge-mobility criterion. `results/optionA/fcheck.md`,
  `fig_ridge.png`.
- **Pre-probe: inconclusive** — belief artifact identified; do not read its STOP
  as an Option-A failure. This is explicitly NOT a repeat of the contrast-matching
  m-independence finding (which was a real physics property); here the physics
  (F-check) is favorable and only the throwaway belief is at fault.

## Recommendation

Stop here for go/no-go, per the "stop at the pre-probe verdict" instruction —
but with the honest reading that the pre-probe verdict is void, not negative.
The bounded next step is the belief fix above (well under 1 GPU-h), after which
the pre-probe can render a real oracle-vs-trivial verdict. I did not auto-proceed
to that fix because it is a fourth iteration on this candidate and the go/no-go
is yours: (a) authorize the belief fix + real pre-probe, or (b) hold.
