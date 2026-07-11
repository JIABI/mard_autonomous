# Option A Gate-A pre-probe (belief-fixed) — VERDICT: STOP

The belief fix was applied and worked; the earlier artifact is gone. The real
pre-probe verdict is **STOP**: the oracle does not dominate the trivial policy
family. But this is the cleanest STOP in the project — artifact-free, guarded —
and it teaches a precise, new lesson.

## The fix (as authorized) and confirmation it worked

- Action band restricted to the informative S(q) region q < 0.09 (excludes the
  sphere form-factor minimum ~0.112 that produced the spurious identification).
- Twin scale fit ONCE globally from the mandatory t=0 survey (mirrors the
  F-check), not per high-res window.
- All policies (constant, 2-switch, first-obs, survey-once-then-park, random)
  share the same restricted band and the same t=0 survey.
- **Confirmation:** the old artifact pattern (a high-q constant "identifying" via
  a low-signal trough) is gone — Guard 2 now shows constant near/far both high,
  i.e. no spurious high-q win.

## Result (belief-fixed, drift on)

| policy | id | gated regret |
|---|---|---|
| oracle | 0.85 | 7.5 |
| best constant (qc=0.013) | **1.00** | 1.2 |
| best 2-switch | 0.97 | 2.1 |
| first-obs | 1.00 | 1.6 |
| survey-then-park | 1.00 | 1.6 |
| random | 0.80 | 9.6 |

oracle − best history-independent = **−0.15** (need ≥ +0.25). Robust across
levers — uniform-in-q\* prior + tight budgets {2.5, 3.5, 5.0 scans} give gaps
−0.10, −0.03, −0.05. The oracle never dominates.

## The lesson — F-check criteria are NECESSARY but NOT SUFFICIENT

The F-check passed (per-measurement discriminability peaks at q\* and tracks the
hidden landmark; a constant pays a 30% per-scan penalty; drift makes park pay
64% per-scan). Yet at the CLOSED-LOOP level the oracle does not win, because:

> **Episode-level identification accumulates over scans.** Even a policy whose
> per-scan discriminability is low (off-peak constant, or park-after-drift)
> reaches the identification threshold by accumulating many weak measurements
> within budget. A single broad survey localizes q\* (FC4: posterior sd 0.0017
> vs prior 0.027), and a couple of scans anywhere — plus that seed — cross the
> threshold. The per-scan penalty the F-check measured is bridged by
> accumulation, so it does not become a closed-loop advantage for the oracle.

Guard 2 confirms the mechanism: the constant's error correlates only weakly with
|qc − q\*| (corr −0.12 to −0.33) — it does not strongly fail off-target, because
accumulation rescues it.

## Refined design criterion (the real product of this probe)

The admission test must be strengthened. Per-measurement ridge-mobility (which
killed contrast-matching and which this candidate passes) is necessary but not
sufficient. Add:

> **Non-substitutability:** closed-loop identification must require on-target
> measurement that off-target accumulation cannot replace — e.g. an
> identification threshold with a per-scan minimum SNR that only on-peak scans
> individually clear, or a budget so tight (≈1 decisive scan) that accumulation
> is impossible, AND a survey that does NOT pre-localize the landmark.

This candidate fails non-substitutability: the survey pre-localizes q\* and
accumulation clears the threshold regardless of per-scan placement.

## Is this terminal for Option A?

Not in the same fundamental way contrast-matching was (that had m-independent
physics; here the physics is favorable — the ridge tracks). This is a
closed-loop/accumulation obstacle. Rescuing it needs a task with
non-substitutability (min-SNR-gated identification + non-localizing survey),
which is a real, hard design constraint of uncertain feasibility — and it starts
to resemble a contrived single-shot task rather than a natural measurement
program.

## Verdict and recommendation

**STOP** per the standing oracle-dominance rule. My honest read: the F-check was
a genuine positive (the physics can put a discriminability ridge on a hidden
tracking landmark), but the closed-loop pre-probe shows that is not enough —
accumulation lets trivial policies match the oracle. Option A is not dead by the
same mechanism as before, but it now needs a *non-substitutability* property that
is hard to obtain without contrivance.

Three coherent options for the project, your call:
1. **One more bounded attempt** at a non-substitutable task (min-SNR-gated
   identification, non-localizing survey, ~1-scan budget) — uncertain, risks
   contrivance.
2. **Reframe** the whole arc as an empirical characterization of *when adaptive
   measurement matters* — the accumulated negatives + the F-check positive +
   this necessary-but-not-sufficient refinement are a coherent, honest
   contribution about the conditions (per-scan ridge-mobility AND
   non-substitutability) under which identifiability-aware adaptivity pays off.
3. **Close** the method line.

I did not proceed to option 1 — it is a fifth iteration and the framing decision
is yours. All artifacts and figures are preserved and are publication-grade under
option 2.
