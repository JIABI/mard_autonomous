# Option A feasibility check — FC-PASS (all four criteria)

**The hidden-q\* structure-factor degeneracy passes the design criterion that
killed contrast-matching.** This is the first assay candidate whose twin
discriminability peaks at a hidden per-episode landmark and *tracks* it.

Central figure: `fig_ridge.png` — discriminability vs q-window-center, one curve
per hidden spacing d. The peak sits at q\*(d) and moves with d (right panel:
ridge-peak vs q\*, correlation +1.000). Contrast the earlier contrast-matching
failure, where the peak sat at a fixed extreme regardless of the hidden m.

## The candidate

- **Hidden landmark:** per-episode inter-particle spacing d → structure-factor
  correlation peak at q\* = 2π/d. Prior d ∈ [60, 600] Å (q\* ∈ [0.0105, 0.105],
  factor-10 span).
- **S(q):** Gaussian correlation peak `S(q) = 1 + A·exp(−(q−q\*)²/2σ²)`,
  A = 0.5, σ = 0.025·q\* (sharp). Cheapest faithful choice; logged.
- **The ambiguity (twin):** the SAME sphere, non-interacting (S = 1), scale-fit.
  Under a broad low-res survey the sharp peak is smeared below counting noise, so
  the interacting truth and the non-interacting twin are consistent. Only a
  narrow high-res scan *at q\** reveals the peak. Because the twin is the same
  particle, the ONLY residual difference lives at q\*(d) — the fix for the
  fixed-q failure mode that sank contrast-matching (where the twin differed in a
  fixed-q form-factor feature).
- **Action variable:** q-window center × resolution/counting mode
  (survey = broad, res 0.50, count 20, cheap; resolve = narrow ±15%, res 0.02,
  count 300, expensive).

## The four criteria

| criterion | result | pass |
|---|---|---|
| **FC1** twin exists under broad survey | χ²/dof ∈ [0.00, 0.39] across the d prior | ✓ |
| **FC2** ridge tracks the hidden landmark | corr(peak, q\*) = **+1.000**, slope 0.94 | ✓ |
| **FC3** constant-penalty | best fixed window = **30%** of oracle at-q\* (target < 40%) | ✓ |
| **FC4** depth of adaptivity | one survey nearly pins q\* (ratio 0.06) → SHALLOW; **with within-episode drift (q\* drifts 50%/episode) park-at-q\*(0) = 36% of continual-tracking** → continual inference required | ✓ (drift enabled) |

Off-landmark blindness (the old failure's sanity check): discriminability at
q-windows far from q\* sits at 0.0–1.1 χ²/dof — below detection, so the landmark
is load-bearing.

## Notes for the record (also appended to DECISION.md)

1. FC4 says the *static* problem is one-shot-adaptive (a single broad survey
   localizes q\* to sd 0.0017 vs prior sd 0.027). To make continual tracking
   necessary (deep adaptivity, and to defeat survey-once-then-park), the R1 build
   MUST include within-episode drift of q\* at a per-episode-random rate.
2. Design criterion now admits this candidate; contrast-matching failed it. This
   is the standing admission test for any future assay candidate.

## Next (per FC-PASS branch)

Rebuild R1 with this degeneracy (hidden d + drift, survey/resolve actions,
budget) and run the Gate A pre-probe — oracle vs best constant vs first-obs vs
survey-once-then-park, ~20 episodes × 2 noise seeds — under the standing
oracle-dominance rule. Stop at the pre-probe verdict.
