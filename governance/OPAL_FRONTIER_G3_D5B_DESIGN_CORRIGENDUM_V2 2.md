# OPAL-FRONTIER G3-D5B Design-Only Corrigendum V2

Status: **D5B_DESIGN_CORRIGENDUM_V2_PASS** / design verdict **OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE** (unchanged).
Scope: design arithmetic and coverage validity only. No experiment is run; the frozen model, tau, margins and
every D5 / D5-corrective / D5B result are unchanged.

## Fix 1 - exact Monte-Carlo coverage validity
v1 decided coverage_valid from a point error plus an arbitrary tolerance (e.g. POS_boundary one-sided error
0.0148 was called valid against alpha 0.005). V2 uses the EXACT one-sided binomial upper confidence bound on
the interval-miss count (R=40000 outer sims, alpha_MC_coverage=0.01) and requires UCB <= the registered component
alpha (0.005). Corrected coverage-valid candidates: v1 reported **28**; V2 finds **[]** (the Wald census bound
does not achieve valid 0.005-level coverage in the M<=16 range; a properly conservative bound would be valid
but even lower-powered).

## Fix 2 - near-degenerate M rejected
At M in {1,2} the per-fixture flag fraction lies in {0, 0.5, 1}, collapsing the within-fixture variance
estimate and producing spuriously narrow intervals (WITHIN_FIXTURE_VARIANCE_COLLAPSE). These are
coverage_valid=false and their inflated power is discarded.

## Fix 3 - units (per-fixture vs total campaigns)
The ~260 figure is **campaigns per fixture (census)**: about 371/fixture x 1120 POSITIVE fixtures = about 415520
total campaigns (~83104000 banks) for PC1-POS point power 0.90 - the same order as ~302,000 (difference from
normal/Wald vs exact inversion, finite-grid heterogeneity, and the chosen bound). **n_total = 260 TOTAL**
observations give PC1-POS power ~0.0025 (near zero). 260/fixture and 260 total are NOT the same.

## Fix 4 - D5B unused grid exposed
D5B_UNUSED_GRID_MECHANISM_TRUTH_EXPOSED_FOR_DESIGN: the feasibility probe enumerated all unused fixtures and
estimated their diagnostic truth. Fresh campaign seeds do not un-expose the mechanism truth, so this grid is
eligible for future method development and descriptive sensitivity, but NOT for independent mechanism
validation - which is D6''s continuous population.

Verdict frozen: OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE, independent_validation_permitted=false.
