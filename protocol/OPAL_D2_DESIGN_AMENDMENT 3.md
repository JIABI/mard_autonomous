# OPAL-G3 D2 Design Amendment (DRAFT — NOT FROZEN, NOT RUN)

Date: 2026-07-20
Status: DRAFT proposal for author freeze. No D2 data generated.

## Motivation (from D1)
The D1 development finding is that the OLD hand-mixed population has no allocatable
heterogeneity: ~99.7% of banks are optimal at K=2, feasible observable routing gains
~0.0001 success, and the decision-relevant observability gate fails even with a
corrected observable-only extractor (Spearman 0.63, best-K accuracy 0.99 vs majority
0.9967). D1 remains a legitimate low-friction, adaptation-broadly-beneficial ANCHOR
in the phase diagram. It is NOT evidence that OPAL fails in general; it is evidence
that the sampled region has no routing problem.

## D2 research object (not a hand-mixed population)
Learn the adaptive-capacity phase boundary K*(x, phi) over the FULL domain of
mechanism coordinates and commitment friction, and approach the optimal resource
allocation with least evidence cost. The domain must cover BOTH sides of the phase
boundary (regimes where reservation should be withheld AND regimes where it pays).
This is not manufacturing heterogeneity: "when should adaptive capacity be bought"
inherently spans the boundary.

## Registered, cell-balanced core mechanism grid (dimensionless)
- execution/process noise ratio: {0.25, 0.5, 1, 2, 4}
- normalized drift: {0, 0.5, 1.5}
- substitutability: {0, 0.5, 0.9}
=> 45 core cells, EQUAL-WEIGHTED. Observable support/OOD status is an additional
registered axis for abstention. Cell weights are NOT tuned; primary summaries are
cell-balanced. Operational population-weighted summaries are SECONDARY and require an
independently documented population distribution.

## Commitment-friction path (interpretable)
Register a path: fully reversible -> partially committed -> strongly committed ->
hard commitment, specifying how reservation, idle, cancellation and spot costs change
along it. Success value is never multiplied by friction (only commitment components).

## Primary estimands
1. equal-total-resource success-and-tail-risk frontier;
2. cell-balanced regret of feasible OPAL vs the cross-fitted action-space oracle;
3. recovery of the optimal reservation phase map K*(x, phi);
4. evidence cost to reach a registered fraction of oracle performance.

## Secondary estimands
friction-response curves; phi* and censoring; executor-specific phase boundaries;
abstention/selective-risk curves; facility-scenario mappings.

## Comparators (equal-budget; conserve qualification, label, reservation, exercise)
no reserve; reserve all; best fixed K; fixed-eight qualifier; global single expert;
static MoE; uncertainty-only acquisition; generic information-gain acquisition;
random exactly budget-matched; full OPAL. Latent-family comparators are oracle/
descriptive only.

## Probe information contract (>=3 heterogeneous probes identifying different coords)
- repeated tracker probe -> measurement/execution-noise coordinate;
- temporal probe -> drift/innovation coordinate;
- alternative-action/substitute-response probe -> substitutability coordinate.
Each probe registers observable input/output, likelihood/observation model, cost,
latency, posterior update, information-support conditions and a public-data analogue
where available. Probe costs are in RESOURCE units first; any success-utility
conversion is secondary sensitivity analysis.
