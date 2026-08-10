# OPAL-G3 D2 Estimand and Inference Plan (freeze candidate)

## Primary (cell-balanced, equal weights over 45 cells)
1. equal-total-resource success-and-tail-risk frontier;
2. cell-balanced regret of feasible OPAL vs cross-fitted action-space oracle;
3. recovery of K*(x,phi) phase map (accuracy vs oracle best-K by cell/friction/executor);
4. evidence cost to reach a registered fraction of oracle performance.

## Secondary
friction-response curves; phi* and censoring; executor-specific phase boundaries; abstention/selective-risk; facility-scenario mappings.

## Inference
max-t simultaneous bands over friction grid AND across cells; bootstrap 2000; right-censored phi*; success/resource/tail-risk reported separately; equal-resource conservation identities validated.

## Comparators (equal-budget)
no-reserve; reserve-all; best-fixed-K; fixed-eight; global-single-expert; static-MoE; uncertainty-only; generic-info-gain; random-budget-matched; full-OPAL. Latent-family comparator = oracle/descriptive only.
