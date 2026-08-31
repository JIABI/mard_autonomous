# Sealed model and evaluation implementation plan

Status: `WAITING_FOR_FINAL_MODEL_CONTRACT_HASH_NO_OUTCOME_ACCESS`

The implementation imports the final hash-bound numerical reference rather than re-implementing its arithmetic. All model artifacts remain private; only registered commitments and safe aggregates reach the return contract.

## Development

1. Build the frozen 978-feature X and Z arrays in numeric Entrez order, followed by the exact dose/cell/batch columns in the contract order.
2. Fit X-only and X+Z outcome models on LEARN with the frozen component weights, folds, lambda grid, held-out transformation, clipping, and tie rules.
3. Predict CALIBRATION with the all-LEARN refits.
4. Create acquisition targets inside CALIBRATION, then generate nested component-disjoint out-of-fold acquisition scores exactly as frozen.
5. Evaluate the 29 frozen thresholds, choose the unique eligible threshold by the frozen key order, and refit the acquisition model on all CALIBRATION components.
6. Persist canonical, hash-bound private artifacts: feature manifest, preprocessing, fitted models, predictions, rule, and development receipt. No coefficient, lambda, threshold, prediction, or value leaves the sealed state.

Any missing/nonfinite LEARN or CALIBRATION M, component leakage, numerical-profile mismatch, parity failure, unknown category, feature drift, or absence of an eligible rule stops before confirmatory access.

## X-only support and action registry

Apply the frozen rule to the primary CERTIFICATION and FINAL_LOCK frames using X and allowlisted metadata only. Generate no action for the two-component/70-episode XZ-without-M inventory: it is outside the estimand, unpartitioned and ineligible for registries, FDP/value calculations or sensitivity analysis. Each primary method/partition receives a distinct action-map commitment even when it uses the same rule and serialization.

The primary rule must pass separately in CERTIFICATION and FINAL_LOCK:

- at least 14 activated components;
- component-equal episode activation fraction strictly greater than `0.5395375244676814`;
- the frozen batch/cell action-distribution checks.

Support failure stops before certification Z/M access.

## Atomic evaluation

Certification and an authorized final are one process invocation. Certification is evaluated first from its precommitted action registry. The runner does not publish or pause on a passing certification result. It atomically records `FINAL_STARTED` before any final Z/M read.

For each fixed primary episode, inactive value is zero. A selected unevaluable episode contributes false=1, gross gain=-2, and net value=-2.02. Evaluable selected episodes use the frozen clipped-loss gain and cost. Component denominators never change.

Compute the registered FDP UCB, value LCB, action support, evaluability, and 12-group technical-influence diagnostics on each confirmatory primary partition only. The 70 excluded episodes have no action, registry, sensitivity, or evaluation path. Learned comparators are descriptive and cannot authorize a superiority claim.

Only the return-contract projector may create outward files. Evaluation code has no print, free-text, row-export, or generic serialization path.
