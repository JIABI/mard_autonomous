# Gate 1 integration audit checklist

Internal release checklist. This file is not part of the custodian return.

Threat model: the designated custodian and the immutable, hash-audited production backend are trusted to follow the package. The controls must prevent implementation mistakes, stage confusion, replay, artifact drift and accidental outward disclosure; they do not claim to sandbox a malicious same-user process or stop a custodian who intentionally opens a source file outside the package.

## Frozen bindings

- Exact six-source contract hash, model contract hash, numerical contract hash and deterministic implementation hash match the signed design snapshot.
- Source roles and partition labels use one canonical vocabulary across the verifier, frame builder, model executor, state machine and safe return.
- The estimand is exactly 105 complete-XZM singleton components and 4,049 primary episodes; primary partition unions are exact and pairwise disjoint. The two XZ-without-M components and 70 episodes are disjoint, outside the estimand and unpartitioned.

## Access order

- The command-level invocation count is hash-chain-bound, monotone and capped
  at two.  Its only legal increments are the atomic first structural-start claim
  and the atomic post-structural-GO development-start claim.
- A first structural HOLD cannot be retried in the same custody.  HOLD,
  terminal, in-flight and cap rejections call no backend, issue no capability,
  return no new bundle and leave the state ledger and outbox byte-identical.
- A third command is rejected before phase dispatch for every persisted phase.
  Counter deletion, rollback, repeated claim events and phase replay are covered
  by canonical-chain adversarial tests.
- Structural preflight may hash all six files, inspect the fixed GCTX structure and parse only allowlisted GR identity fields. It must not decode or reduce the GR endpoint.
- Development may access only LEARN/CALIBRATION outcomes.
- Dual support uses CERTIFICATION/FINAL_LOCK X plus allowlisted metadata and freezes exact primary action maps. The excluded XZ-without-M inventory is never partitioned and receives no action, registry, outcome evaluation or sensitivity analysis.
- Certification failure leaves FINAL_LOCK unopened. Certification pass continues to FINAL_LOCK in the same noninteractive execution after an atomic final-start claim.
- Any outcome-bearing failure is terminal and cannot be retried or resumed from an earlier state.

## Model and statistics

- Feature order, transforms, one-hot levels, unknown-category rule, ridge solver, lambda selection, held-out prediction and clipping match the frozen implementation.
- Calibration evaluates the fixed candidate set and screens; no eligible rule stops before certification.
- CERTIFICATION and FINAL_LOCK each require at least 14 activated components and component-equal episode activation fraction strictly above `0.5395375244676814` before Z/M access.
- Primary FDP, value, selected-unevaluable episodes and 12-group influence diagnostics are recomputed from sealed private records. Every selected primary E0 episode receives the frozen least-favourable contribution.

## Outward boundary

- The detailed structural preflight evidence is private runner state. The outward structural projection contains only the six named PASS/FAIL/null checks, the exact 105/105/4,049 primary totals after mapping PASS, and the fixed identifier-free 2-component/2-ID/70-episode exclusion limitation. No membership, feature, source, contract or locator digest is exposed.
- Every stage projects to the closed four-file safe return and an independently recomputed allowlisted route.
- No source digest, identifier, episode row, action map, coefficient, threshold, prediction or scientific value is returned.
- Return directory and archive reject extra files, directories, links, hardlinks, duplicate/case-colliding paths, noncanonical JSON and unbound manifests.
- Failure output contains only allowlisted codes; private paths, chained exceptions and payload text stay inside the sealed workspace.

## Mechanical release

- All module and integration tests pass in a fresh environment with bytecode/cache creation disabled.
- An independent adversarial audit reports no open P0/P1.
- The final source manifest covers the exact package tree; fresh extraction reproduces it and passes the freeze verifier.
- Only then may the package and its SHA-256 sidecar be sent to the designated custodian.
