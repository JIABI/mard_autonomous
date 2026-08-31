# LINCS–LJP Gate 1 sealed-runner integration plan

Status: `IMPLEMENTATION_IN_PROGRESS_NO_OUTCOME_ACCESS`

This build will produce one immutable custodian package. The package advances only the next legal state; it accepts no stage, seed, threshold, partition, rerun, repair, or force argument.

## Private state sequence

1. `INIT`: verify package, contracts, environment, and the exact six official sources.
2. `STRUCTURAL`: rebuild the exact retained frame from allowlisted identity metadata, create the deterministic component split, and verify every required X/Z vector without indexing the GR endpoint.
3. `DEVELOPMENT`: use only LEARN and CALIBRATION values to fit the frozen models and freeze one rule.
4. `DUAL_SUPPORT`: create and hash primary-only CERTIFICATION and FINAL action maps from X and decision-time metadata. The excluded XZ-without-M frame receives no partition, action, registry or sensitivity analysis.
5. `CERTIFICATION_INTERNAL`: open certification Z/M only after both support checks pass. No certification result is returned before the transition ends.
6. `FINAL_STARTED`: on internal certification GO, atomically record this state before the first final Z/M read.
7. `TERMINAL`: publish one allowlisted aggregate return. A certification failure keeps final sealed; a crash after `FINAL_STARTED` is not automatically retryable.

The only authorized between-command pause is after a first-invocation structural
GO.  The second invocation runs DEVELOPMENT through any authorized FINAL read
as one non-interactive transition.

## Invocation boundary

The private hash-chain state carries a monotone `advance_invocation_count` with
an exact maximum of two.  The first accepted command atomically records
`INIT/0 -> STRUCTURAL_STARTED/1` before structural capability issue.  Only a
persisted structural GO can accept the second command, which atomically records
`STRUCTURAL_GO/1 -> DEVELOPMENT_STARTED/2` before any development or outcome
access.  A structural HOLD is not a repair or retry point.

The counter may increase only on those two ledger events.  Loading the custody
rechecks every counter edge, so deletion, decrement, duplicated claim events or
phase replay closes before backend access.  Once the count is two, every later
command closes before phase dispatch even if the phase is forged.  HOLD,
terminal, in-flight, count/phase mismatch and cap rejections create no return
and do not change the state ledger or outbox.

## Bound private plans

The frame builder must create sealed, immutable plans rather than loose identifier lists:

- `RetainedFramePlan`: DATA-contract hash, source-manifest hash, exact 105 complete-XZM singleton components, exact 4,049 primary episodes, four primary partition counts and private episode-set commitments. The two-component/70-episode XZ-without-M inventory is separately bound as excluded from the estimand.
- `RequiredSignaturePlan`: exact unique 3 h and 24 h signature membership inherited from the retained frame, with no optional subset at the public structural-check entry point.
- `ActionRegistryPlan`: method, frame, partition, exact episode-set commitment/count, rule commitment, applicability, and exact action-map commitment.

Identity bytes, membership, signatures, actions, predictions, coefficients, thresholds, and model artifacts never enter the outbox.

## Gate 1A custody

Whole-file hashing and metadata parsing are separate machine events. To rebuild the frozen frame, automation may parse only the exact non-endpoint GR fields needed by the DATA contract. It must record that identity metadata was indexed and episode membership was reduced. It must also record that `grvalue` and `relcellcnt` were not indexed, decoded, reduced, previewed, or returned.

The structural outbox contains named PASS/FAIL checks and allowed aggregate counts only. Source digests, source locators, feature digests, identifiers, rows, and local paths stay private.

## Numerical and action invariants

- Canonical direct-ID bytes are the DATA-contract trimmed exact official ID encoded as strict UTF-8. Serialization performs no second normalization.
- Every model-required primary dose is finite and strictly positive before `log10`; any nonpositive primary dose is structural STOP.
- Held-out transformation uses only training-fold preprocessing and the frozen feature manifest.
- The excluded 70 episodes are never serialized into a decision frame and never receive an action hash. Only their fixed identifier-free structural limitation aggregate may cross the outward boundary.
- Action maps must exactly equal their sealed frame membership. Missing, extra, duplicated, forged, or cross-partition episodes stop before outcome access.

## Outward boundary

Every stage return uses one closed schema and a fixed archive file set. A separate validator recomputes the route from allowed aggregates, rejects free text and extra content, and checks custody against the monotone private state. Learned comparators are descriptive unless the contract supplies an independent validation argument; they cannot authorize a superiority claim.

No file in this build authorizes expression or GR-value access until the complete runner, schemas, package, and fresh-extract tests receive independent SIGN.
