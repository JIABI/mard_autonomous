# Gate 1 complete-case execution amendment V2

Status: frozen prospectively on 2026-08-20, after a terminal structural return and before any Gate 1 development, certification or final outcome was opened.

This amendment narrows the estimand to the value-free complete-XZM frame. It changes no official source, X/Z/M representation, learner, comparator, threshold, endpoint, FDP/value bound, numerical implementation, support floor or primary stage-time unevaluability rule. Where earlier files assign the XZ-without-M records to primary partitions or sensitivity analysis, this amendment controls.

## Complete-case primary frame

The primary frame is exactly 105 complete-XZM singleton components and 4,049 episodes. Only these components receive the unchanged deterministic 42/21/21/21 allocation. The split HMAC key, component serialization, partition quotas and no-rerandomization rule remain unchanged.

The 70 XZ-without-M episodes arise from two missing-only singleton direct IDs with zero overlap with the 105 primary direct IDs and components. They are outside the estimand. They receive no partition, action, action registry, model input, support calculation, FDP/value calculation or sensitivity analysis. The analysis frame is not expanded to 107 components or 4,119 episodes.

Structural reporting may include only an identifier-free, flat `excluded_xz_without_m` aggregate:

- `role = DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION`;
- `direct_ids = 2`;
- `components = 2`;
- `episodes = 70`;
- `overlap_with_primary_direct_ids = 0`;
- `cross_source_candidate_inventory_direct_ids = 1`;
- `overlap_with_primary_components = 0`;
- `signature_only_direct_ids = 1`;
- `identifiers_returned = false`;
- `partitioned = action_authorized = registry_authorized = sensitivity_authorized = false`.

No partition counts, frame digest, action digest, registry digest or sensitivity result may be created for the excluded records.

## Cross-process source reconstitution

Authorized `advance` invocations are separate processes. A live in-memory structural frame is not a durable authority. The DEVELOPMENT process revalidates the same exact six frozen sources and deterministically reconstructs only the 105-component, 4,049-episode primary frame before numeric access. It must match the structural commitment, the complete-case/exclusion contract and the ledger-bound source manifest exactly.

The access receipts remain:

- STRUCTURAL GO requires exact 11 of 11: the three global checks `SOURCE_WHOLE_FILE_HASH`, `GR_IDENTITY_METADATA`, and `GCTX_REPRESENTATION_METADATA`, plus primary X and Z structure/finite-status checks for each of LEARN, CALIBRATION, CERTIFICATION, and FINAL_LOCK. A structural HOLD or STOP may contain only the completed subset of those 11 checks.
- DEVELOPMENT reconstitution-only: exactly the three global checks above.
- DEVELOPMENT full execution: those three global checks plus primary-frame X, Z and M for LEARN and CALIBRATION, exactly 9 of 9.

Numerical-environment and numerical-contract failures occur before source or value access and require a 0-of-9 DEVELOPMENT receipt. An early split/reconstitution failure may return only after the three global DEVELOPMENT checks. A development M-frame failure is a safe route only after the full nine-label receipt is complete. Any other post-read exception fails closed.

## Numeric reader boundaries

- STRUCTURAL scans the complete required primary X/Z signature plan and returns only structural aggregates plus the identifier-free excluded-frame limitation.
- DEVELOPMENT numeric X/Z/M is primary-frame only for LEARN and CALIBRATION.
- SUPPORT reads X plus frozen decision metadata only for primary CERTIFICATION and FINAL_LOCK episodes.
- CERTIFICATION and FINAL read primary-frame Z/M only.

The structural temporary decompressed GCTX is removed before structural sealing. DEVELOPMENT decompresses one verified copy into its private artifact directory; SUPPORT, CERTIFICATION and FINAL use that same read-only file in the same process. Sealing must not call `chmod` on a file already at mode `0400`, because even a no-op permission call can change file identity metadata. Any state-bound source-content, input-tree or prior-artifact digest drift fails closed. Within one process, any live verified source handle or decompressed-GCTX identity-tuple drift also fails closed.

## Primary stage-time unevaluability

The least-favourable rule remains binding only inside the locked 4,049-episode primary frame. After a primary confirmatory action map is frozen, a selected episode with `E=0` has false indicator 1, gross gain -2 and net value -2.02; an inactive episode contributes zero. It is not dropped or replaced. This rule does not convert a pre-excluded XZ-without-M episode into a primary episode.

## Claim and authorization boundary

Any later FDP/value result is conditional on M observability within the 105-component complete-XZM frame. No missing-at-random, missingness-robustness, 107-ID-universe or transportability claim is authorized. The Science Advances route remains `HOLD`.

The sole final success route is `FINAL_PASS_COMPLETE_CASE_ONLY` with detail `FINAL_PRIMARY_COMPLETE_CASE_GATES_PASS`. `FINAL_FAIL_PRIMARY_GATE` and `HOLD_FINAL_TECHNICAL_INFLUENCE` remain unchanged. No conditional known-missing success route exists.

This amendment does not authorize outcome access. Authorization requires a new production runner and RETURN contract implementing V2, a complete package manifest, independent adversarial audit and package-level signature. The terminal V1.2 custody state and runner are not reusable.
