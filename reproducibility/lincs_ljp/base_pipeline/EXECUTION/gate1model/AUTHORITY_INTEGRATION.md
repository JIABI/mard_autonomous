# Gate 1 primary-frame authority handoff

The production model entries accept only one-use tokens minted by the fixed frame/state adapter. Plain mappings, caller-authored counts, synthetic tokens, wrong-stage leases and replayed tokens fail closed.

The adapter implements `ProductionBindingAuthority`:

- `verify_partition_binding(...)` authenticates the exact partition component set, contract/source/plan/frame commitments, use scope and live ledger lease.
- `verify_frame_binding(...)` authenticates the exact primary episode set against the same commitments and partition stamp.

There is one frame kind: `PRIMARY`, with frame ID `PRIMARY_LOCKED_4049`. The model has no alternative frame action, registry or evaluation authority. LEARN contains 42 components; CALIBRATION, CERTIFICATION and FINAL_LOCK contain 21 each. Their component sets are pairwise disjoint and together cover the exact 105-component primary universe.

Every frame digest is recomputed from:

1. `LINCS_LJP_EPISODE_FRAME_V1` followed by NUL;
2. length-prefixed primary frame ID and partition;
3. raw DATA, MODEL, source-manifest, plan, retained-frame and component-set digests;
4. UINT32-BE component and episode counts;
5. canonical episodes in ascending byte order, each length-prefixed.

The fixed adapter recomputes the builder-level component, primary-episode, signature-plan and V2 retained-frame commitments before minting or consuming a model token. It also verifies the official structural exclusion aggregate while retaining no excluded identifiers.

## Scope and lease rules

Allowed scopes are the literal `authority.USE_SCOPES` set. They cover:

- LEARN/CALIBRATION primary fitting and comparator fitting;
- CERTIFICATION/FINAL_LOCK primary X prediction and pre-outcome support;
- CERTIFICATION/FINAL_LOCK primary outcome prediction and evaluation;
- the reserved calibration outcome-prediction scope, which the issued backend does not mint.

Prediction/action generation forbids a registry digest to avoid a provenance cycle. Pre-outcome support requires the exact registry digest and records it against package, source, retained frame, partition and primary frame kind. Confirmatory prediction/evaluation can be minted only after that same registry commitment exists. Registry commitments for CERTIFICATION and FINAL_LOCK must be distinct.

## Model artifact chain

The deployable action path consumes a sealed calibration rule and a sealed X-only prediction. It recomputes scores and actions and binds the calibration fit, threshold index/value, feature manifest, model pair, prediction artifact and exact primary frame.

Each confirmatory partition builds one 110-record pre-outcome comparator registry. `ORACLE_NET_GAIN_MATCHED` remains `DESCRIPTIVE_NOT_IMPLEMENTED` and cannot authorize a claim.

Before outcome access, integration calls `primary_registry_aggregate_commitment` with exactly:

- `CERTIFICATION/PRIMARY`
- `FINAL_LOCK/PRIMARY`

Both registries bind one calibration-rule digest and one model-pair digest. The aggregate protocol is `LINCS_LJP_GATE1_PRIMARY_REGISTRY_AGGREGATE_V1_20260820`. The registry-pair root protocol is `LINCS_LJP_GATE1_RETURN_PRIMARY_REGISTRY_PAIR_V2_20260820`.

`return_contract_registry_hashes` returns exactly:

- `primary_action_registry_manifest_sha256` (the pair root);
- `all_methods_action_registry_manifest_sha256` (the aggregate root);
- `calibration_rule_sha256`;
- `model_pair_sha256`.

The model-to-RETURN method mapping remains identifier-only:

- `RISK_ONLY_DESCRIPTIVE_SCAN` → `RISK_ONLY_LTT`
- `VALUE_ONLY_DESCRIPTIVE_SCAN` → `VALUE_ONLY_SIMULTANEOUS_SAFE_IMPROVEMENT`

## Safe projections

`support_return_projection` consumes one partition's committed primary rows and registry. Its row contains primary component/episode/action/support counts, technical-group coverage and the primary registry leaf.

`outcome_return_projection` consumes one committed primary evaluation. Its row contains the primary registry/evaluation commitments, selected/evaluable counts, FDP/value bounds and 12-group diagnostics. The selected primary `E=0` route remains least favourable internally.

Consumers must:

1. validate exact `SupportReturnProjection` types and retain their sealed objects;
2. validate exact `OutcomeReturnProjection` types and pair them with the retained support projection;
3. validate the dual CERTIFICATION/FINAL_LOCK outcomes, including distinct primary registry and evaluation domains;
4. copy only the validated `return_row` mappings into RETURN.

The adapter has no runtime install/uninstall seam. Production wiring occurs once in `frame_state_authority.py`; any changed authority or contract digest requires a new signed integration review.
