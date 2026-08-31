# LINCS–LJP Gate 1 private model layer

This directory implements the private scientific computation layer for the fixed complete-case primary estimand. It does not acquire sources, own the monotone ledger, decide stage access, or write outward returns.

Production initialization verifies these exact frozen bindings:

- `DATA_CONTRACT/OFFICIAL_PAYLOAD_LOCK.json`: `c345a8f2866b2121be3187df05d160838b80b111039d90cfb6482a6dc63d1c0f`
- `MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_V2.json`: `fa24f4a65b732c0c7d0ffb51ee08572b517154c925644a1df15aa22b7aaf80ca`
- `MODEL_CONTRACT/GATE1_MODEL_CONTRACT_V1.json`: `09087a7cd9fc5084f0b8bd71a90781d923ed288138de61053d7c0091a08897c2`
- `MODEL_CONTRACT/NUMERICAL_IMPLEMENTATION_CONTRACT.json`: `5a9bfac342224a91808724970d0829de9420e2305a65c9490d42c87597ecdc91`
- `MODEL_CONTRACT/deterministic_ridge.py`: `0d6e86a1c161ce779d85588f4f3186f22e4d3f24fe288ac4dbe825d69ae72c23`

The machine amendment is validated field-for-field. The runtime then enforces a clean pre-import boundary, verifies the frozen numerical environment, loads the hash-bound ridge reference, and runs the signed ill-conditioned parity fixture before development access.

Implemented contracts include:

- canonical component and episode identities and a hash-bound full-category feature manifest;
- component-disjoint weighted-ridge CV/refit, LEARN pX/pXZ, and seven-by-six nested CAL acquisition scoring;
- the unique frozen 29-threshold rule and exact `ACTION_MAP_V2` serialization;
- exact PRIMARY authority for 105 components and 4,049 episodes across LEARN/CALIBRATION/CERTIFICATION/FINAL_LOCK;
- X-only prediction, component-equal support, KL–Hoeffding FDP, Hoeffding value, and 12-group technical influence;
- the unchanged stage-time primary `E=0` least-favourable contribution;
- fixed descriptive comparators, 100 deterministic hash-random maps, and a 110-record registry per confirmatory primary partition;
- a two-registry primary aggregate plus the separate primary-pair root required by RETURN;
- sealed development, support, and outcome projections with exact-type validators and no excluded-frame fields;
- deeply immutable private fits, manifests, predictions, action maps, registries, and evaluations.

The 2 identifiers, 2 components and 70 `X∩Z`-without-`M` episodes are structural metadata only. They never enter rows, partitions, signature reads, model frames, action maps, registries, support denominators or evaluation APIs. Their identities remain private and are not returned.

## Required integration order

1. Call `initialize_official_runtime(package_root)` before importing NumPy, SciPy, h5py, or modules that import them.
2. Authenticate the exact primary retained frame and feature manifest from the source/frame layer.
3. Fit LEARN and CALIBRATION only after consuming their independent partition and PRIMARY-frame bindings.
4. Generate CERTIFICATION and FINAL_LOCK X-only predictions, action maps, and 110-record registries from their exact primary frames.
5. Run `preoutcome_support` for each primary registry, then call `primary_registry_aggregate_commitment` on exactly `CERTIFICATION/PRIMARY` and `FINAL_LOCK/PRIMARY`.
6. Open Z and M only at the authorized confirmatory stage. Evaluate with the committed primary registry, action-result digest and sealed outcome prediction.
7. Validate sealed SUPPORT/outcome projections, bind each outcome to its retained SUPPORT projection, and validate the dual-partition outcome pair before copying only outward `return_row` fields.

`return_contract_registry_hashes` returns four commitments: the primary pair root, the primary all-methods aggregate root, the calibration-rule digest and the model-pair digest. The RETURN contract binding is SHA-256 `73a9cd5909807d978dc3fd2a1f2957ff80dd24fc09c84543a0548e04eebac1f0`.

## Synthetic validation

The signed tests use constructed identifiers, profiles and endpoints only.
They are pre-issuance and independent-auditor evidence, not a custodian
entrypoint.  The issued package does not ship Ruff or authorize a bare Python,
`PYTHONPATH`, normal-site, or direct unittest invocation.  Audit execution must
use the package's qualified fresh virtual environment with `-I -S -B -X
pycache_prefix=/dev/null` and an isolated loader that adds only the exact
package-local paths without processing `.pth`, `sitecustomize.py`, or
`usercustomize.py`.  Custodians must use only the entrypoints authorized by the
top-level package README. `SIGN.json` signs every model module file except
itself; caches and bytecode are forbidden.
