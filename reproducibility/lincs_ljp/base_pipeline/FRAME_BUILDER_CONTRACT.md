# Private retained-frame builder contract

Status: `FROZEN_FOR_IMPLEMENTATION_NO_VALUE_ACCESS`

The Gate 1 runner must independently rebuild the Gate 0 V1.3 retained cohort from the exact six frozen sources. Gate 0 aggregate counts are reconciliation targets, not a substitute for a private executable frame.

## Permitted structural reads

During structural preflight the GR file is automatically streamed and its exact non-endpoint fields may be parsed only for identity, component construction, prior-exposure resolution, replicate membership, and episode membership:

`cellline`, `drugname`, `ljpplate`, `hmslid`, `brdid`, `conc`, `biological_replicate`.

`drugname` is used only to resolve the three frozen prior-exposure seeds. `hmslid` is used only as a typed dependence edge. Neither field can join an episode. `relcellcnt` and `grvalue` are skipped as opaque byte ranges: they are not decoded, indexed, reduced, previewed, logged, or returned. Whole-file hashing is recorded separately.

The exact three L1000 metadata files may be parsed according to the frozen DATA contract. The Level 5 matrix may be read only through the sealed GCTX APIs.

## Canonical records

The primary episode key is the four-field DATA-contract tuple:

`LJP_BATCH, CELL, OFFICIAL_DIRECT_BRDID, CANONICAL_DOSE_UM`.

The canonical direct ID is the DATA-contract trimmed exact official value encoded as strict UTF-8. The frame layer does not case-fold or normalize it again. Dose canonicalization uses exact Decimal arithmetic. Every model-required primary dose must be strictly positive. The excluded XZ-without-M inventory is not a model frame.

Each L1000 episode-time key must map to exactly one official Level 5 `sig_id`. Its published `distil_id` membership is audited but never collapsed again. Every GR scheduled episode must have exactly three unique biological-replicate tokens for the primary frame; structural preflight records membership only, not endpoint values.

## Component and exclusion reconstruction

Build the typed target-union graph from exact edges:

- official direct BRDid to nonmissing valid HMSL;
- official direct BRDid to valid full official InChIKey;
- official direct BRDid to valid exact official canonical SMILES.

Connected components are dependence groups only. A quality component is any target-union component containing a direct ID with a nonmissing syntactically invalid full InChIKey token. A prior component is any component containing one of the three frozen prior-exposure seeds after unique official-ID resolution. Exclude the union of whole quality and prior components before Gate 1 eligibility.

The reconstructed retained frame must reconcile exactly to Gate 0 V1.3:

- 105 retained singleton dependence components and 105 retained official direct IDs;
- 4,049 primary X/Z/M-presence episodes;
- 70 known X/Z episodes without M presence;
- two batches, six cells, and 12 batch-by-cell groups.

Any discrepancy is `STOP_STRUCTURAL_CONTRACT`; the runner cannot substitute a nearby frame.

## Private sealed outputs

The builder creates, but never returns:

- sorted canonical component bytes and exact component membership;
- deterministic partition and fold membership;
- sorted canonical episode bytes;
- episode-to-component, episode-to-partition, and episode-to-technical-group maps;
- exact X and Z signature IDs;
- exact GR replicate tokens and opaque endpoint byte locators;
- exact episode-set and required-signature-set commitments.

The public structural return contains only named PASS/FAIL/null checks, partition aggregate counts, zero/multiple/nonfinite counts, custody booleans, and a closed route code. No ID, token, standalone identity-membership digest, source digest, local path, or free text leaves the runner. Later stages may return only the registered whole-plan, rule, model, and action-registry commitments required by the frozen audit chain; those commitments are never accompanied by membership or row material.

## Stage-specific endpoint decoding

Endpoint text is decoded only after the private episode key is classified into an authorized partition:

- structural preflight: no `grvalue` decoding;
- development: LEARN and CALIBRATION only;
- dual support: no `grvalue` decoding;
- certification: CERTIFICATION only, after action commitments;
- final: FINAL_LOCK only, after certification GO and atomic `FINAL_STARTED`.

LEARN/CALIBRATION require exactly three unique finite values per primary episode or stop before confirmatory access. CERTIFICATION/FINAL retain the fixed denominator and apply the frozen least-favourable selected-unevaluable rule after action hashing.
