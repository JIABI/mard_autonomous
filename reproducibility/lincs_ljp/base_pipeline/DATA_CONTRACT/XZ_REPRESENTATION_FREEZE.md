# LINCS–LJP Gate 1 X/Z representation freeze

Date: 2026-08-20  
Status: `V2_FRAME_AMENDED_PENDING_NEW_CUSTODIAN_STRUCTURAL_PREFLIGHT`  
Expression values accessed while writing this file: **NO**

## Frozen official payloads

The only permitted expression matrix is the NCBI GEO GSE70138 Level 5 replicate-collapsed signature matrix:

- file: `GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz`
- official SHA-512: `9d078903d3d028f37b0bae584c1afe48f5bab0082e61f6e542de471674c78946cff710132b8e95beb997a39dc2dd6442fdda0fbb1cc9b2399ef21cf636975c9f`

The frozen gene annotation is:

- file: `GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz`
- official SHA-512: `b2df105ebf7a69799b23130d03b7da769bfd6ab83fd69cbb419c91c78ae069ae3e5d474e09d36e3ac4271f3b7fc56b24caaf1ac5ece9554ea7738b15535dfefd`

The hashes come from the official `GSE70138_SHA512SUMS.txt.gz` index. No Level 2, Level 3, Level 4, characteristic-direction or inferred-gene representation may be substituted.

The exact tuple mapping reuses the three frozen Gate 0 metadata payloads and their V1.3 hashes: `sig_info` SHA-256 `b78284478d62029f600d4397334c538d363123110affd2454bf0055bd0678e01`, `pert_info` SHA-256 `000171e8ce17cb00a3e80a907d97f0bc4218077eb4cb2ac03f4e0f9f4f2e5493`, and `cell_info` SHA-256 `88c6ca5ff8bb3cf3af22c2eb8cbe769f9ae8e305a760959b18711877d730d61c`. Their byte sizes, official SHA-512 values and allowed fields are fixed in `OFFICIAL_PAYLOAD_LOCK.json`.

The only outcome source is Nature Communications Supplementary Data 2, `41467_2017_1383_MOESM5_ESM.txt`, 867,410 bytes, SHA-256 `ac74d5e002f9e8125bc544da09fc487ab8fd0521602f9dcf15bb1b674dc0572e`. Its normalized header must exactly equal `cellline, drugname, ljpplate, hmslid, brdid, conc, relcellcnt, grvalue, biological_replicate`. The join uses exact direct `BRDid = pert_id`; names never rescue a row. M for a primary episode is the arithmetic mean of exactly three unique finite `GRvalue` biological replicates, followed by the frozen `[-1,1]` clipping. If a locked primary evaluation episode later lacks exactly three unique finite replicate values, it receives the stage-time least-favourable treatment in the science freeze. `RelCellCnt` is never an outcome or feature.

## Complete-case estimand boundary

The representation and official payloads are unchanged. The V2 frame semantics are fixed by `COMPLETE_CASE_EXCLUSION_CONTRACT_V2.json`: the estimand contains exactly 105 complete-XZM singleton components and 4,049 primary episodes. Only those 105 components receive the frozen 42/21/21/21 allocation.

The 70 XZ-without-M episodes arise from two missing-only singleton direct IDs with zero direct-ID and component overlap with the primary frame. They remain outside the estimand and are not a 106th or 107th component. They receive no partition, action, registry or FDP/value sensitivity calculation. The structural runner may return only their fixed safe aggregate: direct-ID count 2, episode count 70, primary direct-ID overlap 0, category counts of one cross-source candidate-inventory direct ID and one signature-only direct ID, `identifiers_returned=false`, and role `DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION`.

## Feature universe

The model uses exactly the 978 directly measured landmark genes identified by the frozen annotation field `pr_is_lm` with integer value `1`. The custodian preflight must first establish the GCTX orientation: exactly one matrix axis must match the 12,328 unique `pr_gene_id` values and the other must match the 118,050 unique `sig_id` values. It must then verify:

1. exactly 978 unique landmark gene identifiers are present in both the annotation and matrix row index;
2. every selected identifier maps to exactly one matrix row;
3. the 978 identifiers are reordered by ascending numeric Entrez gene identifier before extraction;
4. the same ordered vector is used for 3 h and 24 h;
5. no inferred gene enters X or Z.

Failure of any condition is `STRUCTURAL_STOP`; the feature set must not be repaired after inspecting expression values.

## Episode mapping and replicate handling

The Gate 0 exact tuple and direct BRDid linkage remain authoritative. After NFKC and trimming, `sig_id` must begin `^(LJP(?:005|006))(?:[_:])`; any other string containing `LJP` fails. GR batch accepts case-insensitive `^\s*LJP0*(\d+)\s*$`, requires an integer in 0–999, renders `LJP%03d`, and then requires the result to be exactly `LJP005` or `LJP006`. Mapping then uses exact official `cell_id`, the trimmed canonical UTF-8 official `pert_id`, an explicit-unit `pert_idose`, and an explicit `pert_itime` of 3 h or 24 h. Once the direct ID has been canonicalized by this DATA contract, identity serialization uses those UTF-8 bytes verbatim and performs no second trim, case fold or Unicode normalization.

Dose parsing is zero-tolerance decimal parsing. After NFKC, casefolding, replacement of `µ`/`μ` by `u` and space removal, the only accepted form is `([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*(nm|um|mm)?`. `sig_info` requires a unit; unitless GR `Conc` means micromolar. `nm` is divided by Decimal 1000 and `mm` multiplied by Decimal 1000. The finite nonnegative result is rendered in fixed-point form with trailing fractional zeros and the decimal point removed, then compared exactly with no numeric tolerance. Time accepts the same NFKC/casefold/space handling and numeric decimal form followed by exactly one of `h`, `hr`, `hrs`, `hour`, `hours`; the canonical value must be exactly `3` or `24`.

GR header normalization is also fixed: NFKC, trim, casefold, micro-to-`u`, replace each maximal non-alphanumeric run by `_`, trim leading/trailing `_`, then require the exact ordered normalized header stated above. For each retained primary complete-XZM episode:

- `X` is the Level 5 signature whose frozen metadata resolve to the exact episode at 3 h;
- `Z` is the Level 5 signature whose frozen metadata resolve to the same episode at 24 h;
- each side must resolve to exactly one Level 5 `sig_id`;
- the Level 5 MODZ vector is already replicate-collapsed by the published L1000 pipeline, so no additional mean, median, characteristic-direction or replicate selection is permitted.

A zero or multiple X or Z match for a declared primary episode is `STOP_STRUCTURAL_CONTRACT`. It does not permit nearest-dose, nearest-time, name-based or cross-batch rescue, and no replacement component is introduced. The two excluded missing-only IDs cannot rescue or replace a primary component.

## Numeric handling after an authorized release

The custodian structural preflight may inspect matrix metadata, indices, dimensions, finite-value status and exact primary episode membership. For GR Data 2, Gate 1A separately records whole-file hashing and an automated identity-metadata parse. That parse may index only `cellline`, `drugname`, `ljpplate`, `hmslid`, `brdid`, `conc` and `biological_replicate`, and may use them only to reconstruct primary membership and the fixed excluded-frame counts; `DrugName` and `HMSLID` remain audit/graph fields. It must not index or decode `relcellcnt` or `grvalue`, perform an endpoint reduction, or manually preview any row. The outward report contains aggregates only and returns no expression value, GR scientific value, gene identifier, signature identifier, component membership or final split assignment. Any non-finite entry in a required primary X or Z vector is `STOP_STRUCTURAL_CONTRACT`, because X would not define the frozen action and Z would not define the frozen active branch. The excluded 70 episodes are not scanned as an action or evaluation frame.

If a later value release is authorized:

- per-feature centering and scaling are fit only inside the relevant LEARN training fold;
- 3 h and 24 h features have separate fold-fitted centering and scaling parameters;
- zero-variance training-fold features are set to zero after centering and are recorded, not dropped using global information;
- no outcome-informed feature filtering, PCA dimension choice or gene selection is allowed.

## Decision-time observables

The acquisition action may use only X and the prespecified context available before 24 h processing: cell line, log10 molar dose and LJP batch. Component/BRDid, compound name, HMSL, InChIKey, canonical SMILES, signature identifiers and split identifiers are grouping or audit fields only and cannot be prediction features.

Z, GR values, later QC outcomes and any feature derived from them are forbidden at decision time.

## Preflight return

Before any matrix values are released, the custodian must return only:

- all six source hash checks: matrix and gene annotation SHA-512; `sig_info`, `pert_info` and `cell_info` frozen SHA-256 plus official SHA-512; and GR Data 2 frozen SHA-256. The return reports only PASS/FAIL for each named source, not the digest itself;
- matrix and annotation structural status;
- landmark count and uniqueness status;
- exact primary 3 h/24 h episode-match count by partition aggregate after a private component-disjoint allocation;
- the fixed identifier-free flat `excluded_xz_without_m` aggregate defined above, with no partition counts or membership;
- counts of zero, multiple or non-finite matches;
- whether every permitted context field is present;
- a single `GO_STRUCTURAL_PREFLIGHT`, `HOLD_STRUCTURAL_PREFLIGHT` or `STOP_STRUCTURAL_CONTRACT` route.

`GO_STRUCTURAL_PREFLIGHT` requires exact hashes; an unambiguous `12,328 genes × 118,050 signatures` orientation; 978 unique `pr_is_lm=1` genes; exactly one finite 3 h vector and one finite 24 h vector for every one of the 4,049 primary episodes; the exact 105-component primary frame; the fixed identifier-free 2-ID/70-episode excluded aggregate with zero primary overlap and 1/1 category counts; and all allowed context fields. `HOLD_STRUCTURAL_PREFLIGHT` is reserved for an incomplete or unreadable download before scientific assessment and permits only restoration of the identical frozen file. A complete hash, schema, orientation, membership, count or finite-status contradiction is `STOP_STRUCTURAL_CONTRACT`; it cannot be repaired by changing the representation or expanding the estimand.

Technical success is not authorization to release expression or GR values. Outcome release remains blocked until the model, calibration, support and technical-influence contracts are also frozen.

## Official references

- NCBI GEO GSE70138: <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70138>
- CLUE data levels: <https://clue.io/connectopedia/data_levels>
- CLUE replicate collapse: <https://clue.io/connectopedia/pdf/replicate_collapse>
