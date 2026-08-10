# OPAL HTE03–CTRP metadata-only compatibility protocol V1

**Status: FROZEN BEFORE CTRP OUTCOME-VALUE ACCESS**

**Evidence role: source compatibility, coverage and family-power audit only**

## 1. Purpose and decision boundary

This protocol governs a prospective audit of the Cancer Therapeutics Response
Portal version 2 (CTRP v2) as a candidate source for an offline
exact-counterfactual evaluation on physically measured outcomes. CTRP measured
the viability of genetically characterized cancer cell lines after compound
exposure. The present audit does not evaluate a policy and does not inspect,
summarize or rank any response value.

The audit can issue only one of the following dispositions:

1. `ELIGIBLE_FOR_HTE03_DESIGN_AND_CALIBRATION`, meaning that metadata structure,
   identifier joins, common measured-action coverage and minimum family counts
   support a later dataset-specific design;
2. `PROVISIONAL_SOURCE_SNAPSHOT_NOT_BOUND`, meaning that structural checks pass
   but the downloaded source has not yet been bound to registered file hashes;
3. `NOT_COMPATIBLE_FOR_EXACT_COUNTERFACTUAL_DESIGN`, with explicit failed checks.

None of these dispositions authorizes an HTE04 locked outcome evaluation.
`formal_evaluation_permitted` is therefore always `false` in this program.

## 2. Public source and permitted reuse

The source is the Broad Institute/NCI CTD2 CTRP v2 expanded dataset, identified
by the archive name
`CTRPv2.0_2015_ctd2_ExpandedDataset.zip`. The public portal describes 481
compounds measured across 860 cancer cell lines. The primary study reports
16-concentration dose--response measurements in duplicate. NCI describes the
CTD2 Data Portal as open access, encourages external investigators to use the
data to develop new methods and tools, and requires acknowledgement of the
CTD2 Network.

The frozen source registry records the official portal, data-use page, primary
publication and expected archive member names. A downloaded archive is not
treated as pinned until its whole-archive hash and the hashes of every required
member have been recorded in a separate source-snapshot freeze.

After this protocol is frozen, source pinning is performed with
`run_opal_hte03_ctrp.sh --pin-source-snapshot`. That operation computes
whole-file hashes only; it does not parse the outcome table. The snapshot is
immutable: a later attempt to bind different bytes under the same V1 snapshot
must fail rather than overwrite it.

## 3. Outcome-blind information contract

The response table `v20.data.curves_post_qc.txt` contains outcome values and
therefore remains a locked outcome-bearing file. During this audit it may be
used only through an explicit identifier projection:

- `experiment_id`;
- `master_cpd_id`.

The program may inspect the header to verify the schema and may stream those two
identifier columns to construct a binary availability mask. It must not load,
parse into an audit frame, retain, hash separately, print or emit any AUC,
EC50, curve parameter, confidence interval, viability, response, sensitivity
or other outcome-value column. Whole-file hashing is permitted because it binds
the immutable source without revealing or analysing values.

Metadata joins may use:

- `v20.meta.per_experiment.txt`: `experiment_id`, `master_ccl_id`;
- `v20.meta.per_cell_line.txt`: `master_ccl_id` and pre-experiment annotations;
- `v20.meta.per_compound.txt`: `master_cpd_id` and compound annotations;
- `v20.meta.per_assay_plate.txt`: plate and batch identifiers, if present.

Any attempt to add an outcome-like name to an identifier allowlist is a hard
error. Audit reports must contain no row-level response, compound ranking,
cell-line ranking or statistic computed from response magnitudes.

## 4. Unit, family and coverage definitions

The candidate decision unit and independent family are both a unique
`master_ccl_id` cancer cell line. A curve, concentration, compound, well,
technical repeat, experiment row or assay plate is not an independent family.
Each `experiment_id` used by the response availability table must map to exactly
one `master_ccl_id`; ambiguous or unmapped experiment identifiers fail closed.

For cell line \(i\) and compound \(j\), the binary metadata-only coverage
indicator is

\[
 A_{ij}=1
 \quad\Longleftrightarrow\quad
 \text{at least one post-QC response row exists for }(i,j).
\]

No response magnitude enters \(A_{ij}\). Candidate capacity sizes are fixed at
1, 2 and 4 measured compound slots. Structural global-bundle compatibility
requires a metadata-only coverage witness: at least four compound identifiers
whose joint support contains the registered minimum total, CALIBRATION and
LOCKED_EVALUATION family counts. Families outside that joint support are not
eligible for this exact-counterfactual design. The witness is found
deterministically from the binary coverage mask; its identities are not emitted
or adopted as policy actions. The audit therefore proves existence but does not
select the concrete scientific bundles. Scientific bundle semantics and a
DEVELOPMENT-only selection rule must be registered separately before HTE03
outcomes are opened.

## 5. Metadata-only family partition

Only family identifiers enter the partition. For each `master_ccl_id`, compute

\[
u_i =
\frac{\operatorname{int}[
\operatorname{SHA256}(\text{namespace}\Vert\text{master\_ccl\_id})]}
{2^{256}}.
\]

The frozen cut points assign `DEVELOPMENT` for \(u_i<0.20\),
`CALIBRATION` for \(0.20\le u_i<0.60\), and
`LOCKED_EVALUATION` otherwise. This rule is deterministic, invariant to input
row order, and cannot use any response value. The concrete partition is not a
locked-evaluation authorization; it is a prospective metadata split that must
later be bound to the pinned source snapshot.

## 6. Necessary family-power gate

The family-level false-activation target is \(r=0.05\). With zero false
activations, the exact one-sided requirement is

\[
n_{\min}(\alpha,r)=
\left\lceil\frac{\log\alpha}{\log(1-r)}\right\rceil .
\]

At the primary one-sided tail probability \(\alpha=0.005\), at least 104
independent NULL families are required separately in CALIBRATION and
LOCKED_EVALUATION. At \(\alpha=0.05\), the sensitivity analysis requires 59.
The metadata audit cannot determine NULL or POSITIVE truth strata because that
would require response outcomes. It therefore checks only necessary family
capacity: at least 210 retained families in total and at least 104 families in
each of the two risk-check partitions. Passing is necessary, not sufficient.

## 7. Fail-closed checks

The audit fails if any of the following occurs:

- a required file or identifier column is missing;
- a permitted identifier allowlist contains an outcome-like field;
- an `experiment_id` is unmapped or maps to more than one cell line;
- a response identifier refers to an unknown compound or cell line;
- duplicate metadata keys have conflicting mappings;
- no four-compound coverage witness jointly supports the registered total,
  CALIBRATION and LOCKED_EVALUATION family counts;
- fewer than 210 retained independent families are available;
- either CALIBRATION or LOCKED_EVALUATION has fewer than 104 families;
- registered source hashes are present and any hash differs;
- any outcome value or outcome-derived ranking is emitted.

Plate/batch metadata availability is reported but is not converted into an
independence claim. A later HTE03 design must still register replicate
aggregation, blocking, interference, observable features, action costs,
opportunity strata, score, threshold grid and a family-level power analysis.

## 8. Registered execution sequence

```bash
./run_opal_hte03_ctrp.sh --freeze-check

./run_opal_hte03_ctrp.sh --pin-source-snapshot \
  --archive /path/to/CTRPv2.0_2015_ctd2_ExpandedDataset.zip \
  --source-root /path/to/extracted/CTRPv2.0_2015_ctd2_ExpandedDataset

./run_opal_hte03_ctrp.sh --audit \
  --source-root /path/to/extracted/CTRPv2.0_2015_ctd2_ExpandedDataset
```

The pinning step must precede the audit. The audit verifies the extracted
members against the immutable snapshot and stops on any byte drift.

## 9. Permitted and prohibited claims

If the audit passes, the only permitted statement is that CTRP has the
metadata-level structure and measured-coverage support needed to proceed to a
dataset-specific HTE03 design and calibration. It is not evidence of active
policy value, online deployment, clinical treatment benefit, beamline
operation, facility economics or prospective physical validation. HTE04
remains a separate, one-time locked evaluation on outcome-unseen families.
