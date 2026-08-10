# OPAL HTE public-archive compatibility protocol V1

**FROZEN BEFORE HTE02 OUTCOME ACCESS — COMPATIBILITY AND POWER ONLY**

## Purpose

This protocol governs the five preconditions for an offline exact-counterfactual
evaluation on physically measured high-throughput chemistry:

1. pin the public source, version, licence and file hashes;
2. audit schema, measured action coverage, repeats, physical batches and
   independent families;
3. freeze a defensible unit, action-bundle and family-partition contract without
   using locked outcomes;
4. establish family-level power and risk-control feasibility;
5. run a one-time locked evaluation only if every preceding gate passes.

Reaction rows, wells and technical replicates are never treated as independent
families. The inferential unit is a physical screen or an independently varied
chemical family. A large row count cannot repair a deficient family count.

## Candidate sources

HTE01 is the Ahneman--Dreher--Doyle Buchwald--Hartwig archive at
<https://github.com/doylelab/rxnpredict>. HTE02 is the King-Smith et al. HiTEA
archive at <https://github.com/emmaking-smith/HiTEA>. Both repositories use MIT
licences and contain physically measured reaction outcomes.

HTE01 outcomes were technically exposed while inspecting a carriage-return
delimited file before a dataset-specific mapping was frozen. HTE01 is therefore
permanently restricted to development and descriptive compatibility analysis.
It cannot be relabelled as an independent locked evaluation.

HTE02 remains outcome-blind for this audit. Code may load identifiers,
conditions, reaction descriptors, screen/notebook identifiers and dates, but it
must exclude every column whose name denotes yield, selectivity, conversion,
outcome or score. The audit must stop if an outcome-like column enters its
metadata frame.

## Exact-counterfactual compatibility

The registered capacity actions have sizes 1, 2 and 4. A global-bundle adapter
requires the same measured constituent conditions in every retained unit. A
screen-local bundle would require a separate, prospectively frozen and
scientifically justified condition-selection rule plus a documented order,
carryover and interference contract. Historical row order is not accepted as
experimental order, and lexicographic or hash order is not accepted as a
scientific action merely because it is deterministic.

Technical repeats may be aggregated only within a documented replicate block.
They do not increase the number of independent families.

## Family-level risk feasibility

For a zero-event exact one-sided Clopper--Pearson bound, the minimum independent
NULL-family count is

\[
n_{\min}(\alpha,r)=
\left\lceil\frac{\log(\alpha)}{\log(1-r)}\right\rceil ,
\]

where \(r=0.05\) is the false-activation target and \(\alpha\) is the one-sided
tail probability. The same requirement applies separately to threshold
calibration and locked validation. At least one additional locked POSITIVE
family is required to exercise the active branch; that minimum does not
constitute a precision claim.

No unit-level binomial interval may be reported as binding when multiple units
share a physical screen or chemical family. If the family-level design is not
feasible, the source receives a fail-closed disposition before any locked
outcome is opened.

## Decision rule

Formal evaluation is permitted only if source integrity, licence, complete
measured action support, a defensible static-potential-outcome contract,
family-disjoint partitions, calibration power and locked-validation power all
pass. A failure produces a sealed `NOT_FEASIBLE` result. It is not repaired by
changing confidence levels, treating replicates as independent, inspecting
outcomes to choose a favourable mapping, or silently pooling incompatible
reaction classes.
