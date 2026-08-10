# HTE03 CTRP normalized-AUC source-mapping corrigendum V1

**Status: CORRECTIVE PROTOCOL — MUST BE HASH-FROZEN BEFORE THE REPLACEMENT
DEVELOPMENT RUN**

## 1. Trigger and disposition

The first HTE03 DEVELOPMENT invocation stopped on its first semantically parsed
response because `v20.data.curves_post_qc.txt` contained
`area_under_curve=7.0937` for DEVELOPMENT family 115 and compound 26956. No
output directory or development freeze was created. Calibration and locked
evaluation outcomes were not parsed.

The failure is an implementation/source-mapping defect, not a scientific
failure. The frozen protocol defined efficacy as one minus a normalized
viability AUC and fixed costs and truth margins in that normalized scale. The
implementation connected that definition to the legacy, unnormalised integral
in `v20.data.curves_post_qc.txt`.

This invocation is registered as
`INVALID_IMPLEMENTATION_LEGACY_UNNORMALIZED_AUC_MAPPING`. It does not consume
the single DEVELOPMENT run because it produced neither a fitted policy nor an
output/seal. Exactly one replacement DEVELOPMENT run is allowed after this
corrigendum and a replacement implementation are frozen.

## 2. Authoritative normalized source

The replacement outcome source is the Broad CTRP reference implementation
repository `remontoire-pac/ctrp-reference`, pinned at Git commit
`c86e648b266696742a7679361eb2f2f95fcb2ef4`. Its `auc/README.md` and
`auc/publicRefitCTRPv2AUC.m` establish a common log2-concentration integration
range and divide each fitted integral by that range. The pinned output is
`auc/new-abs-auc-with-qc.txt`.

The normalized AUC has DMSO-like viability near one and complete killing near
zero. It is not a probability: a fitted response can lie outside [0,1], as the
reference output itself documents. Therefore:

\[
R_{ij}=1-\mathrm{AUC}^{\mathrm{norm}}_{ij}
\]

is used without clipping. Official post-QC normalized AUC must be finite.
Non-finite values fail closed. Response-ranker predictions are not clipped.

This correction does not change the compound panel, observable features,
capacity actions, resource counts, \(\lambda_{\rm ref}=0.01\), sensitivity
costs, \(g_0=0.01\), \(g_1=0.05\), model classes, folds, bootstrap count,
score, threshold grid or risk rule.

## 3. Coverage-only reconciliation

Before any normalized response value is converted to a number, the reference
file is projected to `master_ccl_id` and `master_cpd_id`. Complete frozen-panel
support is required. This identifier-only reconciliation retains 623 of the
629 initially registered families:

- DEVELOPMENT: 125 (family 636 excluded);
- CALIBRATION: 244 (unchanged);
- LOCKED_EVALUATION: 254 (five families excluded).

The six exclusions are determined solely by missing normalized post-QC
family--compound coverage. No response magnitude is used. The corrected family
registry supersedes the initial registry for HTE03/HTE04 execution while
preserving every retained family's original hash partition.

## 4. Outcome isolation

The normalized source is monolithic. For each row the implementation decodes
only `master_ccl_id` and `master_cpd_id` first. It converts
`area_under_curve` to a number only if both identifiers belong to the
authorized partition and frozen panel. Synthetic sentinel tests must prove
that calibration and locked values are not converted during DEVELOPMENT.

## 5. Governance boundary

Before this corrigendum, the only retained-cohort value disclosed was the
legacy unnormalised DEVELOPMENT value that triggered the stop. During source
verification, the normalized file header and its first seven rows for family
130 were displayed; family 130 is outside the frozen 629-family cohort. No
retained CALIBRATION or LOCKED_EVALUATION response value has been examined.

The V1 implementation freeze/readiness are superseded because they bind the
wrong source mapping. The outcome-blind scientific design remains frozen,
subject only to this explicit corrigendum. The replacement implementation must
use V2 freezes/readiness and preserve the failed incident record.

