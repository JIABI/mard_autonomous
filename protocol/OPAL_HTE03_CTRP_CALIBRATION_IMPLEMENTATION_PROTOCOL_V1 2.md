# HTE03 CTRP calibration implementation protocol V1

**Status: PROSPECTIVE IMPLEMENTATION SPECIFICATION — TO BE HASH-FROZEN BEFORE
CALIBRATION RESPONSE ACCESS**

## Scope

This specification implements the CALIBRATION stage of the frozen HTE03 CTRP
design after the single DEVELOPMENT run was completed and sealed. It does not
refit the response ranker, value models, feature encoder, bootstrap models or
fixed action. It does not access LOCKED_EVALUATION outcomes and cannot
authorize HTE04 outcome access.

## Assignment-before-outcome invariant

For all 244 corrected-registry CALIBRATION families, the runner:

1. loads decision-time observables and the frozen DEVELOPMENT policy bundle;
2. reconstructs response rankings, predicted K values, bootstrap contrast
   standard errors, candidate actions and scores;
3. writes and SHA-256 seals the complete assignment/score ledger;
4. only then converts CALIBRATION normalized AUC values to numbers.

The seal timestamp must precede the outcome-join timestamp. Every assignment
must be exactly reconstructable from observables and the frozen bundle.

## Frozen decision rule

The point model chooses the value-maximizing action, breaking ties toward the
smaller K. If the candidate equals fixed K, or the bootstrap contrast standard
error is non-finite or below \(10^{-6}\), the score is zero and the action
falls back. Otherwise the DEVELOPMENT-frozen score is

\[
S_i=\frac{\widehat V_i(\widehat K_i)-\widehat V_i(K_{\rm fixed})}
          {\widehat{\rm se}_i}.
\]

For threshold \(\tau\), active selection occurs iff the candidate is not fixed,
the score is defined, and \(S_i>\tau\). The strict `>` operator is frozen here
before CALIBRATION outcomes. All thresholds use this same assignment and score.

## Measured calibration

Only the normalized-AUC reference source pinned by the source-mapping
corrigendum is used. For each frozen rank and K in {1,2,4},

\[
V_i(K)=\max_{j\in\mathrm{top}K_i}(1-\mathrm{AUC}^{norm}_{ij})
       -0.01(K-1).
\]

The measured oracle headroom is the largest K value minus the fixed-K value.
NULL, AMBIGUOUS and POSITIVE strata retain the frozen thresholds 0.01 and
0.05. A \(10^{-12}\) numerical tolerance is used only for equality at the
registered boundaries.

## Threshold selection and fallback

For every threshold in `{0,0.5,1,1.5,2,2.5,3,4}`, false activation among NULL
families and the exact one-sided Clopper--Pearson upper bound at alpha 0.005 are
reported. The smallest threshold with at least 104 NULL families and upper
bound at most 0.05 is selected. If the NULL count is below 104 or no threshold
qualifies, the calibrated policy is `ALWAYS_FALLBACK`; no unregistered
threshold is introduced.

Sensitivity, active-selection frequency and measured calibration value are
descriptive. No HTE04 claim is evaluated in calibration.

## Run and governance

Exactly one CALIBRATION run is allowed. A failed implementation attempt before
assignment sealing and response conversion does not consume it; once any
CALIBRATION normalized AUC is converted, the run is consumed and its result
must be retained. Successful calibration freezes the threshold or
always-fallback state and permits only the prospective construction and
hash-freezing of HTE04 locked assignments. LOCKED_EVALUATION outcome access
remains prohibited.

