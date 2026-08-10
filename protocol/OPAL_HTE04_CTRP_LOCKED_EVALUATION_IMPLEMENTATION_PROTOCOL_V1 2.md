# OPAL HTE04 CTRP locked-evaluation implementation protocol V1

## Evidence role

HTE04 is a one-time, offline exact-counterfactual evaluation using measured
CTRP response outcomes. It is not an online deployment and makes no facility
economics claim. The independent unit is one `master_ccl_id`.

## Frozen inputs

The implementation is bound to the corrected HTE03 source mapping, the
successful HTE03 development freeze, the successful HTE03 calibration freeze,
the frozen development policy bundle and the calibrated policy bundle. The
fixed action is `K2`, the selected activation threshold is `0.5`, and
activation uses `score > tau`. These values are read from frozen artifacts,
not restated as editable runtime parameters.

## Two-stage outcome isolation

Before any `LOCKED_EVALUATION` response value is converted:

1. the 254 locked family identifiers are recovered from the frozen registry;
2. decision-time observables are transformed using the frozen development
   encoder, response ranker and value models;
3. candidate actions and scores are computed;
4. the calibrated threshold is applied;
5. the complete locked assignment table is written and SHA-256 sealed.

The assignment freeze records that no locked outcome was accessed. A separate
one-time evaluator may run only when that seal and every bound input hash are
current. The outcome parser rejects rows by family and compound identifiers
before numeric AUC conversion. Development and calibration outcomes are not
parsed in HTE04.

## Measured value and truth

For each family and action `K1`, `K2` or `K4`, measured value is

`max efficacy among the frozen top-K compounds - lambda * (K - 1)`,

where efficacy is `1 - normalized AUC`, repeated curves are aggregated by the
median, and the primary `lambda` is `0.01`. The fixed assignment, learned
assignment and compound ranking never change after the assignment seal.

Primary truth strata use the registered primary-cost oracle headroom:

- `NULL`: headroom at most `g0=0.01`;
- `POSITIVE`: headroom at least `g1=0.05`;
- `AMBIGUOUS`: otherwise.

The same measured quantities are reported descriptively at
`lambda in {0, 0.005, 0.02}` without changing assignments or the binding
primary family.

## Registered inference and claims

The binding NULL-risk statistic is the exact one-sided
Clopper--Pearson upper bound at alpha `0.005`. Risk is supported only if at
least 104 NULL families are observed and that upper bound is at most `0.05`.

The paired value contrast is the family-level mean of measured selected value
minus measured fixed value. Its registered one-sided 97.5% lower confidence
bound is the Student-t bound over the 254 independent family differences,
matching the paired normal/t planning analysis. A zero-variance contrast has
lower bound equal to its common finite value. The value claim is supported
only when this lower bound is strictly positive. A strictly negative
one-sided 97.5% upper bound is a significant adverse result.

The joint external-evidence claim is supported only when both the NULL-risk
and positive paired-value requirements pass. Sensitivity, active selection,
fallback, action frequencies, oracle headroom and recovered fraction are
estimation targets. Sensitivity receives an exact two-sided 95% interval and
has no binding threshold. Recovered fraction is defined only when mean oracle
headroom is positive.

## One-time governance

Synthetic smoke uses the real observable assignment path but synthetic
outcomes containing out-of-partition sentinels. It is non-evidentiary.
The real assignment freeze is created once and cannot be overwritten. The
independent outcome evaluation is created once and cannot be resumed or
repeated. No result-dependent threshold, action, cost, stratum or inference
change is permitted. Regardless of result, the locked evaluation is retained
and reported.
