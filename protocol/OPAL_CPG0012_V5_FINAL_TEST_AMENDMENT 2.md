# OPAL cpg0012 v5 amended final-test protocol

## Timing and evidence status

This amendment is frozen after the v2 certification NO-GO and the v3/v4
pooled-development threshold searches, but before any `FINAL_LOCK` outcome
profile is decrypted. The original v2 release rule failed and is not
retroactively declared to have passed.

The purpose of v5 is narrower: conduct one auditable test of a single frozen
rule on the still-unopened final partition. Because the rule was selected
using pooled `TARGET_TUNING` and `TARGET_CERTIFICATION` outcomes, this is a
single-held-out amended final test, not the originally planned two-stage
confirmation and not independently brokered external validation.

## Frozen rule

The fitted `MULTI_EXTRA_LEAF2` model bundle, endpoint, cost, outcome labels,
missingness penalty and decision-time observables are unchanged. There is no
refit. The unique rule is the v4 closest candidate:

- predicted NULL probability at most 0.395;
- predicted POSITIVE probability at least 0.6333333333333333;
- predicted gain at least 0.053625;
- OOD percentile at most 1.0.

On the pooled 13,748-unit development population this rule met every
component of the 95% contract except false-discovery UCB: 35.1117% versus the
35% limit. This near miss is retained in the record and is not rounded into a
development pass.

## Preoutcome release requirement

Before use of the final outcome key, the implementation, this protocol, the
configuration, the frozen model, the v4 result, all final assignments and
their hashes must be sealed. From decision-time final base profiles alone,
the frozen rule must produce:

- at least 100 activations;
- activation coverage at least 5%;
- missing decision-time features at most 5%.

Failure of any preoutcome requirement terminates v5 without decrypting final
outcomes.

## Final 95% contract

If preoutcome release passes, final outcomes are decrypted exactly once. The
unchanged fixed-sequence contract requires:

1. false-activation one-sided 95% Clopper--Pearson UCB at most 7.5%;
2. active-set false-discovery one-sided 95% Clopper--Pearson UCB at most 35%;
3. compound-level one-sided 95% BCa executed-value LCB strictly above zero;
4. positive-sensitivity one-sided 95% Clopper--Pearson LCB at least 5%;
5. at least 100 activations and at least 5% coverage;
6. missing or unevaluable fraction at most 5%.

Bootstrap resampling uses compounds as units, 20,000 resamples and the
previously frozen seed. All outcomes, comparator results and component-level
pass/fail values are reported regardless of the overall result.

## Irreversibility

After final outcome decryption there is no threshold tuning, model refit,
endpoint change, confidence-level change, rule substitution or second final
test. A failure is reported as a failure. Passing v5 supports only the
single-held-out amended final-test claim described above.
