# HTE04 post-run validator floating-point tolerance corrigendum V1

The one-time HTE04 result and its original validation report are immutable.
An independent rerun of the validator after completion reproduced every
scientific identity but failed `11_summary_exact_reconstruction` because that
check compared nested JSON objects by exact binary equality.

The only observed differences were:

- Student-t critical value: absolute difference below `1e-12`;
- exact-binomial interval endpoint: absolute difference below `1e-12`.

This is a validator defect, not a change to the estimator or result. The
corrective validator therefore:

1. leaves all original HTE04 code, assignments, outcomes, summaries, manifest,
   validation report and final seal untouched;
2. requires all non-numeric fields and all nested keys to match exactly;
3. compares finite numeric leaves with both absolute and relative tolerance
   `1e-12`;
4. rejects non-finite values and rejects any other failed original check;
5. records every unequal numeric leaf and its absolute difference;
6. binds its report to the original final seal and complete output tree.

No threshold, assignment, outcome, confidence level, claim rule or reported
number is changed. No HTE04 rerun is permitted.
