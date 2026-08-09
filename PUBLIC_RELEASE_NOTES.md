# Public GitHub release notes

## Version 1.1.0 — revised manuscript release

This release adds the complete source implementation for target-calibrated
authorization on cpg0012:

1. design-only, self-blind partitioning and profile-extraction programs;
2. development-only gate selection and the frozen v5 final evaluator;
3. frozen configurations, protocol amendments and outcome-access guards;
4. the independent read-only final-result auditor and associated tests;
5. the current manuscript plotting programs, including the revised Main
   Figure 6 common-contract comparison;
6. source-record-first reconstruction of Main Fig. 3 and Extended Data
   Fig. 7, including the exact finite-population boundary, frozen CTRP
   structures, complete corrected-AUC matrix and measured-response exemplar.

The result-bearing model bundle, sealed assignments, final outcomes and audit
record are intentionally kept in the companion Zenodo evidence record. Raw
third-party data remain excluded.

## Version 1.0.0 — prior public-source preparation

This directory was created from the byte-verified Zenodo software payload
`01_opal_source_code_v1.tar.gz`, whose SHA-256 digest is:

`d7d172d4b9886d437f715afe22cd0e952ba73c9f5f90313d0abfb2f27268180c`

The following publication-only changes were made after extraction:

1. added the GitHub README, package metadata, citation file, data-availability
   statement, contribution guidance, CI workflow and source-only test runner;
2. replaced author-machine absolute paths in public documentation and
   governance copies with portable placeholders;
3. made the Study 4P transcript audit default to the included public transcript
   copy, with `OPAL_STUDY4P_TRANSCRIPT` available as an explicit override;
4. replaced deprecated scalar Boolean inversion in `src/opal/exercise.py` with
   the behaviour-equivalent `not force_exercise` expression;
5. excluded generated outputs, third-party raw archives, credentials, private
   seeds, caches, abandoned Remote Lab preparation code and meeting materials.

Those changes did not alter any reported result, estimand, threshold, cost
contract, fixture assignment or evidence role. The original byte-level frozen
evidence and software payload remain available in the linked Zenodo records.
