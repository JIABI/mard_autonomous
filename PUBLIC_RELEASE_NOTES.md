# Public GitHub release notes

## Version 1.3.0 — Science Advances submission release

This release aligns the public code tree with the manuscript **“Held-out
evidence resolves follow-up measurement decisions in biological screens.”** It
adds:

1. the active six-main-figure build system and the publication-facing source
   records used by the final manuscript;
2. all 11,265 Cell Painting assignments and outcome records used by the
   population display, together with 40 manifest-bound raw channel TIFFs for
   the two traceable microscopy examples;
3. the LINCS--LJP base pipeline, all 29 calibration candidates and the
   certification/FINAL aggregate continuation record;
4. the complete 254-family CTRP score table and 433 measured dose-response
   points used in the final external-archive display;
5. one documented manuscript-figure rebuild entry point, current numeric and
   layout QA programs, and updated data-boundary documentation;
6. a top-level MIT License and synchronized citation/package metadata.

The release does not change any frozen assignment, outcome, threshold or
reported result. Third-party raw archives and the unavailable LINCS--LJP
episode/component identity records remain outside the repository, as described
in `DATA_AVAILABILITY.md`.

## Version 1.2.0 — authorization-frontier release

This release aligns the public source tree with the manuscript and evidence
record published on 9 August 2026. It adds:

1. the Main Fig. 2 risk--value frontier reconstruction under the common
   false-activation and executed-value estimands;
2. the post-hoc fixed-assignment cost-sensitivity analysis for all six frozen
   cpg0012 rules;
3. the 80-block plate-map sensitivity analysis, including compact input
   ledgers, sufficient statistics, percentile and BCa summaries, and QA;
4. pinned optional figure dependencies and portable source-relative paths;
5. the current evidence-record DOI,
   [10.5281/zenodo.21859443](https://doi.org/10.5281/zenodo.21859443).

The new sensitivity analyses leave the frozen assignments, gate and
confirmatory estimands unchanged. Generated figures and bootstrap draws are
not stored in the GitHub package.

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
