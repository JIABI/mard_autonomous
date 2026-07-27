# Public GitHub release notes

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

These changes do not alter any reported result, estimand, threshold, cost
contract, fixture assignment or evidence role. The original byte-level frozen
evidence and software payload remain available in the linked Zenodo records.

