# Analysis-release changelog

## v5.1_analysis_correction (2026-07-15)
- Added `analysis_code/build_summaries.py`: regenerates summary files 13-19
  from frozen source ledgers 1-11 plus manifest metadata (file 12, read for
  the analysis configuration and g' bounds only; nothing is hard-coded).
  Summaries are built in a temporary directory and compared before promotion;
  all non-interval columns reproduce the frozen release exactly (max abs err 0).
- File 18: future-cohort confidence interval corrected to the declared
  bank-level Student-t convention. The pre-correction interval
  [0.00281, 0.02782] corresponded to z=1.96 with a population (ddof=0)
  standard deviation; the corrected interval is [0.00259, 0.02804].
- File 13: CI_low/CI_high re-derived under the same declared Student-t
  convention (over episode-level debiased contributions). The legacy columns
  came from an unidentified method and were cited nowhere in the manuscript,
  tables or figures.
- File 12 (manifest): removed hashes of nine legacy unnumbered summary files
  that are no longer part of the release; added analysis_release_version,
  analysis_release_timestamp, reduction/plot code hashes and explicit file
  roles. Generator freeze metadata unchanged.
