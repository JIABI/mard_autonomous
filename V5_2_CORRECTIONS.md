# v5.2 corrections

1. Development reference denominators are explicit. In v5.2, `reference_episodes_per_seed`, `reference_seed_count` and `reference_n_total` are stored, and `reference_n10 + reference_n01 <= reference_n_total` is enforced. Compatibility mode exports the historical column set but uses the correct total denominator.
2. The deployment decision ledger records all three decision times by default (3,000 full-run rows). `frozen_v5_compat` exports time 1 only (1,000 rows) solely for schema reconciliation.
3. File 15 derives covered paths from `manifest/canonical_coverage_events.csv`; it never assumes that every refinement row was covered.
4. File 17 includes the Spearman p-value and the exact bank aggregation rule in v5.2.
5. File 18 uses a bank-level Student-t interval with `ddof=1` and records the positive-bank count.
6. File 19 consumes the file 13 built in the same staging run and derives false admissions from file 2.
7. Summary promotion is fail-closed and requires an explicit passing reference comparison.
