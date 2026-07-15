# Frozen-v5 reconciliation

No source-ledger experiment was executed while preparing this code package. As a code-QA check, the dependency-clean summary builder was run against the supplied frozen files 1--12 and the final corrected reference files. Generated files 13--19 matched the corrected reference column-for-column and numerically at the declared tolerance; the manuscript headline-number check also passed.

This verifies **analysis reproduction from frozen ledgers**, not regeneration of files 1--11. To generate a machine-readable source-ledger reconciliation for a newly generated run, use:

```bash
./scripts/reproduce_paper.sh \
  --mode frozen_v5_compat \
  --reference reference/frozen_v5_1
```

The command is strict: any structural or numeric mismatch exits non-zero while retaining the complete run under `runs/`. Exact historical regeneration of files 1--11 is not expected until the missing historical v5 generator is supplied.
