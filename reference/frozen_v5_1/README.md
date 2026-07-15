# Frozen v5.1 reference placeholder

Numbered CSVs are intentionally not redistributed in this code-only package.
Populate this directory from your immutable paper release with:

```bash
python analysis_code/prepare_reference.py \
  --frozen-statistics /path/to/output/statistics \
  --corrections /path/to/final/data_corrections \
  --output reference/frozen_v5_1
```

The helper uses the corrected final versions of files 12, 13 and 18 and writes
`reference/schema_contract.json`.
