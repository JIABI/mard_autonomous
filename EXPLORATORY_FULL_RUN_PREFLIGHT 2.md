# OPAL-G3 D2 exploratory full-run preflight

Status: **READY TO START — NON-EVIDENTIARY**

The exploratory full run uses the complete registered design: 45 cells x 16 banks/cell, 90 OOD
banks, 96 episodes per bank-seed and 8 seeds. Its seed (`20260831`) is distinct from all formal
phase seeds.

## Verified before launch

- The exact locked runtime used by the authors was Python 3.11.5:
  Python 3.11.5, NumPy 1.26.4, pandas 2.3.3, SciPy 1.17.1, Matplotlib 3.10.9.
- Unit and failure-injection suite passes in that runtime.
- Exploratory smoke generation, reduction, validation and all 11 figures pass.
- The formal config remains draft and no author signature or freeze manifest is created.
- The exploratory runner refuses an existing output directory and refuses less than 12 GiB free.

## Size projection from the verified smoke

The verified smoke produced 49,136 counterfactual rows and 43,008 oracle-evaluation rows for 48
banks, 8 episodes and two evaluation seeds. Scaling by bank count, episodes and evaluation seeds
gives approximately:

- 19,900,080 counterfactual rows;
- 17,418,240 oracle-evaluation rows;
- 6.5–8 GiB retained output;
- about 3 GiB additional temporary SQLite space during validation.

At preflight there were approximately 19.7 GiB free. This is above the enforced 12 GiB launch
floor but the volume is already 98% full, so the run must be monitored and unrelated large files
must not be created concurrently.

## Output interpretation

All figures carry a `NON-EVIDENTIARY EXPLORATORY` watermark. Claim states are prefixed
`EXPLORATORY_`; they are suitable for drafting the four Results subsections but are not a
development freeze, internal validation or confirmatory result.
