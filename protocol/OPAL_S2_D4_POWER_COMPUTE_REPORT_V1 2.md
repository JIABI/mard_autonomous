# OPAL-S2/D4 power and compute report V1

**Role:** design-only calculation; no experiment was run.

## Operating-characteristic power

At one-sided `alpha=0.000714285714` and 90% power:

- H1, testing 0.90 against 0.95: `n=571`, critical successes
  `536`, achieved power `0.905843`.
- H2/H3, testing 0.95 against 0.99: `n=365`, critical successes
  `359`, achieved power `0.923536`.

## Net-value power

One-sided `alpha=0.002142857143`, MDE 0.005 and 90% power require:

| SD | n |
|---:|---:|
| 0.020 | 274 |
| 0.035 | 839 |
| 0.070 | 3356 |

The frozen allocation per internal-validation or confirmatory phase is:

| Stratum | Campaigns |
|---|---:|
| LATENT_POSITIVE_ACTIONABLE | 3356 |
| LATENT_NULL | 1678 |
| LATENT_POSITIVE_NONACTIONABLE | 1678 |
| LATENT_POSITIVE_TRANSITION | 365 |
| LATENT_WEAK | 365 |

Total campaigns per evidentiary phase: `7442`.
The equal-weight five-stratum effective n is `3587.15`, exceeding
the worst registered net-value requirement. Equal weighting defines a mechanism population, not a
claim about real facility prevalence.

## Compute and storage

Each campaign contains 16 banks × 64 episodes. A single CRN uniform per bank-episode produces the
three K-specific potential outcomes; q-specific policies are evaluated from those three paths, so
episode rows are not duplicated by q.

- one development iteration (400 campaigns):
  `409600` bank-episodes,
  `0.322` GiB;
- one evidentiary phase:
  `7620608` bank-episodes,
  `5.995` GiB;
- full registered program (two development iterations, one internal validation, one confirmatory):
  `16060416` bank-episodes,
  `12.635` GiB.

All registered checks pass: `True`.
