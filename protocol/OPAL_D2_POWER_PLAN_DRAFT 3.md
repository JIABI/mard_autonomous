# OPAL-G3 D2 Power/Compute Plan (DRAFT — author inputs required)

> **SUPERSEDED.** Replaced by the numerical
> [`OPAL_D2_POWER_AND_FEASIBILITY_REPORT.md`](OPAL_D2_POWER_AND_FEASIBILITY_REPORT.md)
> (worst-case Bernoulli precision, simultaneous-correction z, honest feasibility verdict:
> cell-level descriptive / pooled primary, and the development-vs-confirmatory sizing
> distinction). Kept only for lineage.

Status: DRAFT. Confirmatory/IV blocked until frozen.

## Author inputs still required before D2 freeze
- banks per cell (45 cells) and total development N;
- episodes per bank-policy-friction-seed and evaluation-seed count;
- minimum detectable phase-boundary shift and regret;
- simultaneous-band power over the friction grid and across cells;
- expert-count prior/search (D1 collapsed to 1 expert; revisit);
- probe observation-model parameters and costs in resource units;
- commitment-friction path coefficients;
- feasibility criteria (regret threshold, evidence-cost budget, abstention target);
- compute budget.

## D1-derived inputs (development variance)
- paired Delta(full_opal - reserve_all) at phi=1: mean -0.0036, sd 0.0347, n=300;
- => ~714 banks/arm for 80% power at that (degenerate) effect — but D1 is degenerate;
  D2 sizes must be set from the phase-boundary effect, not the D1 anchor.
