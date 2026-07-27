# OPAL-S2/D4 campaign cost contract V1

**Status:** frozen by explicit author direction on 2026-07-24.  
**Unit:** success-value equivalent per original 16-bank campaign bank.

For the primary no-probe study:

```text
C_info,total(q) = 0.1 + 0.5q
Delta_campaign(q)
  = ((16-q)/16) G_A,D(q) - (0.1+0.5q)/16.
```

The 0.5 per pilot bank is the inherited all-inclusive normalized pilot acquisition cost; it absorbs
pilot resource, setup/decision, latency, and information-acquisition operations. The 0.1 term is the
fixed campaign diagnostic cost. The old auxiliary decomposition `0.015q + 0.02q` must not be added
again.

Pilot banks remain on K0. Their K0 baseline utility cancels in the incremental estimand, while the
factor `(16-q)/16` already limits adaptive gain to the deployment complement. No extra “foregone
adaptive gain” is subtracted. Action-dependent costs are already inside `U_i(a)`.

For lifecycle reporting only:

```text
Delta_lifecycle(q,H) = Delta_campaign(q) - 2845.152/H
H*(q) = 2845.152/Delta_campaign(q), if Delta_campaign(q)>0.
```

H is a bank-equivalent deployment count before retraining. The registered scenario set is
`{250,1000,3000,10000,100000}`, with reference H=1000. H is not presented as a single natural truth.

These are inherited normalized simulation-design costs, not measured external facility costs.
Consequently, S2 can support a simulated adoption-boundary claim; a real-facility adoption claim
requires independent cost calibration. This limitation is frozen rather than hidden.
