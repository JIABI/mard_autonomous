# OPAL-S2/D4 sequential risk contract V1

**Status:** frozen by explicit author direction on 2026-07-24.

The frozen pilot looks are:

```text
N=16, Q={2,4,6,8,10,12,14}.
```

`q=16` is prohibited because it leaves no deployment complement. Feasibility is evaluated at every q
as a set; monotonicity is not assumed.

## Single primary error budget

The familywise budget is 0.05:

| Component | Alpha |
|---|---:|
| finite composition M and realised pilot composition H over all looks | 0.020 |
| H1/H2/H3 operating-characteristic family | 0.015 |
| net value and policy-safety family | 0.015 |
| learned primary value nuisance | 0.000 |

For composition inference, 0.020 is divided across seven looks, then equally between M confidence
and H prediction: `alpha_M=alpha_H=0.0014285714285714286` per look. The exact exhaustive certificate
must pass for every finite composition and each p in `{0.70,0.80,0.92}`.

For H1/H2/H3, the per-endpoint-per-q one-sided level is
`0.015/(3×7)=0.0007142857142857143`; exact Clopper–Pearson bounds are required. Weak and transition
strata are descriptive and have no pass requirement.

For net value and safety, the per-q one-sided level is
`0.015/7=0.002142857142857143`. The primary margin and registered harm tolerance are both zero.

## Sequential rule and safety statement

At look q, active deployment is permitted only if:

1. the lower bound obtained by taking the infimum of `Delta_campaign` over the exact covered
   `(M,H_q)` set is strictly positive;
2. the registered operating-characteristic gate passes; and
3. the policy-safety gate passes.

An unresolved final look routes to K0. On the joint coverage event, the active rule therefore has
`Delta_campaign(T)≥0`; failure of that statement is contained in the registered familywise error.
This is a cohort-level finite-population guarantee. Per-bank independent normal LCBs and treating
zero sample variance as zero uncertainty are prohibited.

The reported objects are the full sets `Q_OC`, `Q_net`, and `Q_adopt=Q_OC∩Q_net`. Empty sets are
scientific boundary findings and may not trigger a q-grid or target change.
