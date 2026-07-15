# Code-to-paper audit

## Audit conclusion

The supplied `icwm/mrad-release` is not the generator for the current paper. It implements an earlier scalar-action, 20-step scattering study with a two-stage gate and figure-oriented runners. The current manuscript uses three coordinates, three registered decision times, a Stage A/B/C gate, nine policy comparators, three transport ablations and one prospective drift cohort. Reusing the old Fig. 1--5 scripts as R1--R4 would therefore change the scientific object.

The package keeps the historical `mrad/` modules unchanged for traceability and adds a separate `mrad/paper_v5/` layer. New paper runners import only the new layer.

## Existing component map

| Existing component | Audit disposition |
|---|---|
| `mrad/tracker.py` | Retained as legacy implementation reference. The paper-facing tracker is instrumented in `paper_v5/policies.py` because the old tracker assumes the scalar/H=20 environment. |
| `mrad/episode.py` | Retained. Its generic trace pattern informed the new immutable episode record, but it is not called by R1--R4. |
| `mrad/blackbox_filter.py` | Retained as a candidate physical PF. The paper-facing PF comparator has an explicit particle information set and never reads the true label. |
| `mrad/baselines_openloop.py` | Retained. The paper-facing flexible one-look policy commits all three actions from the initial survey. |
| `mrad/admission.py` | Different two-stage gate; not relabelled. The new Stage A/B/C implementation is `paper_v5/qualification.py`. |
| `mrad/discovery.py` | Earlier discovery experiment; not a main result in the revised paper. |
| `mrad/certificate.py` | Earlier bank-admission certificate; not the anytime local certificate in Main Eq. 2. |
| `mrad/banks.py` and `mrad/scenarios/*` | Useful implementation references, but their eight-bank/scalar contracts do not satisfy the frozen ledger schemas. |
| `experiments/fig1..5` | Earlier story line. Excluded from current paper execution. |
| DANOISE/XRD replay | Excluded: the current manuscript states that all numbered ledgers are author-generated simulation data. |

## Paper evidence map

| Results subsection | Source ledgers | Generated summary | New runner |
|---|---|---|---|
| R1 recoverability | 4, 5, 6 | 13 | `experiments/r1_recoverability/run.py` |
| R2 qualification | 1, 2, 7, 8 and coverage provenance | 14, 15, 19 | `experiments/r2_qualification/run.py` |
| R3 policy and transport | 3, 9, 10 | 16, 17 | `experiments/r3_policy_transport/run.py` |
| R4 population and drift | 3, frozen calibration artifact, 11 | 18 | `experiments/r4_population_drift/run.py` |

## Irrecoverable historical information

The supplied manuscript release contains files 1--12 but no executable v5 generator. The old archive does not determine the v5 bank parameters, three-coordinate forward map, fold-training samples, Stage A/B/C interval implementation, policy budgets, three-mode ablation environment or future-shift mechanism. Those objects cannot be recovered uniquely from aggregate ledgers without reverse-engineering outcomes, which would be scientifically invalid.

Accordingly:

- `scripts/reproduce_frozen_analysis.sh` reproduces the published analysis from immutable source ledgers and final corrected summaries.
- `paper_v5_2_complete` generates new source ledgers from a fully declared scientific reconstruction.
- `frozen_v5_compat` uses the historical public schemas and produces a strict reconciliation report; it must not be described as an exact historical regeneration unless that report passes.

## H=20/scalar to three-decision/three-coordinate resolution

The new environment is genuinely three-dimensional and has exactly three decision epochs. It does not truncate a 20-step trace or duplicate one scalar into three columns. Curvature is the Hessian `B_t^T W_t B_t + epsilon I` of the declared local discriminability loss, where `B_t` is the registered 3x3 instrument Jacobian. One-look and adaptive regressions are separately trained on disjoint bank folds and evaluated on fold 3.
