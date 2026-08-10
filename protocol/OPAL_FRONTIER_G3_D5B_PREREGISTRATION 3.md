# OPAL-FRONTIER G3-D5B Preregistration — Finite-Grid Independent Corrective Validation

- **study_id:** OPAL_FRONTIER_G3_D5B
- **study_role:** INDEPENDENT_CORRECTIVE_VALIDATION (PROSPECTIVE_INDEPENDENT_CORRECTIVE_VALIDATION_AFTER_DEVELOPMENT)
- **confirmatory:** false · **author_signed:** false · **development_data_seen:** true
- **validation_fixture_outcomes_seen_before_freeze:** false · **rerun_until_pass_permitted:** false
- **maximum_independent_validation_runs:** 1
- **author_design_direction_recorded:** true (finite-grid primary; superpopulation descriptive) · **author_signature:** false

D5B is not the original D5 confirmatory run, not a D5 rerun, not a result-repair run, and not lock-validation.
It fixes only the mathematically-proven PC1 inference-unit / sample-size / multiplicity / documentation
defects of D5; it does not modify the frozen model, λ, τ, margins or costs, and it does not overturn or
re-interpret the D5 corrective adjudication (PC1 and PC2-NULL NOT_SUPPORTED; PC2-POS/PC3/PC4/PC5 SUPPORTED;
joint_primary_success=false).

## 1. Primary estimand (finite registered mechanism grid with fresh campaign randomness)
For each regime r, F_r is a pre-frozen, never-used eligible fixture set; C is fresh campaign randomness;
D_f(C)=1{ greedy-delta(campaign C on fixture f vs the deployed K0) > τ }. The primary target is the
finite-grid mean of the per-campaign flag probability:

    PC1_r = (1/|F_r|) Σ_{f in F_r} P_C{ D_f(C) = 1 }.

The fixture population is finite and frozen; campaign outcomes are random within a fixture; campaign
replicates are nested in fixtures; the fixture is the inferential cluster. Naïve bank-level, campaign-level
or plain binomial-CP assumptions are prohibited, and the outer Monte-Carlo repetitions are NOT a scientific
sample size. Secondary superpopulation generalization is descriptive transport sensitivity only (never a
primary PASS/FAIL).

## 2. Frozen algorithmic inputs (read from the D5 calibration-only bundle; never recomputed)
global_fixed_K=1; lambda_safe=0.8416212335729143 (gated); diagnostic_tau=0.004514; tau_percentile=0.99;
primary_value_model=GLOBAL_MODEL; primary_information_regime=NO_RUNTIME_PROBE; moe_final_E=0 /
GLOBAL_ONLY_SELECTED_BY_NESTED_CV. Full λ frontier {0, 0.25, 0.8416…, 1.2816…, 1.6449…, 2.7478…}. Margins
unchanged: epsilon=0.0133, rho_min=0.25, delta_F=0.01, null_fp_max=0.05, positive_sensitivity_min=0.90.
banks_per_campaign=200 (the frozen deployment unit; not adjustable).

## 3. τ contract fix
τ is frozen at the executed D5 calibration-only value (0.004514) with tau_percentile=0.99 = 1 − alpha_rate.
The D5 protocol prose "97th percentile" is a DOCUMENTATION_INCONSISTENCY; τ is NOT recomputed. Protocol,
config, code, validator and reports all use 0.99.

## 4. Multiplicity fix (three preallocated α blocks; PC1 split)
PC1 diagnostic block total α=0.01 split as **PC1_NULL_FP α=0.005 + PC1_POS_SENSITIVITY α=0.005**; PC2–PC4
unified shared fixture-cluster max-t α=0.035; PC5 boundary α=0.005; total FWER=0.05. The D5 protocol prose
"one seven-member max-t family" is a DOCUMENTATION_TO_MACHINE_CONTRACT_INCONSISTENCY; the machine contract
(three blocks) is authoritative. Multiplicity is not reconstructed from results.

## 5. Two-stage power design
Stage A calibrates the finite-grid inference method's coverage / type-I at NULL/POSITIVE boundary+interior,
heterogeneous propensities, zero-event and near-degenerate zones (≥2000 reps, MC half-width ≤0.015). Stage B
estimates PC1/PC2–PC5 power per candidate design (F_null, F_pos, M campaigns/fixture, N=200 banks). The
cost-minimal design is selected iff coverage is valid AND PC1 joint power CP-LCB≥0.80 (point≥0.90) AND the
value-family and boundary powers hold, within the unused fixture pool and the M≤16 campaign budget. Power
inputs come only from the frozen mechanism DGP and conservative degradation; the D5 observed 0/24 and 23/24
are exploratory sensitivity only and never drive selection.

## 6. Design feasibility outcome (this study)
The unused pool is NULL=124, POSITIVE=1120 (disjoint from all D5 calibration/validation/smoke fixtures). The
frozen diagnostic's finite-grid truth is: NULL mean per-campaign flag probability ≈ **0.021 ≤ 0.05**
(feasible), POSITIVE mean per-campaign sensitivity ≈ **0.902 — only 0.0021 above the 0.90 target**. Over the
entire candidate grid (F up to census, M up to 16) the maximum PC1 joint power among coverage-valid designs
is ≈ **0.10**; certifying the 0.0021 POSITIVE margin needs ≈ **260 campaigns per fixture (census)** — 16× the
registered M≤16 cap. Because τ and the 0.90 margin are frozen and may not be changed, no design in the
registered fixture/campaign grid and compute budget is feasible:

    STATUS = OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE
    independent_validation_permitted = false

No frozen experiment config, model-bundle deployment run, smoke, or independent validation is executed. D5
results are unchanged. Any future study must re-design the diagnostic (τ / decision rule) — not re-run D5B —
before a per-campaign PC1 POSITIVE claim can be validated, and must choose the finite-grid vs superpopulation
estimand explicitly.
