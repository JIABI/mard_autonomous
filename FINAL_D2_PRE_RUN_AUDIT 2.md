# OPAL-G3 D2 Final Pre-Run Audit

## FINAL STATE: `READY_FOR_AUTHOR_DECISIONS`

Tests: 150 run, 0 failures, 0 errors, 0 skipped.
Smoke rows: {'counterfactual_rows': 49136, 'cost_ledger_rows': 29568, 'oracle_selection_rows': 5376, 'distinct_action_paths': 3071}

## Acceptance (semantic value checks; every condition executed)

- PASS — all_tests_pass_zero_skips
- PASS — smoke_generates
- PASS — order_invariant
- PASS — deterministic_rerun
- PASS — independent_cost_reconstruction_zero
- PASS — capacity_partition_closes
- PASS — propensity_replay_exact
- PASS — crn_cross_path_and_outcome
- PASS — old_schema_rejected
- PASS — validator_pass
- PASS — oracle_full_ledger_reconstructs
- PASS — oracle_selection_evaluation_separated
- PASS — full_action_oracle_records_selected_tuple
- PASS — dev_feasible_estimates_oof
- PASS — cancellation_semantics_agree
- PASS — training_cost_reconciliation
- PASS — guard_pass_full_opal_uses_moe
- PASS — complete_claim_table
- PASS — claim_states_four_valued
- PASS — maxt_simultaneous_bands
- PASS — ood_selective_risk_real
- PASS — evidence_recycling_computed
- PASS — equal_resource_budget_audit
- PASS — realized_variance_in_power
- PASS — phase_propagated_to_summaries
- PASS — no_unused_scientific_margin_fields
- PASS — c1_gated_by_budget_match
- PASS — coordinate_posterior_bounded
- PASS — evoi_within_utility_bound
- PASS — dr_distinct_from_ips
- PASS — tail_risk_joined_nonconstant
- PASS — c3_requires_supported_crossing
- PASS — evidence_efficiency_has_ci
- PASS — ood_threshold_flag_correct
- PASS — claim_survival_schema_ok
- PASS — equal_resource_matching_algorithm_present
- PASS — no_python_hash_in_scientific_code
- PASS — dr_cross_fitted_deterministic
- PASS — probe_attribution_opal_only_reconciled
- PASS — evoi_validated_not_clipped
- PASS — partial_id_survives_copy_and_support
- PASS — maxt_min_cells_enforced
- PASS — deterministic_under_pythonhashseed
- PASS — ood_threshold_artifact_and_replay
- PASS — c1_common_support_resolved
- PASS — aipw_ledger_and_cross_fitting
- PASS — c7_complete_information_costs
- PASS — power_maxt_simulation
- PASS — phi_star_confidence_set
- PASS — production_min_cells_configured
- PASS — scientific_negative_fixtures_pass
- PASS — freeze_bundle_category_complete
- PASS — model_hash_verification_active
- PASS — iv_confirmatory_cannot_refit
- PASS — placeholders_rejected
- PASS — dependency_chain_enforced
- PASS — freeze_refuses_missing_and_env_drift
- PASS — all_scripts_freeze_protected
- PASS — direct_invocation_refuses_unfrozen_and_mismatch
- PASS — phase_mapping_exact
- PASS — no_formal_phase_frozen_or_run
- PASS — no_hardcoded_acceptance_true

## Executed negative fixtures

- PASS — valid_frozen_load_succeeds: expected LOAD_OK, observed LOADED
- PASS — coordinate_model_mutation_refused: expected REFUSED, observed REFUSED(REFUSED: coordinate_model hash mismatch (got 601a09e62da4 != recorded fc668e0b7d)
- PASS — moe_model_mutation_refused: expected REFUSED, observed REFUSED(REFUSED: moe_model hash mismatch (got 77a93dfbd1bd != recorded 4b846f40147e); mo)
- PASS — parent_manifest_fit_phase_mutation_refused: expected REFUSED, observed REFUSED(REFUSED: parent model_fit_phase=internal_validation (must be development))
- PASS — training_ledger_mutation_refused: expected REFUSED, observed REFUSED(REFUSED: development training-cost ledger changed since manifest)
- PASS — iv_bank_leakage_into_training_refused: expected REFUSED, observed REFUSED(REFUSED: 1 current-phase bank(s) present in development training set (leakage))
- PASS — missing_dev_artifacts_refused: expected REFUSED, observed REFUSED(REFUSED: internal_validation requires frozen development artifact /tmp/OPAL_NONE)
- PASS — placeholder_field_refuses_freeze_even_with_correct_ack: expected REFUSED, observed REFUSED
- PASS — inherited_margin_status_refuses_freeze: expected REFUSED, observed REFUSED
- PASS — iv_freeze_refused_without_completed_development: expected REFUSED, observed REFUSED(['development freeze manifest missing', 'development generation manifest missing (dev not run)', 'development reducer integrity not PASS'])
- PASS — confirmatory_freeze_refused_without_completed_iv: expected REFUSED, observed REFUSED(['(dev/IV) development freeze manifest missing', '(dev/IV) development generation manifest missing (dev not run)', '(dev/IV) development reducer integrity not PASS'])
- PASS — clean_bundle_verifies: expected PASS, observed PASS
- PASS — environment_drift_refused: expected FAIL, observed FAIL
- PASS — run_opal_g3_d2_development.sh_mutation_invalidates_bundle: expected FAIL, observed FAIL
- PASS — final_pre_run_audit.sh_mutation_invalidates_bundle: expected FAIL, observed FAIL
- PASS — preflight_opal_g3_d2_development.sh_mutation_invalidates_bundle: expected FAIL, observed FAIL
- PASS — pointwise_sig_without_simultaneous_is_not_support: expected INCONCLUSIVE, observed INCONCLUSIVE
- PASS — censored_boundary_not_labelled_crossing: expected None+censoring, observed None,no_crossing_same_sign_supported
- PASS — iv_dev_seed_overlap_refused: expected REFUSED, observed REFUSED(['IV seed overlaps development seed'])
- PASS — reduce_refuses_phase_config_mismatch: expected REFUSED, observed REFUSED

## Acceptance blockers (must be empty for any ready state)

- none

## Author-freeze blockers (unresolved author decisions; freeze prohibited until resolved)

- C4_registered_boundary_shift:AUTHOR_PENDING_DECISION
- C7_evidence_efficiency:AUTHOR_PENDING_DECISION
- d2_inference.margin_status != AUTHOR_CONFIRMED
- d2_inference.phase_boundary_shift_interpretation AUTHOR_PENDING
- d2_inference.minimum_oracle_recovery_fraction AUTHOR_PENDING
- d2_inference.maximum_information_cost AUTHOR_PENDING
- d2_inference.equal_resource_target_budget AUTHOR_PENDING
- d2_inference.equal_resource_resource_definition AUTHOR_PENDING

No formal phase frozen or run. No AUTHOR_CONFIRMED. Integrity PASS and scientific SUPPORT are distinct. External public-data layer fail-closed (submission package incomplete; does not block development).
