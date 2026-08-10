# OPAL-G3 D2 Schema Changelog

## `OPAL-G3-D2-COST-v2` (this corrective pass)

Cost/ledger schema identifier stamped on every `resource_cost_ledger.csv` row (`schema` column).
The validator rejects any row whose `schema` differs (no mixed old/new ledgers).

### New / changed raw tables
- `resource_cost_ledger.csv` — **new authoritative schema**: `k_reserved,k_exercised,k_cancelled,k_idle,k_spot,
  reservation_resource,setup_resource,idle_resource,net_cancellation_resource,gross_commitment_resource,
  commitment_cost_scaled,spot_resource,decision_cost,delay_cost,information_cost,amortized_training_cost,
  amortized_characterization_cost,total_resource_cost,success,utility,schema`. (Was: rounded averages, no spot in total,
  no cancellation split, no training allocation.)
- `model_training_cost_ledger.csv` — **new**: per-artifact total train/char cost, amortization population, amortized-per-bank.
- `counterfactual_episode_outcomes.csv` — added `posterior_digest`, `k_exercised`, `k_spot` (integer, per episode);
  `env_seed`/`outcome_seed` are K-independent and shared; `policy_seed` is per canonical action path.
- `policy_assignment_ledger.csv` — added `posterior_digest`, `n_probes`, `scenario_id`, `training_cost_allocation_id`,
  `exercise_mode`, `feasible`.
- `action_propensity_log.csv` — added `mc_se`, `mc_replicates`, `seed`, `stop_reason`.
- `reservation_decision_events.csv` — added `posterior_digest`.
- `probe_observation_events.csv` — `acq_strategy` (was `arm_class`); per-coordinate `coord`; φ logged as `NA` for
  φ-independent strategies (order-invariant).
- `crn_seed_manifest.csv` — env/outcome/policy seeds per action path (env shared per bank/eval-seed).

### Commitment contract
- `MODES[*]` gains `disposition_of_unused ∈ {no_charge, cancel, idle}`.

### Config
- `settle.propensity_mc_se_tolerance = 0.05` (validated).
- All decision/margin constants remain in config (no reducer constants).

### Propagation
Raw schemas, reducer (25 summaries), validator, integration guard, freeze bundle, tests and docs all updated to the
new schema. `cost_contract.SCHEMA` is the single identifier; bump it to invalidate old ledgers.
