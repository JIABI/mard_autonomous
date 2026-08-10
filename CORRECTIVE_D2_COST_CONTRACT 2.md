# OPAL-G3 D2 Authoritative Cost Contract (`OPAL-G3-D2-COST-v3`)

**Capacity partition (v3):** every episode closes exactly
`k_exercised + k_cancelled + k_idle + k_released_no_charge = k_reserved`, with `k_spot` separate
(beyond reservation). Unused reserved capacity disposition per mode: fully_reversible →
`k_released_no_charge` (no charge); soft → `k_cancelled` (partial refund); strong/hard → `k_idle`
(charged). The exercise executor emits raw `k_unused`; `cost_contract.split_unused` is the single
authoritative rule that classifies it — exercise output, episode ledger, counterfactual events and
the validator agree for all four modes.


Single source of truth: `src/opal/cost_contract.py`. Generation, reservation, exercise,
reduction, validation and oracle evaluation all call `episode_ledger`. There is no parallel
cost formula. Accounting is **episode-level** on integer capacity quantities; a rounded average
is never fed into a nonlinear cost rule.

## Quantities (per episode, integer)
`k_reserved`, `k_exercised`, `k_cancelled`, `k_idle`, `k_spot`, with
`k_exercised + k_cancelled + k_idle = k_reserved` (all ≥ 0) and `k_spot ≥ 0` is capacity used
beyond the reservation.

Unused reserved units (`k_reserved − k_exercised`) are split by the registered per-mode
`disposition_of_unused`:
- `no_charge` (fully_reversible): reservation charges only exercised capacity; cancelled = idle = 0.
- `cancel` (soft): unused → cancelled (partial refund).
- `idle` (strong, hard): unused → idle (charged).

## Identity
```
reserved_charged            = k_exercised (reversible) else k_reserved
reservation_resource        = reservation_cost_per_unit * reserved_charged
setup_resource              = setup_cost_per_block * [k_reserved > 0]
idle_resource               = idle_reserved_cost_per_unit * k_idle * (1 - idle_refund)
cancellation_gross_resource = cancellation_cost_per_unit * k_cancelled
cancellation_refund_resource= cancellation_refund_fraction * cancellation_gross_resource
net_cancellation_resource   = cancellation_gross_resource - cancellation_refund_resource

gross_commitment_resource   = reservation_resource + setup_resource + idle_resource + net_cancellation_resource
commitment_cost_scaled      = phi * gross_commitment_resource                 # phi scales commitment ONLY

spot_resource               = spot_purchase_premium * (1 + spot_premium_mult[mode]) * k_spot   # UNSCALED
decision_cost               = adaptive_decision_cost * k_exercised
delay_cost                  = delay_cost_per_unit * delay_units

total_resource_cost         = commitment_cost_scaled + spot_resource + decision_cost + delay_cost
                              + information_cost + amortized_training_cost + amortized_characterization_cost
utility                     = success_value * success - total_resource_cost   # success NEVER scaled by phi
```

## φ-scaling rule
φ scales only reservation, setup, idle and net-cancellation (via `gross_commitment_resource`).
Spot, decision, delay, information/probe, training and characterization costs are **not** scaled
by φ. Success value is never multiplied by φ.

## Hard-mode spot
`hard_commitment` has `spot_allowed = False`. `episode_ledger` raises before writing any ledger
if `k_spot > 0` under hard mode; the executor also derives spot permission from the contract, so
a caller cannot enable spot under hard.

## Training / characterization cost allocation (model-dependency registry)
`model_training_cost_ledger.csv` records total training-label + characterization cost, the
amortization population (in-support deployed banks) and the amortized-per-bank cost. Each
**learned** arm (full_opal, am_evoi, fixed_full_probe_panel, uncertainty/info-gain acquisition,
static_moe_qualifier, best_fixed_k) bears the full amortized infrastructure cost via
`amortized_training_cost` + `amortized_characterization_cost`; **non-learned** arms (one_look,
reserve_all_*, random, descriptive oracles) bear zero. Costs are not divided among competing arms
and are not multiplied across φ/executor/plot views for a single estimand; every ledger row
carries a `scenario_id` and `training_cost_allocation_id`.

## Independent recomputation
`cost_contract.recompute_total`, `recompute_commitment` and `utility` reconstruct the identity
from primitive columns. The reducer and validator use them and refuse on any mismatch > 1e-9;
they never reuse the stored total.

## Ambiguity policy
Where a prior protocol statement was ambiguous, the direction-neutral interpretation above was
chosen and documented; it is never the interpretation that makes OPAL look better. The phase
stays unfrozen for author review.
