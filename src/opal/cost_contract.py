"""OPAL-G3 D2 AUTHORITATIVE cost contract (single source of truth).

Every production path — generation, reservation, exercise, reduction, validation, oracle —
computes cost through `episode_ledger`. There is no parallel formula. Accounting is
EPISODE-LEVEL on integer capacity quantities (never a rounded average of quantities fed to a
nonlinear cost rule).

Registered friction path:
  gross_commitment_resource = reservation + setup + idle + net_cancellation
  commitment_cost_scaled    = phi * gross_commitment_resource
  total_resource_cost       = commitment_cost_scaled + spot_resource + decision_cost
                              + delay_cost + information_cost + amortized_training_cost
                              + amortized_characterization_cost
  utility                   = success_value * success - total_resource_cost      (success never *phi)

Unused reserved capacity disposition is registered per mode:
  no_charge (reversible: pay only exercised), cancel (soft), idle (strong/hard).
"""
from __future__ import annotations

from .commitment import MODES

SCHEMA = "OPAL-G3-D2-COST-v3"


def split_unused(mode, k_reserved, k_exercised):
    """Split unexercised reserved units into (cancelled, idle, released_no_charge) per the
    registered disposition. Mutually exclusive, non-negative; the full partition closes:
        k_exercised + cancelled + idle + released_no_charge == k_reserved."""
    unused = max(int(k_reserved) - int(k_exercised), 0)
    disp = MODES[mode]["disposition_of_unused"]
    if disp == "no_charge":
        return 0, 0, unused                  # fully reversible: released at no charge
    if disp == "cancel":
        return unused, 0, 0                  # soft: cancelled (partial refund)
    return 0, unused, 0                      # strong/hard: idle (charged)


def episode_ledger(*, mode, phi, contract, k_reserved, k_exercised, k_spot,
                   information_cost=0.0, amortized_training_cost=0.0,
                   amortized_characterization_cost=0.0, delay_units=0):
    """Full episode-level cost ledger from integer capacity quantities."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    kr, ke, ks = int(k_reserved), int(k_exercised), int(k_spot)
    if kr < 0 or ke < 0 or ks < 0:
        raise ValueError("capacity quantities must be non-negative")
    if ke > kr:
        raise ValueError(f"k_exercised ({ke}) exceeds k_reserved ({kr})")
    m = MODES[mode]
    if not m["spot_allowed"] and ks > 0:
        raise ValueError(f"spot capacity not allowed under {mode} (k_spot={ks})")   # hard rejects BEFORE ledger
    k_cancelled, k_idle, k_released_no_charge = split_unused(mode, kr, ke)
    if ke + k_cancelled + k_idle + k_released_no_charge != kr:
        raise ValueError("capacity partition does not close: used+cancelled+idle+released != reserved")

    res_unit = float(contract["reservation_cost_per_unit"]); setup = float(contract["setup_cost_per_block"])
    idle_unit = float(contract["idle_reserved_cost_per_unit"]); cancel_unit = float(contract["cancellation_cost_per_unit"])
    spot_base = float(contract["spot_purchase_premium"]); dec_unit = float(contract["adaptive_decision_cost"])
    delay_unit = float(contract.get("delay_cost_per_unit", 0.0))
    cancel_refund_fraction = float(m["cancellation_refund"])

    # reversible charges only exercised capacity; others charge the full reservation
    reserved_charged = ke if m["reserve_charges_only_used"] else kr
    reservation_resource = res_unit * reserved_charged
    setup_resource = setup * (1 if kr > 0 else 0)
    idle_resource = idle_unit * k_idle * (1.0 - float(m["idle_refund"]))
    cancellation_gross_resource = cancel_unit * k_cancelled
    cancellation_refund_resource = cancel_refund_fraction * cancellation_gross_resource
    net_cancellation_resource = cancellation_gross_resource - cancellation_refund_resource

    gross_commitment_resource = reservation_resource + setup_resource + idle_resource + net_cancellation_resource
    commitment_cost_scaled = float(phi) * gross_commitment_resource                 # phi scales commitment only
    spot_resource = spot_base * (1.0 + float(m["spot_premium_mult"])) * ks           # unscaled
    decision_cost = dec_unit * ke
    delay_cost = delay_unit * int(delay_units)
    total = (commitment_cost_scaled + spot_resource + decision_cost + delay_cost
             + float(information_cost) + float(amortized_training_cost) + float(amortized_characterization_cost))
    return {
        "schema": SCHEMA, "mode": mode, "phi": float(phi),
        "k_reserved": kr, "k_exercised": ke, "k_cancelled": k_cancelled, "k_idle": k_idle,
        "k_released_no_charge": k_released_no_charge, "k_spot": ks,
        "reservation_resource": reservation_resource, "setup_resource": setup_resource,
        "idle_resource": idle_resource, "cancellation_gross_resource": cancellation_gross_resource,
        "cancellation_refund_resource": cancellation_refund_resource, "net_cancellation_resource": net_cancellation_resource,
        "gross_commitment_resource": gross_commitment_resource, "commitment_cost_scaled": commitment_cost_scaled,
        "spot_resource": spot_resource, "decision_cost": decision_cost, "delay_cost": delay_cost,
        "information_cost": float(information_cost), "amortized_training_cost": float(amortized_training_cost),
        "amortized_characterization_cost": float(amortized_characterization_cost), "total_resource_cost": total,
    }


def utility(success_value, success, total_resource_cost):
    return float(success_value) * float(success) - float(total_resource_cost)


# =============================================================================
# COST SCHEMA v4 — dual estimand (operational vs full-lifecycle), cost-aligned.
# v4 does NOT replace v3 accounting; it exposes two explicit resource scales on
# the SAME primitive columns and separates shared model R&D (training/char) from
# per-episode runtime resource. Used by the cost-aligned v2 pipeline only. The
# existing v3 exploratory ledgers and their totals are never modified.
#
#   operational_resource_cost = commitment_cost_scaled + spot_resource
#                               + decision_cost + delay_cost
#                               + runtime_probe_information_cost      (NO shared model cost)
#   lifecycle_resource_cost(H) = operational_resource_cost
#                               + total_shared_training_cost / H
#                               + total_shared_characterization_cost / H
#
#   H = deployment_amortization_population: EXTERNAL, author-frozen. It is NOT the
#   evaluation sample size and is never inferred from any observed result
#   (C1 overlap, C7 pass/fail, ideal data). If H is AUTHOR_PENDING, operational
#   estimates still run but every lifecycle quantity is fail-closed to
#   UNEVALUABLE_DEPLOYMENT_HORIZON_NOT_FROZEN.
# =============================================================================
SCHEMA_V4 = "OPAL-G3-D2-COST-v4"
HORIZON_PENDING_CODE = "UNEVALUABLE_DEPLOYMENT_HORIZON_NOT_FROZEN"

# episode-semantics vocabulary (item 2): three distinct, non-overlapping roles.
#   training_label_acquisition — one-off supervised label draws -> shared model-development pool.
#   monte_carlo_integration    — posterior-predictive / EVOI / bootstrap integration draws;
#                                computational precision, NOT information; never an information cost.
#   evaluation                 — independent policy/oracle scoring + CI; not information, not training.
EPISODE_SEMANTICS = ("training_label_acquisition", "monte_carlo_integration", "evaluation")


def training_label_pool_cost(n_label_seeds, episodes, n_levels, decision_cost):
    """One-off shared training-label acquisition cost = seeds*episodes*levels*decision_cost.
    This is charged ONCE into the shared model-development pool, never per deployment episode."""
    return int(n_label_seeds) * int(episodes) * int(n_levels) * float(decision_cost)


def information_cost_of_episode(episode_semantics, runtime_probe_information_cost):
    """Runtime information cost by episode semantics. ONLY runtime probe observations on
    evaluation/deployment episodes are an information-acquisition resource. Monte-Carlo
    integration draws and training-label episodes contribute ZERO runtime information cost."""
    if episode_semantics == "monte_carlo_integration":
        return 0.0                                   # computation, not information
    if episode_semantics == "training_label_acquisition":
        return 0.0                                   # accounted once in the shared pool, not here
    return float(runtime_probe_information_cost)      # evaluation/deployment runtime probe only


def resolve_deployment_horizon(deployment_contract):
    """Return (H:int|None, source:str, status:str) from an author deployment contract.

    A frozen integer horizon -> (H, source, "FROZEN"). An AUTHOR_PENDING sentinel or a
    missing/non-positive value -> (None, source, HORIZON_PENDING_CODE). H is never taken
    from the evaluation sample size or any observed result."""
    if not deployment_contract:
        return None, "MISSING_DEPLOYMENT_CONTRACT", HORIZON_PENDING_CODE
    raw = deployment_contract.get("deployment_amortization_population")
    source = str(deployment_contract.get("amortization_population_source", "unspecified"))
    if isinstance(raw, str):
        return None, source or raw, HORIZON_PENDING_CODE
    if raw is None:
        return None, source, HORIZON_PENDING_CODE
    try:
        H = int(raw)
    except (TypeError, ValueError):
        return None, source, HORIZON_PENDING_CODE
    if H <= 0:
        return None, source, HORIZON_PENDING_CODE
    return H, source, "FROZEN"


def operational_resource_cost(row):
    """Per-episode runtime resource ONLY (excludes shared model training/characterization).
    Runtime probe information is included; shared model R&D is not."""
    return (float(row["commitment_cost_scaled"]) + float(row["spot_resource"])
            + float(row["decision_cost"]) + float(row["delay_cost"])
            + float(row.get("runtime_probe_information_cost", row.get("information_cost", 0.0))))


def probe_option_reconcile_max(candidate_values):
    """Per-bank probe option-value maximum over the non-`no_probe` candidates, with a SAFE
    negative-infinity initialisation: return the TRUE maximum (which MAY be negative) whenever at
    least one candidate exists, and 0.0 ONLY when there is genuinely no candidate. This never
    clamps a real negative maximum to 0. reduce_d2 and validate_d2 MUST both call this helper so
    their gross/net reconciliation logic is byte-for-byte identical."""
    vals = [float(v) for v in candidate_values]
    return max(vals) if vals else 0.0


def amortized_shared_cost(total_shared_training_cost, total_shared_characterization_cost, H):
    """Return (train_per_deployment, char_per_deployment) or (None, None) if H not frozen.
    Amortization is total_shared / H — never total_shared / evaluation_sample_size."""
    if H is None:
        return None, None
    return float(total_shared_training_cost) / H, float(total_shared_characterization_cost) / H


def lifecycle_resource_cost(operational_cost, total_shared_training_cost,
                            total_shared_characterization_cost, H):
    """operational + shared_training/H + shared_char/H. Fail-closed to the pending code when
    H is not frozen (never silently equal to operational)."""
    if H is None:
        return HORIZON_PENDING_CODE
    at, ac = amortized_shared_cost(total_shared_training_cost, total_shared_characterization_cost, H)
    return float(operational_cost) + at + ac


def operational_utility(success_value, success, operational_cost):
    return float(success_value) * float(success) - float(operational_cost)


def lifecycle_utility(success_value, success, lifecycle_cost):
    """lifecycle utility, or the pending code when the horizon is unfrozen."""
    if lifecycle_cost == HORIZON_PENDING_CODE or lifecycle_cost is None:
        return HORIZON_PENDING_CODE
    return float(success_value) * float(success) - float(lifecycle_cost)


def dual_cost_fields(row, *, success_value, success, total_shared_training_cost,
                     total_shared_characterization_cost, H, bears_shared_model_cost):
    """Compute the v4 dual-scale fields for one episode row.

    `bears_shared_model_cost` is the learned/non-learned dependency flag: a non-learned arm
    carries ZERO shared model cost on the lifecycle scale (its lifecycle == operational)."""
    op = operational_resource_cost(row)
    if not bears_shared_model_cost:
        life = op if H is not None else HORIZON_PENDING_CODE
        at, ac = (0.0, 0.0) if H is not None else (None, None)
    else:
        life = lifecycle_resource_cost(op, total_shared_training_cost, total_shared_characterization_cost, H)
        at, ac = amortized_shared_cost(total_shared_training_cost, total_shared_characterization_cost, H)
    return {
        "cost_schema": SCHEMA_V4,
        "operational_resource_cost": op,
        "lifecycle_resource_cost": life,
        "amortized_training_cost_per_deployment": ("" if at is None else at),
        "amortized_characterization_cost_per_deployment": ("" if ac is None else ac),
        "operational_utility": operational_utility(success_value, success, op),
        "lifecycle_utility": lifecycle_utility(success_value, success, life),
        "bears_shared_model_cost": bool(bears_shared_model_cost),
    }


def recompute_total(row):
    """Independent recomputation of total from primitive columns (used by reducer/validator)."""
    return (float(row["commitment_cost_scaled"]) + float(row["spot_resource"]) + float(row["decision_cost"])
            + float(row["delay_cost"]) + float(row["information_cost"]) + float(row["amortized_training_cost"])
            + float(row["amortized_characterization_cost"]))


def recompute_commitment(row, phi):
    """Independent recomputation of the phi-scaled commitment from primitives."""
    return float(phi) * (float(row["reservation_resource"]) + float(row["setup_resource"])
                         + float(row["idle_resource"]) + float(row["net_cancellation_resource"]))
