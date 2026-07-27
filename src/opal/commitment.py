"""OPAL-G3 D2 commitment contract: four executable decision-timing modes.

Costs are expressed in RESOURCE units first (observation, adaptive action, reserved
capacity unit, setup, latency). They are NEVER converted to success utility here.
Each mode fixes a reservation DEADLINE; information arriving after the deadline
cannot change the reservation decision (enforced by reservation_deadline_step and a
timing check).
"""
from __future__ import annotations

# reservation deadline expressed as an ordering token; smaller = earlier commitment.
MODES = {
    "fully_reversible":  {"deadline": "per_step",        "spot_allowed": True,  "spot_premium_mult": 0.0,
                          "idle_refund": 1.0, "cancellation_refund": 1.0, "reserve_charges_only_used": True,
                          "disposition_of_unused": "no_charge"},
    "soft_commitment":   {"deadline": "after_survey",     "spot_allowed": True,  "spot_premium_mult": 1.0,
                          "idle_refund": 0.5, "cancellation_refund": 0.5, "reserve_charges_only_used": False,
                          "disposition_of_unused": "cancel"},
    "strong_commitment": {"deadline": "before_probes",    "spot_allowed": True,  "spot_premium_mult": 2.0,
                          "idle_refund": 0.0, "cancellation_refund": 0.0, "reserve_charges_only_used": False,
                          "disposition_of_unused": "idle"},
    "hard_commitment":   {"deadline": "before_bank",      "spot_allowed": False, "spot_premium_mult": 3.0,
                          "idle_refund": 0.0, "cancellation_refund": 0.0, "reserve_charges_only_used": False,
                          "disposition_of_unused": "idle"},
}
# Timeline: bank start -> survey -> probes -> steps. A reservation made at a given
# deadline may use only information available by then.
INFO_ORDER = {"prior": 0, "survey": 1, "probe": 2, "step": 3}
# after_survey and before_probes both mean "survey available, probes not yet" (they
# differ economically, not informationally).
DEADLINE_ORDER = {"before_bank": 0, "after_survey": 1, "before_probes": 1, "per_step": 3}


def reservation_can_use(mode: str, info_source: str) -> bool:
    """True iff `info_source` arrives no later than the mode's reservation deadline."""
    d = DEADLINE_ORDER[MODES[mode]["deadline"]]
    return INFO_ORDER[info_source] <= d


def commitment_ledger(*, mode: str, k_reserved: int, realized_decisions: int, spot_units: int,
                      phi: float, contract: dict) -> dict:
    """Mode-specific commitment cost in resource units, scaled by phi (commitment
    components only). Returns the full accounting."""
    if mode not in MODES:
        raise ValueError(f"unknown commitment mode {mode}")
    m = MODES[mode]
    res_unit = float(contract["reservation_cost_per_unit"])
    idle_unit = float(contract["idle_reserved_cost_per_unit"])
    cancel_unit = float(contract["cancellation_cost_per_unit"])
    setup = float(contract["setup_cost_per_block"])
    spot_base = float(contract["spot_purchase_premium"])

    used = min(realized_decisions, k_reserved)
    idle_units = max(k_reserved - used, 0)
    if m["reserve_charges_only_used"]:
        reservation = res_unit * used                     # fully reversible: pay only for used capacity
        idle_cost = 0.0
    else:
        reservation = res_unit * k_reserved
        idle_cost = idle_unit * idle_units * (1.0 - m["idle_refund"])
    # spot capacity (extra units beyond reserved) — only if allowed
    if not m["spot_allowed"] and spot_units > 0:
        raise ValueError(f"spot capacity not allowed under {mode}")
    spot_cost = spot_base * (1.0 + m["spot_premium_mult"]) * max(spot_units, 0)
    setup_cost = setup * (1 if k_reserved > 0 else 0)
    commitment = phi * (reservation + idle_cost + setup_cost)   # commitment scaled by phi
    return {
        "mode": mode, "k_reserved": k_reserved, "realized_decisions": realized_decisions,
        "used_capacity": used, "idle_units": idle_units, "spot_units": spot_units,
        "reservation_resource": reservation, "idle_resource": idle_cost, "setup_resource": setup_cost,
        "spot_resource": spot_cost, "commitment_cost_scaled": commitment,
        "reservation_deadline": m["deadline"],
    }
