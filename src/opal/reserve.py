"""RESERVE: bank/block-level adaptive-capacity reservation + friction cost ledger.

Reservation, setup, idle reserved capacity, cancellation, spot purchase and
qualification/information cost are accounted SEPARATELY. The registered friction
path phi scales only the registered commitment-friction components; info and
decision costs do not share the coefficient unless the frozen contract says so.
"""
from __future__ import annotations


COMMITMENT_COMPONENTS = ("reservation", "setup", "idle_reserved", "cancellation")


def cost_ledger(*, k_reserved: int, realized_decisions: int, phi: float, contract: dict,
                info_cost: float, cancelled_units: int = 0, spot_units: int = 0) -> dict:
    """Full per-bank cost ledger at friction level phi.

    D_pi(phi) = phi*S - L - C_info is recovered when the ledger reduces to it; here
    we keep the detailed frozen ledger. phi multiplies ONLY commitment components.
    """
    c = contract
    reservation = c["reservation_cost_per_unit"] * k_reserved
    setup = c["setup_cost_per_block"] * (1 if k_reserved > 0 else 0)
    idle_reserved = c["idle_reserved_cost_per_unit"] * max(k_reserved - realized_decisions, 0)
    cancellation = c["cancellation_cost_per_unit"] * cancelled_units
    commitment = phi * (reservation + setup + idle_reserved + cancellation)
    decision = c["adaptive_decision_cost"] * realized_decisions
    delay = c["delay_cost_per_unit"] * realized_decisions
    spot = c["spot_purchase_premium"] * spot_units
    info = float(info_cost) if not c.get("info_cost_scales_with_phi", False) else phi * float(info_cost)
    total = commitment + decision + delay + spot + info
    return {
        "phi": phi, "k_reserved": k_reserved, "realized_decisions": realized_decisions,
        "reservation_cost": reservation, "setup_cost": setup, "idle_reserved_cost": idle_reserved,
        "cancellation_cost": cancellation, "commitment_cost_scaled": commitment,
        "decision_cost": decision, "delay_cost": delay, "spot_purchase_cost": spot,
        "info_cost": info, "total_cost": total,
    }


def verify_cost_identity(ledger: dict, tol: float = 1e-9) -> bool:
    """Independent recomputation of total from components."""
    recomputed = (ledger["commitment_cost_scaled"] + ledger["decision_cost"]
                  + ledger["delay_cost"] + ledger["spot_purchase_cost"] + ledger["info_cost"])
    return abs(recomputed - ledger["total_cost"]) <= tol


def policy_utility(*, success_prob: float, k_reserved: int, realized_decisions: int, phi: float,
                   contract: dict, info_cost: float, cancelled_units: int = 0, spot_units: int = 0) -> dict:
    """Registered utility decomposition (CORRECTED estimand):

        U_pi(phi) = v_success * P(Y=1)
                    - C_reservation(phi) - C_exercise - C_information - C_delay

    The success value is NEVER multiplied by friction. Only the commitment-friction
    components are scaled by phi. Each cost component is charged exactly once.
    """
    led = cost_ledger(k_reserved=k_reserved, realized_decisions=realized_decisions, phi=phi,
                      contract=contract, info_cost=info_cost, cancelled_units=cancelled_units, spot_units=spot_units)
    v = float(contract["success_value"])
    value = v * float(success_prob)
    c_reservation = led["commitment_cost_scaled"]        # phi-scaled commitment
    c_exercise = led["decision_cost"] + led["spot_purchase_cost"]
    c_information = led["info_cost"]
    c_delay = led["delay_cost"]
    utility = value - c_reservation - c_exercise - c_information - c_delay
    return {"phi": phi, "k_reserved": k_reserved, "success_prob": float(success_prob),
            "success_value": value, "c_reservation": c_reservation, "c_exercise": c_exercise,
            "c_information": c_information, "c_delay": c_delay, "utility": utility,
            "total_cost": led["total_cost"]}


def reduced_form_D(*, phi: float, saved_commitment: float, loss: float, c_info: float,
                   reservation_cost_per_unit: float) -> float:
    """Reduced form D_pi(phi) = phi*S_pi - L_pi - C_info, where S_pi is the SAVED
    commitment RESOURCE (units of reserved capacity avoided vs the reserve-all
    baseline), NOT a success probability. Used only where its exact algebraic
    equivalence to the detailed utility difference is validated."""
    return phi * reservation_cost_per_unit * saved_commitment - loss - c_info
