"""PC5 adoption-boundary precision. Reports Delta(lambda,H), H*(lambda) with partial-identification cost
interval, and the design precision of the boundary estimate. Never picks a favourable H; H=1000 is a
reference, 100000 is stress-only; operational Delta<=0 -> NO_FINITE_BREAK_EVEN; LCB<=0 -> H* upper
CI RIGHT_CENSORED_INF."""
from __future__ import annotations

import json
import math
import random
import statistics

import frontier_stage2_common as C

PC5_REL_HALFWIDTH_TARGET = 0.5     # design precision: relative CI half-width on the operational Delta


def boundary_precision(N, reps=100, seed=80801):
    """Within-campaign precision of the operational greedy Delta in POSITIVE (drives H* precision):
    the median relative CI half-width a single stratum campaign of N banks achieves."""
    sel = C.load_selected_oq()
    POS = sel["POSITIVE_ACTIONABLE_OPPORTUNITY"]
    rng = random.Random(seed)
    rels = []; means = []
    for _ in range(reps):
        banks = C.simulate_stratum_cohort(POS, N, rng)
        d = C.cohort_realized_delta(banks, C.SIGMA_PLAN, 0.0, False, None, rng)
        m = C.mean(d); se = statistics.pstdev(d) / math.sqrt(len(d))
        means.append(m)
        rels.append((C.Z975 * se / abs(m)) if abs(m) > 1e-12 else float("inf"))
    rels.sort()
    rel_med = rels[len(rels) // 2]
    return {"mean_delta": C.mean(means), "rel_halfwidth": rel_med,
            "precision_ok": rel_med <= PC5_REL_HALFWIDTH_TARGET}


def hstar_table(N):
    sel = C.load_selected_oq()
    POS = sel["POSITIVE_ACTIONABLE_OPPORTUNITY"]; NUL = sel["NULL_OPPORTUNITY"]
    rng = random.Random(80811)
    rows = []
    for regime, oqs in (("POSITIVE_ACTIONABLE_OPPORTUNITY", POS), ("NULL_OPPORTUNITY", NUL)):
        oq = oqs[0]
        banks = C.simulate_cohort(oq, 4000, rng)
        for g in C.CORE_LAMBDA_GRID:
            d = C.cohort_realized_delta(banks, C.SIGMA_PLAN, g["lambda"], g["gated"], oq["fixed_K"], rng)
            m = C.mean(d); se = statistics.pstdev(d) / math.sqrt(len(d)); lcb = m - C.Z95 * se
            for H in C.H_SCENARIOS:
                for ci, cinc in (("low", C.C_INCREMENTAL_ENDPOINTS[0]), ("high", C.C_INCREMENTAL_ENDPOINTS[1])):
                    dl = m - cinc / H
                    if m <= 0:
                        hstar = "NO_FINITE_BREAK_EVEN"
                    else:
                        hstar = cinc / m
                    hstar_ci = "RIGHT_CENSORED_INF" if lcb <= 0 else (cinc / lcb)
                    rows.append({"regime": regime, "policy_id": g["policy_id"], "lambda": g["lambda"],
                                 "H": H, "H_role": ("reference" if H == C.H_REFERENCE else "stress_only" if H in C.H_STRESS_ONLY else "scenario"),
                                 "cost_endpoint": ci, "C_incremental": cinc,
                                 "operational_delta": m, "delta_lifecycle": dl,
                                 "hstar": hstar, "hstar_upper_ci": hstar_ci})
    return rows


def compute(N):
    bp = boundary_precision(N, reps=120)
    rows = hstar_table(N)
    # theoretical impossibility note at H=1000: max per-bank utility is success_value=1; incremental
    # per-deployment cost at H=1000 is C_incremental/1000 in [2.737, 2.845] >> any achievable Delta,
    # so lifecycle-positive at H=1000 is mathematically impossible and is NOT a success condition.
    max_delta_theoretical = C.SV                       # utility upper bound per bank
    impossible_at_1000 = (min(C.C_INCREMENTAL_ENDPOINTS) / C.H_REFERENCE) > max_delta_theoretical
    return {"precision": bp, "hstar_rows": rows,
            "lifecycle_positive_at_H1000_mathematically_impossible": impossible_at_1000,
            "incremental_cost_per_deployment_at_H1000": [c / C.H_REFERENCE for c in C.C_INCREMENTAL_ENDPOINTS],
            "note": "PC5 target is boundary-estimation precision, not lifecycle positivity at any H"}


def main():
    from compute_frontier_power import frozen_size
    N = frozen_size()
    r = compute(N)
    C.write_csv(C.REPORTS / "08_cost_and_hstar_precision.csv", r["hstar_rows"])
    (C.REPORTS / "adoption_boundary.json").write_text(json.dumps(r["precision"] | {
        "lifecycle_positive_at_H1000_mathematically_impossible": r["lifecycle_positive_at_H1000_mathematically_impossible"],
        "incremental_cost_per_deployment_at_H1000": r["incremental_cost_per_deployment_at_H1000"]}, indent=2))
    print(json.dumps(r["precision"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
