"""Build the Stage-2 truth-regime fixtures from the FROZEN candidate mechanism grid.

Fixtures are classified into NULL / WEAK / POSITIVE using ORACLE quantities only (G_M, G_XZ, eta,
optimal-K support, utility gap) — never OPAL/selector performance. Within each stratum the fixtures are
hash-ordered and the frozen count is taken (no hand-picking). Fail-closed if POSITIVE is infeasible.
Verifies the theory identity sup_lambda Delta_r(lambda) <= G_XZ <= G_M on every selected fixture.
"""
from __future__ import annotations

import json
import random
import sys

import frontier_stage2_common as C


def build():
    grid = C.candidate_grid()
    classified = {"NULL_OPPORTUNITY": [], "WEAK_AMBIGUOUS_OPPORTUNITY": [], "POSITIVE_ACTIONABLE_OPPORTUNITY": []}
    registry_rows = []
    for cand in grid:
        oq = C.oracle_quantities(cand["need_dist"], cand["p_match"], cand["under_penalty"],
                                 cand["over_penalty"], cand["signal_p"])
        regime = C.classify_regime(oq)
        fid = C.fixture_id(cand)
        rec = {"fixture_id": fid, "regime": regime, "need_spread": cand["need_spread"],
               "p_match": cand["p_match"], "under_penalty": cand["under_penalty"],
               "over_penalty": cand["over_penalty"], "signal_p": cand["signal_p"],
               "fixed_K": oq["fixed_K"], "G_M": oq["G_M"], "G_XZ": oq["G_XZ"],
               "eta": (oq["eta"] if oq["eta"] is not None else ""),
               "n_optimalK_classes": oq["n_present_classes"], "n_classes_ge_0p15": oq["n_classes_ge_0p15"],
               "min_optimalK_mass": oq["min_present_mass"], "min_utility_gap": oq["min_utility_gap"],
               "opt_mass": json.dumps(oq["opt_mass"]),
               "facility_interpretation": _facility_note(cand, oq)}
        classified[regime].append((fid, cand, oq, rec))
        registry_rows.append(rec)

    # hash-ordered selection of a fixed count per stratum (no hand-picking)
    selected = {}
    for regime, items in classified.items():
        items_sorted = sorted(items, key=lambda t: t[0])   # by fixture_id hash
        selected[regime] = items_sorted[:C.N_FIXTURES_PER_STRATUM]

    n_positive = len(classified["POSITIVE_ACTIONABLE_OPPORTUNITY"])
    n_null = len(classified["NULL_OPPORTUNITY"])
    feasible = (len(selected["POSITIVE_ACTIONABLE_OPPORTUNITY"]) >= C.N_FIXTURES_PER_STRATUM
                and len(selected["NULL_OPPORTUNITY"]) >= C.N_FIXTURES_PER_STRATUM)

    # theory identity check on selected fixtures: sup_lambda Delta <= G_XZ <= G_M
    identity_rows = []
    identity_ok = True
    rng = random.Random(20260724)
    for regime, items in selected.items():
        for fid, cand, oq, rec in items:
            banks = C.simulate_cohort(oq, 4000, rng)
            sup_delta = -1e18
            for g in C.CORE_LAMBDA_GRID:
                d = C.mean(C.cohort_realized_delta(banks, C.SIGMA_PLAN, g["lambda"], g["gated"], oq["fixed_K"], rng))
                sup_delta = max(sup_delta, d)
            ok = (sup_delta <= oq["G_XZ"] + 3e-3) and (oq["G_XZ"] <= oq["G_M"] + 1e-9)
            identity_ok = identity_ok and ok
            identity_rows.append({"fixture_id": fid, "regime": regime, "sup_lambda_delta": sup_delta,
                                  "G_XZ": oq["G_XZ"], "G_M": oq["G_M"], "identity_holds": ok})
    return {"registry_rows": registry_rows, "selected": selected, "identity_rows": identity_rows,
            "identity_ok": identity_ok, "feasible": feasible, "n_positive": n_positive, "n_null": n_null,
            "n_weak": len(classified["WEAK_AMBIGUOUS_OPPORTUNITY"])}


def _facility_note(cand, oq):
    return (f"AXIS-R: need_spread={cand['need_spread']} (capacity heterogeneity), "
            f"under={cand['under_penalty']}/over={cand['over_penalty']} (under/over-provision loss), "
            f"p_match={cand['p_match']} (matched-capacity success); "
            f"AXIS-I: signal_p={cand['signal_p']} (survey separability of latent need). "
            f"Fixed K*={oq['fixed_K']} on population value.")


def main():
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    res = build()
    C.write_csv(C.REPORTS / "02_truth_regime_fixture_registry.csv", res["registry_rows"])
    # selected fixtures + their operating characteristics
    sel_rows = []
    for regime, items in res["selected"].items():
        for fid, cand, oq, rec in items:
            sel_rows.append({**rec, "selected": True})
    C.write_csv(C.REPORTS / "02b_selected_fixtures.csv", sel_rows)
    C.write_csv(C.REPORTS / "03_truth_stratum_operating_characteristics.csv",
                [{"fixture_id": r["fixture_id"], "regime": r["regime"], "G_M": r["G_XZ"] and r.get("G_M"),
                  "G_XZ": r["G_XZ"], "eta": r["eta"], "fixed_K": r["fixed_K"],
                  "OC_binding": ("NULL_FP" if r["regime"] == "NULL_OPPORTUNITY"
                                 else "POSITIVE_SENS" if "POSITIVE" in r["regime"] else "DESCRIPTIVE_ONLY")}
                 for r in sel_rows])
    C.write_csv(C.REPORTS / "theory_identity_check.csv", res["identity_rows"])
    status = ("STAGE2_TRUTH_REGIMES_BUILT" if (res["feasible"] and res["identity_ok"])
              else "STAGE2_POSITIVE_TRUTH_REGIME_NOT_FEASIBLE" if not res["feasible"]
              else "STAGE2_TRUTH_IDENTITY_VIOLATION")
    out = {"status": status, "n_positive_candidates": res["n_positive"], "n_null_candidates": res["n_null"],
           "n_weak_candidates": res["n_weak"], "n_selected_per_stratum": C.N_FIXTURES_PER_STRATUM,
           "theory_identity_ok": res["identity_ok"], "feasible": res["feasible"],
           "selected_fixture_ids": {r: [t[0] for t in items] for r, items in res["selected"].items()}}
    (C.REPORTS / "truth_regime_build.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0 if status == "STAGE2_TRUTH_REGIMES_BUILT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
