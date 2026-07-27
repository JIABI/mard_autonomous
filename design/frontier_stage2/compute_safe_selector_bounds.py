"""PC2 cohort-safety power & risk, plus the frozen lambda_safe rule characterisation. Reports, per
regime, the calibrated lambda_safe distribution, the validation safety margin, harm UCB, and the
switch-rate monotonicity in lambda (T2). No per-bank 99.7% gate; cohort-level simultaneous bound only."""
from __future__ import annotations

import json
import math
import random
import statistics

import frontier_stage2_common as C


def compute(N, reps=C.SIM_REPS, seed=60601):
    sel = C.load_selected_oq()
    rng = random.Random(seed)
    rows = []
    # switch-rate monotonicity in lambda (T2) on a large cohort per regime
    mono_ok = True
    for regime, oqs in sel.items():
        oq = oqs[0]
        banks = C.simulate_cohort(oq, 4000, rng)
        srs = [(g["lambda"], C.switch_rate(banks, C.SIGMA_PLAN, g["lambda"], g["gated"], oq["fixed_K"], rng))
               for g in sorted(C.CORE_LAMBDA_GRID, key=lambda x: x["lambda"])]
        for i in range(1, len(srs)):
            if srs[i][1] > srs[i - 1][1] + 1e-9:
                mono_ok = False
        rows.append({"regime": regime, "fixture_id": oq["fixture_id"], "metric": "switch_rate_by_lambda",
                     "value": json.dumps([[round(a, 4), round(b, 4)] for a, b in srs]),
                     "monotone_nonincreasing": all(srs[i][1] <= srs[i - 1][1] + 1e-9 for i in range(1, len(srs)))})
    # PC2 power + harm + lambda_safe distribution (stratum-pooled calibration + validation cohorts)
    safety = []
    for regime in ("NULL_OPPORTUNITY", "POSITIVE_ACTIONABLE_OPPORTUNITY"):
        oqs = sel[regime]
        passes = 0; harm_ok = 0; lam_hist = {}; fallback = 0; margins = []
        for i in range(reps):
            cp = C.calibrate_lambda_safe(oqs, N, rng)
            if cp is None:
                fallback += 1
            lam = "fallback_fixed" if cp is None else cp["policy_id"]
            lam_hist[lam] = lam_hist.get(lam, 0) + 1
            d, _h = C.safe_selector_campaign(oqs, N, rng, cp)
            m = C.mean(d); se = (statistics.pstdev(d) / math.sqrt(len(d))) if len(d) > 1 else 0.0
            harm = [max(0.0, -x) for x in d]; hm = C.mean(harm)
            hse = (statistics.pstdev(harm) / math.sqrt(len(harm))) if len(harm) > 1 else 0.0
            margins.append(m)
            passes += (m - C.Z95 * se >= -C.EPSILON)
            harm_ok += (hm + C.Z95 * hse <= C.H_MAX)
        safety.append({"regime": regime, "N": N, "pc2_safety_power": passes / reps,
                       "harm_cap_power": harm_ok / reps, "fallback_rate": fallback / reps,
                       "mean_validation_margin": C.mean(margins), "epsilon": C.EPSILON, "h_max": C.H_MAX,
                       "lambda_safe_distribution": json.dumps(lam_hist)})
    return {"switch_monotone_ok": mono_ok, "rows": rows, "safety": safety,
            "epsilon_components": {"r_switch_max": C.R_SWITCH_MAX, "delta_harm_max": C.DELTA_HARM_MAX,
                                   "c_decision": C.DC, "c_probe_primary": C.C_PROBE_PRIMARY, "epsilon": C.EPSILON}}


def main():
    from compute_frontier_power import frozen_size
    N = frozen_size()
    r = compute(N)
    C.write_csv(C.REPORTS / "06_safe_selector_power_and_risk.csv", r["safety"] + r["rows"])
    (C.REPORTS / "safe_selector_bounds.json").write_text(json.dumps(r, indent=2))
    ok = r["switch_monotone_ok"] and all(s["pc2_safety_power"] >= C.POWER_TARGET for s in r["safety"])
    print(json.dumps({"switch_monotone_ok": r["switch_monotone_ok"],
                      "safety": [{k: s[k] for k in ("regime", "pc2_safety_power", "harm_cap_power", "fallback_rate")} for s in r["safety"]]}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
