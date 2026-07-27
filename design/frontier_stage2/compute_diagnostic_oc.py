"""PC1 opportunity-diagnostic operating characteristics. Calibrate the diagnostic threshold on NULL
calibration cohorts (FP <= NULL_FP_MAX by construction) and measure POSITIVE sensitivity. WEAK is
descriptive only. Design seeds are separate from calibration/validation seeds."""
from __future__ import annotations

import json
import random

import frontier_stage2_common as C


def diagnostic_statistic(oqs, N, rng):
    """Deployable diagnostic: point estimate of the greedy deployable advantage over a stratum cohort."""
    banks = C.simulate_stratum_cohort(oqs, N, rng)
    return C.mean(C.cohort_realized_delta(banks, C.SIGMA_PLAN, 0.0, False, None, rng))


def compute(N, reps=C.SIM_REPS, seed=70101):
    sel = C.load_selected_oq()
    calib_rng = random.Random(seed)         # calibration stratum (separate from validation)
    valid_rng = random.Random(seed + 999)
    NUL = sel["NULL_OPPORTUNITY"]; POS = sel["POSITIVE_ACTIONABLE_OPPORTUNITY"]; WEAK = sel["WEAK_AMBIGUOUS_OPPORTUNITY"]
    # conservative calibration: place tau at the (1 - NULL_FP_CALIB) quantile with NULL_FP_CALIB below
    # the claim ceiling NULL_FP_MAX, so the VALIDATION false-positive rate is reliably <= NULL_FP_MAX.
    NULL_FP_CALIB = 0.03
    calib_reps = max(reps, 1000)
    null_calib = [diagnostic_statistic(NUL, N, calib_rng) for _ in range(calib_reps)]
    tau = sorted(null_calib)[min(calib_reps - 1, int((1 - NULL_FP_CALIB) * calib_reps))]
    null_valid = [diagnostic_statistic(NUL, N, valid_rng) for _ in range(reps)]
    pos_valid = [diagnostic_statistic(POS, N, valid_rng) for _ in range(reps)]
    weak_valid = [diagnostic_statistic(WEAK, N, valid_rng) for _ in range(reps)]
    fp = sum(1 for t in null_valid if t > tau) / reps
    sens = sum(1 for t in pos_valid if t > tau) / reps
    weak_flag = sum(1 for t in weak_valid if t > tau) / reps
    return {"N": N, "tau": tau, "null_false_positive": fp, "positive_sensitivity": sens,
            "weak_flag_rate_descriptive": weak_flag,
            "null_fp_ok": fp <= C.NULL_FP_MAX, "positive_sens_ok": sens >= C.POSITIVE_SENS_MIN,
            "null_fp_max": C.NULL_FP_MAX, "positive_sens_min": C.POSITIVE_SENS_MIN}


def main():
    from compute_frontier_power import frozen_size
    N = frozen_size()
    r = compute(N)
    C.write_csv(C.REPORTS / "03b_diagnostic_oc.csv", [r])
    (C.REPORTS / "diagnostic_oc.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))
    return 0 if (r["null_fp_ok"] and r["positive_sens_ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
