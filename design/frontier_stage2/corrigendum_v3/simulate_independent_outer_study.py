"""Sec. 6-7 — ONE fully independent outer study.

Every call regenerates everything from its own derived seed: fresh disjoint calibration/validation
fixtures (no replacement, no cross-stratum leakage), fresh campaign outcomes, a re-learned GLOBAL
fixed-K (pooled calibration), a re-learned GLOBAL lambda_safe (NULL calibration cohort), a re-calibrated
diagnostic tau (NULL calibration), and PC1-PC5 evaluated ONLY on the disjoint validation fixtures.

Nothing stochastic is cached across studies. Only deterministic oracle truth / immutable fixture
parameters are reused. There is no global RNG: a numpy Generator seeded from derive_seed(master, r) is
threaded through every draw.
"""
from __future__ import annotations

import numpy as np

import stage2_v3_common as C
import compute_maxt_v3 as MT

# deterministic per-fixture parameter cache (immutable oracle/contract arrays only; allowed by Sec. 6)
_FA_CACHE = {}


def _fa(cfg):
    fid = C.fixture_id(cfg)
    fa = _FA_CACHE.get(fid)
    if fa is None:
        fa = C.fixture_arrays(cfg); _FA_CACHE[fid] = fa
    return fa


def _sample_disjoint(pool, F_cal, F_val, rng):
    """Without-replacement calibration then validation draw from one stratum's binding pool."""
    order = rng.permutation(len(pool))
    cal = [pool[i] for i in order[:F_cal]]
    val = [pool[i] for i in order[F_cal:F_cal + F_val]]
    return cal, val


def outer_study(design, outer_rep, master_seed=C.MASTER_SEED, maxt_reps=400, collect_band=False):
    """design: dict with F_cal,F_val,M_cal,M_val,N. Returns study-level result + integrity hashes."""
    F_cal, F_val = design["F_cal"], design["F_val"]
    M_cal, M_val, N = design["M_cal"], design["M_val"], design["N"]
    seed_int, seed_hash = C.derive_seed(master_seed, outer_rep)
    rng = np.random.default_rng(seed_int)

    pos_pool = C.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY")
    null_pool = C.binding_pool("NULL_OPPORTUNITY")
    p_cal, p_val = _sample_disjoint(pos_pool, F_cal, F_val, rng)
    n_cal, n_val = _sample_disjoint(null_pool, F_cal, F_val, rng)

    cal_ids = [C.fixture_id(c) for c in p_cal + n_cal]
    val_ids = [C.fixture_id(c) for c in p_val + n_val]
    overlap = len(set(cal_ids) & set(val_ids))

    # ---- calibration campaigns (fresh) ----
    cc_pos = [C.draw_campaigns(_fa(c), N, M_cal, rng) for c in p_cal]
    cc_nul = [C.draw_campaigns(_fa(c), N, M_cal, rng) for c in n_cal]

    # ---- learn deployment policy on calibration only ----
    Kg = C.learn_global_fixed_K(cc_pos + cc_nul)                      # Sec 7.1 global fixed-K (-> BASELINE_K)
    lam = C.calibrate_lambda_safe([(camps, Kg) for camps in cc_nul], rng)   # Sec 7.2 NULL-cohort safe gate
    tau = C.learn_tau(cc_nul, Kg, rng)                                # Sec 7.3 diagnostic threshold

    # ---- validation campaigns (fresh, disjoint) ----
    pv = [C.draw_campaigns(_fa(c), N, M_val, rng) for c in p_val]
    nv = [C.draw_campaigns(_fa(c), N, M_val, rng) for c in n_val]
    sp = [C.validation_cluster_stats(camps, Kg, lam, rng) for camps in pv]
    sn = [C.validation_cluster_stats(camps, Kg, lam, rng) for camps in nv]

    # ---- PC2/PC3/PC4 unified value max-t on validation clusters ----
    band, crit, value_pass = MT.value_family(sp, sn, rng, reps=maxt_reps)

    # ---- PC5 boundary precision (POSITIVE greedy operational Delta, fixture-cluster CI) ----
    pc5 = MT.pc5_boundary([x["greedy"] for x in sp], rng, reps=maxt_reps)

    # ---- PC1 diagnostic: one designated validation fixture per regime (independent Bernoulli) ----
    null_flag = MT.diagnostic_flag(C.diagnostic_greedy_stat(nv[0], Kg, rng), tau)   # type-I event
    pos_flag = MT.diagnostic_flag(C.diagnostic_greedy_stat(pv[0], Kg, rng), tau)    # sensitivity hit

    # ---- integrity digests (Sec. 11) ----
    cal_digest = C.digest_floats([Kg, (lam[0] if lam else -1.0), (1.0 if (lam and lam[1]) else 0.0), tau]
                                 + [C.diagnostic_greedy_stat(camps, Kg, rng) for camps in cc_nul])
    val_vec = []
    for x in sp + sn:
        val_vec += [x["delta_safe"], x["headroom"], x["greedy"], x["F"]]
    val_digest = C.digest_floats(val_vec)
    outcome_digest = C.digest_floats([cal_digest_num(cal_digest), float(null_flag), float(pos_flag),
                                      pc5["operational_delta"]] + val_vec)

    res = {"outer_rep": outer_rep, "seed_hash": seed_hash,
           "cal_fixture_set_hash": C.id_set_hash(cal_ids), "val_fixture_set_hash": C.id_set_hash(val_ids),
           "cal_campaign_hash": cal_digest, "val_campaign_hash": val_digest,
           "overlap_count": overlap, "stochastic_outcome_digest": outcome_digest,
           "global_fixed_K": Kg, "lambda_safe": (None if lam is None else list(lam)), "tau": tau,
           "value_pass": value_pass, "pc5_pass": pc5["pass"], "pc5_hstar_state": pc5["hstar_state"],
           "pc1_null_type1": null_flag, "pc1_pos_hit": pos_flag,
           "pc2_pos_lcb": band["PC2_POS"]["lcb"], "pc2_null_lcb": band["PC2_NULL"]["lcb"],
           "pc3_recovery_lcb": band["PC3_recovery"]["lcb"], "pc4_interaction_lcb": band["PC4_interaction"]["lcb"],
           "pc3_recovery_point": band["PC3_recovery"]["point"], "pc4_interaction_point": band["PC4_interaction"]["point"],
           "pc5_rel_halfwidth": pc5["rel_halfwidth"], "pc5_operational_delta": pc5["operational_delta"]}
    if collect_band:
        res["band"] = band; res["pc5"] = pc5
    return res


def cal_digest_num(h):
    """Fold a hex digest into a stable float for inclusion in a downstream digest."""
    return int(h[:12], 16) / float(16 ** 12)


if __name__ == "__main__":
    import json
    r = outer_study({"F_cal": 40, "F_val": 40, "M_cal": 1, "M_val": 1, "N": 400}, 0)
    print(json.dumps({k: r[k] for k in ("value_pass", "pc5_pass", "pc1_null_type1", "pc1_pos_hit",
                                        "overlap_count", "global_fixed_K", "lambda_safe", "tau",
                                        "stochastic_outcome_digest")}, indent=2, default=str))
