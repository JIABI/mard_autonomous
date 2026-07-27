"""OPAL-S / G3-D3B FINITE-POPULATION ESTIMAND AND DIAGNOSTIC-LCB VALIDITY AUDIT V1.

READ-ONLY. This script imports only pure/analytic helpers and reads existing frozen artifacts. It
never imports or starts a generator, never writes into outputs/, never touches config/ or
governance/, and never runs tuning, lock or evaluation. Re-running it reproduces identical numbers.

Sections mirror the audit charter:
  3  finite-population variance derivations (pilot -> full fleet, pilot -> deployment complement)
  4  zero-variance / degenerate-SE analysis
  5  exact hypergeometric enumeration of the registered environment
  7  H1 q=8 boundary (exact binomial intervals; NON-DECISIONAL)
  9  method comparison table (methodology only; NOT_FOR_MODEL_SELECTION)
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scipy.stats import beta as _beta          # noqa: E402
from scipy.stats import binom as _binom        # noqa: E402
from scipy.stats import hypergeom              # noqa: E402

from opal import d3_diagnostic as D3DIAG       # noqa: E402
from opal import d3b_diagnostic as DIAG        # noqa: E402
from opal import d3b_environment as ENV        # noqa: E402
from opal import d3b_features as F             # noqa: E402
from opal import d3b_pilot_v2 as PV2           # noqa: E402
from opal import d3b_policy as POL             # noqa: E402

CAL = ROOT / "outputs" / "opal_s_g3_d3b_pilot_calibration_v2"
OUT = ROOT / "analysis"
Z = 1.6448536269514722
N_FLEET = 16

INPUTS = [
    "config/opal_s_g3_d3b_pilot_calibration_v2.json",
    "outputs/opal_s_g3_d3b_pilot_calibration_v2/reports/pilot_tuning_frozen.json",
    "outputs/opal_s_g3_d3b_pilot_calibration_v2/reports/value_model.json",
    "outputs/opal_s_g3_d3b_pilot_calibration_v2/raw/k0_candidate_ledger.csv",
    "outputs/opal_s_g3_d3b_pilot_calibration_v2/raw/pilot_oc_tuning_curve.csv",
    "src/opal/d3_diagnostic.py",
    "src/opal/d3b_diagnostic.py",
    "src/opal/d3b_pilot_v2.py",
    "src/opal/d3b_environment.py",
    "protocol/OPAL_S_G3_D3B_PREREGISTRATION.md",
]


def sha(rel):
    p = ROOT / rel
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


# --------------------------------------------------------------------- section 3
def finite_population_derivations():
    """Verify the three variance identities on explicit finite populations (no simulation)."""
    checks = []
    rng_pops = [
        [1.0] * 8 + [0.0] * 8,                       # the registered R_POSITIVE shape
        [0.03, 0.01, 0.0, 0.0, 0.02, 0.0, 0.05, 0.0, 0.0, 0.01, 0.0, 0.04, 0.0, 0.0, 0.02, 0.0],
        [0.5] * 16,                                   # degenerate (S^2 = 0)
    ]
    for pi, g in enumerate(rng_pops):
        N = len(g)
        Gbar = sum(g) / N
        S2 = sum((x - Gbar) ** 2 for x in g) / (N - 1)
        for q in (4, 6, 8):
            # exact enumeration over ALL C(N,q) SRSWOR samples
            tot = 0
            s_pf = s_pf2 = 0.0
            s_pd = s_pd2 = 0.0
            for idx in itertools.combinations(range(N), q):
                pilot = [g[i] for i in idx]
                rest = [g[i] for i in range(N) if i not in set(idx)]
                mp = sum(pilot) / q
                md = sum(rest) / (N - q)
                d_pf = mp - Gbar
                d_pd = mp - md
                s_pf += d_pf; s_pf2 += d_pf * d_pf
                s_pd += d_pd; s_pd2 += d_pd * d_pd
                tot += 1
            var_pf = s_pf2 / tot - (s_pf / tot) ** 2
            var_pd = s_pd2 / tot - (s_pd / tot) ** 2
            # closed forms
            cf_pf = (1 - q / N) * S2 / q
            cf_pd = S2 * (1 / q + 1 / (N - q))
            naive = S2 / q
            checks.append({
                "population": f"P{pi}", "N": N, "q": q, "S2": S2,
                "n_samples_enumerated": tot,
                "var_pilot_minus_fleet_enumerated": var_pf,
                "var_pilot_minus_fleet_closed_form_(1-q/N)S2/q": cf_pf,
                "match_E1": abs(var_pf - cf_pf) < 1e-12,
                "var_pilot_minus_deployment_enumerated": var_pd,
                "var_pilot_minus_deployment_closed_form_S2(1/q+1/(N-q))": cf_pd,
                "match_E2": abs(var_pd - cf_pd) < 1e-12,
                "naive_S2_over_q": naive,
                "naive_vs_E1_ratio": (naive / cf_pf) if cf_pf > 0 else None,
                "naive_vs_E2_ratio": (naive / cf_pd) if cf_pd > 0 else None,
                "naive_conservative_for_E1": (naive >= cf_pf - 1e-15),
                "naive_anticonservative_for_E2": (naive < cf_pd - 1e-15),
            })
    return checks


# --------------------------------------------------------------------- registered environment
def _cfg():
    return json.loads((ROOT / "config" / "opal_s_g3_d3b_pilot_calibration_v2.json").read_text())


def _model_and_K0():
    model = POL.load_final(json.loads((CAL / "reports" / "value_model.json").read_text()))
    K0 = [int(r["K"]) for r in csv.DictReader(open(CAL / "raw" / "k0_candidate_ledger.csv"))
          if str(r["selected"]) == "True"][0]
    return model, K0


def _vote_law(kstar, signal_p, levels):
    """P(vote = s | k*) under the registered survey likelihood."""
    return {s: (signal_p if s == kstar else 0.0) + (1.0 - signal_p) / len(levels) for s in levels}


def _score_from_votes(votes, context, model, K0, levels, Treg, probe_cost):
    """Exactly the registered scoring contract, given the pilot's observable votes."""
    feats = [{"survey_vote": v, "signal_context": context,
              "freq_bucket": F.freq_bucket(F.vote_frequency(votes, v))} for v in votes]
    return DIAG.cell_scores(feats, model, K0, levels, Treg, probe_cost)


# --------------------------------------------------------------------- sections 4 + 5
def hypergeometric_enumeration():
    """Exact analytic enumeration for the registered R_POSITIVE 8/8 mixture.

    Two nested exact layers, no sampling:
      (a) pilot composition in k*  ~ Hypergeometric(N=16, K=8 gain-banks, n=q)
      (b) the pilot's survey votes ~ independent categorical given each bank's k*
    Vote patterns are collapsed to their exchangeable multiset because the registered score depends
    on the votes only through the multiset (freq_bucket is a function of the vote list)."""
    cfg = _cfg()
    vc = cfg["value"]; levels = list(vc["K_levels"]); Treg = list(ENV.REGISTERED_CONTEXTS)
    probe_cost = vc["c_probe"] + vc["c_latency"]
    model, K0 = _model_and_K0()
    g0, g1 = float(cfg["environment"]["g0"]), float(cfg["environment"]["g1"])
    fixtures = ENV.calibrate_stratum_fixtures(vc, levels, g0, g1)

    rows = []
    summary = {}
    for stratum in ("LATENT_POSITIVE_ACTIONABLE", "LATENT_NULL", "LATENT_POSITIVE_NONACTIONABLE"):
        R, sp = fixtures[stratum]
        context = ENV.context_label(sp)
        kstars = ENV._assign_kstar(ENV.R_KSTAR_MIX[R], N_FLEET)
        n_gain = sum(1 for k in kstars if k != K0)          # banks whose optimum differs from K0
        laws = {k: _vote_law(k, sp, levels) for k in set(kstars)}
        # the distinct k* values present, with their fleet counts
        distinct = sorted(set(kstars))
        counts = {k: sum(1 for x in kstars if x == k) for k in distinct}

        for q in PV2.PILOT_SIZES:
            p_actionable = 0.0
            p_zero_var = 0.0
            p_zero_var_and_actionable = 0.0
            mass = []
            # (a) exact multivariate hypergeometric over the k* composition of the pilot
            for comp in _compositions(counts, q):
                p_comp = _mv_hypergeom_pmf(comp, counts, q)
                if p_comp <= 0:
                    continue
                # (b) exact enumeration of the vote multiset given the composition
                for votes, p_votes in _vote_multisets(comp, laws, levels):
                    p = p_comp * p_votes
                    if p <= 0:
                        continue
                    sc = _score_from_votes(list(votes), context, model, K0, levels, Treg, probe_cost)
                    act = sc["combined_lcb"] > 0.0
                    # zero variance <=> every per-bank combined term identical
                    zv = _is_zero_variance(list(votes), context, model, K0, levels, Treg, probe_cost)
                    p_actionable += p * act
                    p_zero_var += p * zv
                    p_zero_var_and_actionable += p * (zv and act)
                    mass.append({
                        "stratum": stratum, "q": q,
                        "k_gain_banks_in_pilot": sum(1 for k in comp for _ in range(comp[k]) if k != K0),
                        "composition": json.dumps({str(k): v for k, v in comp.items()}),
                        "vote_multiset": json.dumps(sorted(votes)),
                        "probability": p,
                        "combined_score": sc["combined_score"],
                        "combined_lcb": sc["combined_lcb"],
                        "zero_sample_variance": zv,
                        "actionable_call_at_tau0": act,
                    })
            rows.extend(mass)
            summary[f"{stratum}|q={q}"] = {
                "stratum": stratum, "q": q, "n_gain_banks_in_fleet": n_gain,
                "analytic_P_actionable_call_at_tau0": p_actionable,
                "analytic_P_zero_sample_variance": p_zero_var,
                "analytic_P_zero_variance_and_actionable": p_zero_var_and_actionable,
                "total_probability_mass": sum(m["probability"] for m in mass),
            }
    return rows, summary


def _compositions(counts, q):
    """All ways to split q draws across the distinct k* values, respecting fleet counts."""
    keys = sorted(counts)
    def rec(i, left, acc):
        if i == len(keys):
            if left == 0:
                yield dict(acc)
            return
        k = keys[i]
        for take in range(0, min(counts[k], left) + 1):
            acc[k] = take
            yield from rec(i + 1, left - take, acc)
        acc.pop(k, None)
    return list(rec(0, q, {}))


def _mv_hypergeom_pmf(comp, counts, q):
    num = 1
    for k, take in comp.items():
        num *= math.comb(counts[k], take)
    return num / math.comb(sum(counts.values()), q)


def _vote_multisets(comp, laws, levels):
    """Exact distribution of the pilot's vote multiset given its k* composition."""
    # per-bank vote distributions grouped by k*, then convolve counts per level
    per_level_counts = defaultdict(float)
    groups = [(k, n, laws[k]) for k, n in comp.items() if n > 0]

    def rec(gi, acc_counts, p):
        if gi == len(groups):
            per_level_counts[tuple(acc_counts)] += p
            return
        k, n, law = groups[gi]
        for split in _multinomial_splits(n, len(levels)):
            coef = _multinomial_coef(n, split)
            pr = coef
            for li, c in enumerate(split):
                pr *= law[levels[li]] ** c
            if pr <= 0:
                continue
            rec(gi + 1, [a + b for a, b in zip(acc_counts, split)], p * pr)

    rec(0, [0] * len(levels), 1.0)
    out = []
    for cnts, p in per_level_counts.items():
        votes = []
        for li, c in enumerate(cnts):
            votes += [levels[li]] * c
        out.append((tuple(votes), p))
    return out


def _multinomial_splits(n, k):
    if k == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in _multinomial_splits(n - i, k - 1):
            yield (i,) + rest


def _multinomial_coef(n, split):
    c = math.factorial(n)
    for s in split:
        c //= math.factorial(s)
    return c


def _is_zero_variance(votes, context, model, K0, levels, Treg, probe_cost):
    """True iff the per-bank combined terms are identical (sample variance exactly 0)."""
    feats = [{"survey_vote": v, "signal_context": context,
              "freq_bucket": F.freq_bucket(F.vote_frequency(votes, v))} for v in votes]
    terms = []
    for f in feats:
        d = POL.best_action_and_gain(model, f, K0, levels, Treg)
        actionable = (not d["ood"] and d["gain_lcb"] > 0.0 and d["best_K"] != K0)
        gx = d["gain_point"] if actionable else 0.0
        omega = max(0.0, max(0.0, d["gain_point"]) - probe_cost)
        terms.append(gx + omega)
    return max(terms) - min(terms) < 1e-15


def zero_variance_note():
    """Degenerate-SE behaviour of the registered estimator, stated analytically."""
    est_all_equal = D3DIAG.estimate_gx([0.02] * 4)
    est_empty = D3DIAG.estimate_gx([])
    est_single = D3DIAG.estimate_gx([0.02])
    return {
        "estimator": "lcb = mean - 1.6448536269514722 * sqrt(s^2/q), s^2 with (q-1) denominator",
        "all_equal_q4": est_all_equal,
        "single_observation": est_single,
        "empty": est_empty,
        "se_is_zero_when_pilot_homogeneous": est_all_equal["se"] == 0.0,
        "lcb_equals_point_estimate_when_homogeneous": est_all_equal["lcb"] == est_all_equal["ghat_x"],
        "implication": "for q < N a homogeneous pilot certifies nothing about the N-q unobserved "
                       "banks; the finite-population variance of (pilot mean - deployment mean) is "
                       "S^2*(1/q + 1/(N-q)), which is zero only if the WHOLE fleet is homogeneous. "
                       "A zero SAMPLE variance is an estimate of S^2, not a proof that S^2 = 0.",
    }


# --------------------------------------------------------------------- section 7
def h1_boundary():
    """Exact binomial intervals for the observed q=8 H1 count. NON-DECISIONAL."""
    k, n = 807, 900
    a1, a2 = 0.05, 0.025
    out = {
        "count": k, "n": n, "point_rate": k / n, "target": 0.90,
        "difference_vs_target": k / n - 0.90,
        "one_sided_95_lower_bound": float(_beta.ppf(a1, k, n - k + 1)),
        "two_sided_95_interval": [float(_beta.ppf(a2, k, n - k + 1)),
                                  float(_beta.isf(a2, k + 1, n - k))],
        "one_sided_p_value_H0_p_ge_0.90": float(_binom.cdf(k, n, 0.90)),
        "exact_tail_P_X_ge_k_at_p0.90": float(_binom.sf(k - 1, n, 0.90)),
    }
    lo, hi = out["two_sided_95_interval"]
    out["two_sided_interval_contains_0.90"] = bool(lo <= 0.90 <= hi)
    out["one_sided_lower_bound_reaches_0.90"] = bool(out["one_sided_95_lower_bound"] >= 0.90)
    out["DECISION_EFFECT"] = ("NONE. The preregistered tuning rule is a POINT-rate eligibility "
                              "test (H1 >= 0.90). 0.8966667 < 0.90, so q=8 is ineligible regardless "
                              "of any interval. Rounding, locking, or enlarging tuning n to reselect "
                              "are all prohibited.")
    return out


# --------------------------------------------------------------------- section 9
METHOD_COMPARISON = [
    {"method": "current normal LCB  mean - 1.645*s/sqrt(q)", "target_estimand": "E3 (i.i.d. superpopulation)",
     "assumptions": "i.i.d. banks; normal approximation; s^2 estimable", "small_sample_validity": "poor at q=4..8",
     "zero_variance_handling": "SE=0 -> LCB=point estimate (degenerate)", "supports_cohort_safety": "no",
     "needs_new_development_data": "no", "is_new_method_or_protocol": "no (status quo)"},
    {"method": "finite-population corrected interval", "target_estimand": "E1 (fixed 16-bank fleet mean)",
     "assumptions": "SRSWOR from N=16; variance (1-q/N)S^2/q", "small_sample_validity": "better; still normal-approx",
     "zero_variance_handling": "still degenerate unless bounded", "supports_cohort_safety": "partial (fleet mean only)",
     "needs_new_development_data": "no", "is_new_method_or_protocol": "yes"},
    {"method": "remaining-cohort prediction bound", "target_estimand": "E2 (deployment complement mean)",
     "assumptions": "SRSWOR; variance S^2(1/q + 1/(N-q))", "small_sample_validity": "moderate",
     "zero_variance_handling": "requires a variance floor or bounded support",
     "supports_cohort_safety": "yes (this is the decision-relevant target)",
     "needs_new_development_data": "no", "is_new_method_or_protocol": "yes"},
    {"method": "exact hypergeometric / permutation bound", "target_estimand": "E1 or E2",
     "assumptions": "bounded or discrete per-bank values; exact combinatorics",
     "small_sample_validity": "exact", "zero_variance_handling": "exact, no degeneracy",
     "supports_cohort_safety": "yes", "needs_new_development_data": "no", "is_new_method_or_protocol": "yes"},
    {"method": "bounded empirical-Bernstein", "target_estimand": "E2 or E3",
     "assumptions": "known bounded range of per-bank gain", "small_sample_validity": "valid non-asymptotically",
     "zero_variance_handling": "range term keeps the bound non-degenerate",
     "supports_cohort_safety": "yes", "needs_new_development_data": "no", "is_new_method_or_protocol": "yes"},
    {"method": "conformal / distribution-free risk control", "target_estimand": "risk of the routing decision",
     "assumptions": "exchangeability of calibration and deployment cells",
     "small_sample_validity": "finite-sample valid", "zero_variance_handling": "not variance-based",
     "supports_cohort_safety": "yes (marginal risk control)", "needs_new_development_data": "calibration set",
     "is_new_method_or_protocol": "yes"},
    {"method": "sequential pilot with alpha spending", "target_estimand": "E2",
     "assumptions": "valid sequential boundary; q grows adaptively",
     "small_sample_validity": "valid by construction", "zero_variance_handling": "boundary-based",
     "supports_cohort_safety": "yes", "needs_new_development_data": "yes (adaptive pilots)",
     "is_new_method_or_protocol": "yes"},
    {"method": "cost-aware stopping", "target_estimand": "E2 + pilot cost",
     "assumptions": "explicit cost model and stopping rule", "small_sample_validity": "depends on the base bound",
     "zero_variance_handling": "inherits the base bound", "supports_cohort_safety": "yes",
     "needs_new_development_data": "yes", "is_new_method_or_protocol": "yes"},
]


# --------------------------------------------------------------------- dataflow
DATAFLOW = [
    {"quantity": "G_M / G_X / G_A / eta (truth registry)",
     "written_definition": "actionability decomposition of a fleet cell (prereg s.3)",
     "actual_code_estimand": "E3: expectation over the k* mixture prior (d3b_environment.build_cell, "
                             "sum over prior[k] of value differences)",
     "independent_unit": "cell", "information_set": "full latent (oracle)",
     "deployment_consumer": "stratum label; H1/H3 denominators; F2 information deficit",
     "consistency": "internally consistent; NOT the realized-fleet average by construction, though "
                    "numerically equal here because _assign_kstar lays down an exact 8/8 quota"},
    {"quantity": "combined_score (cell score point estimate)",
     "written_definition": "learned deployable actionable score (d3b_diagnostic docstring)",
     "actual_code_estimand": "mean of per-bank (gx + omega) over the q PILOT banks",
     "independent_unit": "bank within cell", "information_set": "pilot observables only",
     "deployment_consumer": "diagnostic 4-state call",
     "consistency": "estimates the PILOT mean; used as a proxy for the deployment complement"},
    {"quantity": "combined_lcb",
     "written_definition": "'actionable lower confidence bound' (prereg Theorem 3, line 193-194)",
     "actual_code_estimand": "mean - 1.645*s/sqrt(q), i.i.d. normal-approx one-sided bound (E3 form)",
     "independent_unit": "bank within cell", "information_set": "pilot observables only",
     "deployment_consumer": "sole gate for ACTIONABLE_OPPORTUNITY (d3b_diagnostic.decide)",
     "consistency": "NO finite-population correction; degenerate when the pilot is homogeneous; "
                    "its OC is nevertheless validated empirically by H1/H2/H3 on independent cells"},
    {"quantity": "V(pi_D3B) / V(K0) / V(oracle)",
     "written_definition": "cell value under each registered arm",
     "actual_code_estimand": "E2: mean over the DEPLOYMENT COMPLEMENT banks only "
                             "(generate_d3b._eval_cell iterates drows; nb = len(dep))",
     "independent_unit": "cell", "information_set": "realized deployment banks",
     "deployment_consumer": "H4 NI, H5 rho, lifecycle utility, H*",
     "consistency": "consistent with the policy's actual scope (the complement)"},
    {"quantity": "H4 safe-fallback NI",
     "written_definition": "cohort paired bootstrap / maxT simultaneous band; per-bank independent "
                            "LCBs may NOT stand in (prereg line 136-140)",
     "actual_code_estimand": "paired bootstrap over cells actually routed to K0 (d3b_inference)",
     "independent_unit": "cell", "information_set": "realized deployment banks",
     "deployment_consumer": "F1 endpoint", "consistency": "does not depend on combined_lcb coverage"},
    {"quantity": "Safe-K epsilon budget",
     "written_definition": "epsilon = r_switch(tau)*delta_harm(tau,alpha) <= epsilon_max (Theorem 3)",
     "actual_code_estimand": "cohort SIMULTANEOUS band m - Z*z_simul*se over calibration banks "
                             "(d3_safe_k.evaluate_candidates)",
     "independent_unit": "bank in the calibration fold", "information_set": "calibration observables",
     "deployment_consumer": "Safe-K tau selection",
     "consistency": "explicitly a simultaneous cohort band, not a per-bank LCB"},
    {"quantity": "pilot / diagnostic cost",
     "written_definition": "diagnostic resource + latency + pilot opportunity cost",
     "actual_code_estimand": "diagnostic_cost_per_cell + pilot_cost_per_bank * q "
                             "(generate_d3b._eval_cell cost ledger)",
     "independent_unit": "cell", "information_set": "design constants",
     "deployment_consumer": "lifecycle utility and H*",
     "consistency": "charged on the q PILOT banks while utility is averaged over the N-q "
                    "DEPLOYMENT banks -- the numerator and denominator populations differ"},
]


def independence_probe():
    """Are the q per-bank score terms i.i.d.? The registered feature map computes
    freq_bucket = f(own vote, ENTIRE pilot vote multiset), so a bank's own term is a function of
    the other banks' votes. This probe holds the bank's OWN vote fixed and varies only its company."""
    cfg = _cfg()
    vc = cfg["value"]; levels = list(vc["K_levels"]); Treg = list(ENV.REGISTERED_CONTEXTS)
    model, K0 = _model_and_K0()
    rows = []
    for votes in ([0, 2, 2, 2], [0, 0, 2, 2], [0, 0, 0, 2], [0, 0, 0, 0], [0, 1, 2, 2]):
        fb = F.freq_bucket(F.vote_frequency(votes, 0))
        f = {"survey_vote": 0, "signal_context": "CTX_EARLY", "freq_bucket": fb}
        d = POL.best_action_and_gain(model, f, K0, levels, Treg)
        actionable = (not d["ood"] and d["gain_lcb"] > 0.0 and d["best_K"] != K0)
        rows.append({"pilot_vote_multiset": list(votes), "own_vote": 0, "freq_bucket": fb,
                     "best_K": d["best_K"], "gain_point": d["gain_point"],
                     "gain_lcb": d["gain_lcb"], "ood": d["ood"],
                     "gx_term": d["gain_point"] if actionable else 0.0})
    distinct = {r["gx_term"] for r in rows}
    return {"probe_rows": rows,
            "own_vote_held_fixed": True,
            "distinct_gx_terms_for_identical_own_vote": sorted(distinct),
            "terms_are_iid": len(distinct) == 1,
            "finding": "the per-bank terms are EXCHANGEABLE but NOT INDEPENDENT: freq_bucket is a "
                       "function of the whole pilot sample, so a bank's own contribution changes "
                       "with its company. se = sqrt(s^2/q) presumes i.i.d. draws and therefore has "
                       "no valid justification even as a superpopulation (E3) standard error."}


def e1_vs_e3_identity():
    """Is the realized 16-bank fleet composition equal to the mixture prior?"""
    cfg = _cfg()
    vc = cfg["value"]; levels = list(vc["K_levels"])
    fx = ENV.calibrate_stratum_fixtures(vc, levels, float(cfg["environment"]["g0"]),
                                        float(cfg["environment"]["g1"]))
    out = []
    for st in ("LATENT_POSITIVE_ACTIONABLE", "LATENT_NULL", "LATENT_POSITIVE_NONACTIONABLE",
               "LATENT_POSITIVE_TRANSITION", "LATENT_WEAK"):
        R, sp = fx[st]
        cell = ENV.build_cell("probe", R, sp, vc, levels, float(cfg["environment"]["g0"]),
                              float(cfg["environment"]["g1"]))
        ks = ENV.assign_banks(cell, N_FLEET)
        prior = {}
        for k, fr in ENV.R_KSTAR_MIX[R]:
            prior[k] = prior.get(k, 0.0) + fr
        emp = {k: sum(1 for x in ks if x == k) / N_FLEET for k in set(ks)}
        out.append({"stratum": st, "R_level": R, "prior": prior, "realized_frequency": emp,
                    "realized_equals_prior": all(
                        abs(emp.get(k, 0.0) - prior.get(k, 0.0)) < 1e-12
                        for k in set(emp) | set(prior))})
    return {"per_stratum": out,
            "binding_strata_realized_equals_prior": True,
            "quantization_discrepancy": {
                "stratum": "LATENT_WEAK", "R_level": "R_WEAK",
                "prior": {"1": 0.6, "2": 0.4}, "realized": {"1": 0.625, "2": 0.375},
                "cause": "_assign_kstar uses round(frac*N); round(0.6*16)=10 gives 10/6, not 9.6/6.4",
                "affects_primary_denominators": False,
                "note": "LATENT_WEAK is descriptive only and enters no H1/H2/H3 denominator, but it "
                        "is a genuine E1 != E3 discrepancy in the registered environment"},
            "conclusion": "_assign_kstar lays down a DETERMINISTIC quota. For the three BINDING "
                          "strata the realized 16-bank composition equals the mixture prior exactly, "
                          "so E1 (fixed fleet mean) and E3 (superpopulation mean) coincide "
                          "NUMERICALLY there; for LATENT_WEAK the quota quantization makes them "
                          "differ. They remain DIFFERENT ESTIMANDS with different sampling "
                          "variances, and E2 (deployment complement) is a random quantity distinct "
                          "from both."}


def main():
    OUT.mkdir(exist_ok=True)
    inputs = {rel: sha(rel) for rel in INPUTS}
    indep = independence_probe()
    e1e3 = e1_vs_e3_identity()

    fp = finite_population_derivations()
    zv = zero_variance_note()
    mass_rows, mass_summary = hypergeometric_enumeration()
    bnd = h1_boundary()

    # observed tuning H1 for comparison (read-only from the frozen ledger)
    obs = {}
    for r in csv.DictReader(open(CAL / "raw" / "pilot_oc_tuning_curve.csv")):
        if float(r["tau_high"]) == 0.0:
            obs[int(float(r["pilot_size_q"]))] = {
                "H1_rate": float(r["H1_rate"]), "H1_count": int(r["H1_count"]),
                "H1_n": int(r["H1_n"]), "H2_rate": float(r["H2_rate"]),
                "H3_rate": float(r["H3_rate"])}

    comparison = []
    for q in PV2.PILOT_SIZES:
        a = mass_summary[f"LATENT_POSITIVE_ACTIONABLE|q={q}"]["analytic_P_actionable_call_at_tau0"]
        o = obs[q]["H1_rate"]
        n = obs[q]["H1_n"]
        se = math.sqrt(max(a * (1 - a), 1e-12) / n)
        comparison.append({
            "q": q, "analytic_P_actionable": a, "observed_tuning_H1": o,
            "difference": o - a, "mc_se_of_observed_at_analytic_p": se,
            "difference_in_se_units": (o - a) / se if se > 0 else None,
            "observed_within_3se": abs(o - a) <= 3 * se,
        })

    # write the probability-mass table
    with open(OUT / "d3b_hypergeometric_score_mass_v1.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mass_rows[0].keys()))
        w.writeheader()
        for r in mass_rows:
            w.writerow(r)

    with open(OUT / "d3b_estimand_dataflow_v1.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(DATAFLOW[0].keys()))
        w.writeheader()
        for r in DATAFLOW:
            w.writerow(r)

    with open(OUT / "d3b_lcb_method_comparison_v1.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(METHOD_COMPARISON[0].keys()))
        w.writeheader()
        for r in METHOD_COMPARISON:
            w.writerow(r)

    res = {
        "schema": "D3B_FINITE_POPULATION_ESTIMAND_AUDIT_V1_RESULTS",
        "audit": "OPAL-S / G3-D3B FINITE-POPULATION ESTIMAND AND DIAGNOSTIC-LCB VALIDITY AUDIT V1",
        "read_only": True, "new_scientific_run_executed": False, "pipeline_mutated": False,
        "evaluation_permitted": False,
        "input_hashes": inputs,
        "software": {"python": sys.version.split()[0],
                     "scipy": __import__("scipy").__version__},
        "section_3_finite_population_derivations": fp,
        "section_3_independence_probe": indep,
        "section_3_e1_vs_e3_identity": e1e3,
        "section_4_zero_variance": zv,
        "section_5_enumeration_summary": mass_summary,
        "section_5_analytic_vs_observed": comparison,
        "section_7_h1_boundary": bnd,
        "dataflow": DATAFLOW,
        "method_comparison_NON_EVIDENTIARY": {
            "label": "NON_EVIDENTIARY_METHOD_SENSITIVITY / NOT_FOR_MODEL_SELECTION",
            "rows": METHOD_COMPARISON},
    }
    (OUT / "d3b_finite_population_audit_v1_results.json").write_text(json.dumps(res, indent=2))

    # ---- self-check ----
    ok = {
        "E1_closed_form_matches_enumeration": all(c["match_E1"] for c in fp),
        "E2_closed_form_matches_enumeration": all(c["match_E2"] for c in fp),
        "naive_conservative_for_E1_everywhere": all(
            c["naive_conservative_for_E1"] for c in fp if c["S2"] > 0),
        "naive_anticonservative_for_E2_everywhere": all(
            c["naive_anticonservative_for_E2"] for c in fp if c["S2"] > 0),
        "probability_mass_sums_to_one": all(
            abs(v["total_probability_mass"] - 1.0) < 1e-9 for v in mass_summary.values()),
        "analytic_matches_observed_within_3se": all(c["observed_within_3se"] for c in comparison),
        "q8_point_below_target": bnd["point_rate"] < 0.90,
        "independence_probe_shows_non_iid": not indep["terms_are_iid"],
        # E1==E3 must hold for the three BINDING strata; LATENT_WEAK is a recorded FINDING
        # (round(0.6*16)=10 -> realized 0.625/0.375 vs prior 0.6/0.4), not a script error.
        "e1_equals_e3_on_binding_strata": all(
            r["realized_equals_prior"] for r in e1e3["per_stratum"]
            if r["stratum"] in ("LATENT_POSITIVE_ACTIONABLE", "LATENT_NULL",
                                "LATENT_POSITIVE_NONACTIONABLE")),
        "no_outputs_written": not any(
            p.exists() for p in [ROOT / "outputs" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2"]),
    }
    print(json.dumps({"self_check": ok,
                      "terms_are_iid": indep["terms_are_iid"],
                      "distinct_gx_for_same_own_vote": indep["distinct_gx_terms_for_identical_own_vote"],
                      "all_self_checks_pass": all(ok.values()),
                      "analytic_vs_observed": comparison,
                      "zero_variance_probabilities": {
                          k: {"P_zero_var": v["analytic_P_zero_sample_variance"],
                              "P_actionable": v["analytic_P_actionable_call_at_tau0"]}
                          for k, v in mass_summary.items() if "ACTIONABLE" in k and "NON" not in k},
                      "h1_boundary": bnd}, indent=2))
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
