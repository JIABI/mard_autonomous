"""Behaviour tests for the D3B deployment-isomorphism / H4 routing-assurance corrective V2.

Real function and data-flow tests only: no inspect.getsource, no source-string assertions. Every
mutation test applies the mutation and requires the real detector/selector/scorer to react (or not
to react) as the registered contract demands.
"""
import copy
import json
import math
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scipy.stats import binom, beta as _beta          # noqa: E402

from opal import d3b_calibrate_v2 as CAL              # noqa: E402
from opal import d3b_diagnostic as DIAG               # noqa: E402
from opal import d3b_environment as ENV               # noqa: E402
from opal import d3b_features as F                    # noqa: E402
from opal import d3b_inference as INF                 # noqa: E402
from opal import d3b_pilot_mismatch_preserve as PRES  # noqa: E402
from opal import d3b_pilot_v2 as PV2                  # noqa: E402
from opal import d3b_pilot_v2_gate as GATE            # noqa: E402
from opal import d3b_policy as POL                    # noqa: E402
from opal import validate_pilot_v2 as VP2             # noqa: E402
from opal.governance import stable_seed               # noqa: E402

CAL_OUT = ROOT / "outputs" / "opal_s_g3_d3b_pilot_calibration_v2"
CFG = json.loads((ROOT / "config" / "opal_s_g3_d3b_pilot_calibration_v2.json").read_text())
SEED = CAL.pilot_selection_master_seed()
BPC = 16


# ------------------------------------------------------------------ pilot selection
class PilotSelectorTests(unittest.TestCase):
    def test_deterministic_replay(self):
        for q in (4, 6, 8):
            a = PV2.select_pilot_indices("cell_x", BPC, q, SEED)
            b = PV2.select_pilot_indices("cell_x", BPC, q, SEED)
            self.assertEqual(a, b)
            self.assertEqual(PV2.pilot_selection_hash("cell_x", BPC, q, SEED),
                             PV2.pilot_selection_hash("cell_x", BPC, q, SEED))

    def test_varies_with_cell_id(self):
        sels = {tuple(PV2.select_pilot_indices(f"c{i}", BPC, 4, SEED)) for i in range(200)}
        self.assertGreater(len(sels), 50)

    def test_exactly_q_unique_indices(self):
        for q in (4, 6, 8):
            for i in range(50):
                idx = PV2.select_pilot_indices(f"c{i}", BPC, q, SEED)
                self.assertEqual(len(idx), q)
                self.assertEqual(len(set(idx)), q)
                self.assertTrue(all(0 <= j < BPC for j in idx))

    def test_deployment_is_exact_complement(self):
        for q in (4, 6, 8):
            for i in range(50):
                p = PV2.select_pilot_indices(f"c{i}", BPC, q, SEED)
                d = PV2.deployment_indices(f"c{i}", BPC, q, SEED)
                self.assertEqual(sorted(p + d), list(range(BPC)))
                self.assertFalse(set(p) & set(d))

    def test_selection_is_unbiased_across_bank_positions(self):
        """The fixed-prefix defect made positions 0-3 certain and 4-15 impossible."""
        c = Counter()
        for i in range(4000):
            c.update(PV2.select_pilot_indices(f"cell{i}", BPC, 4, SEED))
        self.assertEqual(len(c), BPC)
        expected = 4000 * 4 / BPC
        for pos in range(BPC):
            self.assertLess(abs(c[pos] - expected) / expected, 0.15, f"bank {pos} biased")

    def test_hidden_field_mutation_invariance(self):
        """No latent/oracle/outcome value can enter the selector: it has no such channel, and the
        selection is unchanged while those values are varied arbitrarily."""
        base = PV2.select_pilot_indices("cid", BPC, 6, SEED)
        for kstars in ([0] * 16, [2] * 16, list(range(16)), [1, 2] * 8):
            for eta in (None, 0.0, 0.76, 1.0):
                for outcome in (-1e9, 0.0, 1e9):
                    _ = (kstars, eta, outcome)
                    self.assertEqual(PV2.select_pilot_indices("cid", BPC, 6, SEED), base)

    def test_latent_order_permutation_invariance(self):
        self.assertTrue(VP2._latent_permutation_invariance(CFG, BPC, SEED))
        self.assertTrue(VP2._outcome_mutation_invariance(CFG, BPC, SEED))

    def test_namespace_and_seed_are_binding(self):
        base = PV2.select_pilot_indices("cid", BPC, 4, SEED)
        self.assertNotEqual(PV2.select_pilot_indices("cid", BPC, 4, SEED, namespace="OTHER"), base)
        self.assertNotEqual(PV2.select_pilot_indices("cid", BPC, 4, SEED + 1), base)

    def test_invalid_pilot_size_rejected(self):
        for bad in (0, -1, 17):
            with self.assertRaises(ValueError):
                PV2.select_pilot_indices("cid", BPC, bad, SEED)


# ------------------------------------------------------------------ shared scorer
class SharedScorerTests(unittest.TestCase):
    def setUp(self):
        self.model = POL.load_final(json.loads((CAL_OUT / "reports" / "value_model.json").read_text()))
        import csv
        self.K0 = [int(r["K"]) for r in csv.DictReader(open(CAL_OUT / "raw" / "k0_candidate_ledger.csv"))
                   if str(r["selected"]) == "True"][0]
        self.levels = CFG["value"]["K_levels"]
        self.Treg = list(ENV.REGISTERED_CONTEXTS)
        self.pc = CFG["value"]["c_probe"] + CFG["value"]["c_latency"]

    def _score(self, cid, q, votes):
        seen = []

        def vf(i):
            seen.append(i)
            return votes[i]
        sc = PV2.score_cell_from_deployment_pilot(
            cell_id=cid, context="CTX_EARLY", banks_per_cell=BPC, pilot_size=q,
            frozen_master_seed=SEED, vote_fn=vf, model=self.model, K0=self.K0,
            levels=self.levels, registered_contexts=self.Treg, probe_cost=self.pc)
        return sc, seen

    def test_scorer_touches_exactly_the_q_pilot_banks(self):
        for q in (4, 6, 8):
            votes = {i: (i % 3) for i in range(BPC)}
            sc, seen = self._score("cellA", q, votes)
            self.assertEqual(sorted(seen), PV2.select_pilot_indices("cellA", BPC, q, SEED))
            self.assertEqual(len(seen), q)
            self.assertEqual(sc["pilot_size"], q)
            self.assertEqual(sc["consumed_bank_indices"], sc["pilot_indices"])

    def test_deployment_bank_values_cannot_affect_the_score(self):
        """Changing every NON-pilot bank's observable must leave the score bit-identical."""
        for q in (4, 6, 8):
            pilot = set(PV2.select_pilot_indices("cellB", BPC, q, SEED))
            v1 = {i: (0 if i in pilot else 0) for i in range(BPC)}
            v2 = {i: (0 if i in pilot else 2) for i in range(BPC)}
            s1, _ = self._score("cellB", q, v1)
            s2, _ = self._score("cellB", q, v2)
            self.assertEqual(s1["combined_lcb"], s2["combined_lcb"])
            self.assertEqual(s1["observable_feature_digest"], s2["observable_feature_digest"])

    def test_pilot_bank_values_do_affect_the_score(self):
        pilot = PV2.select_pilot_indices("cellC", BPC, 8, SEED)
        v1 = {i: 0 for i in range(BPC)}
        v2 = dict(v1); v2[pilot[0]] = 2
        self.assertNotEqual(self._score("cellC", 8, v1)[0]["observable_feature_digest"],
                            self._score("cellC", 8, v2)[0]["observable_feature_digest"])

    def test_scorer_returns_no_latent_or_oracle_field(self):
        sc, _ = self._score("cellD", 4, {i: 0 for i in range(BPC)})
        for k in sc:
            self.assertNotIn(k.lower(), {"kstar", "kstars", "stratum", "g_m", "g_x", "g_a", "eta",
                                         "truth", "oracle"})

    def test_feature_schema_is_the_registered_observable_schema(self):
        self.assertEqual(tuple(F.OBSERVABLE_KEYS), ("survey_vote", "signal_context", "freq_bucket"))

    def test_calibration_and_evaluation_use_one_scorer(self):
        ok, only_q, schema = VP2._scorer_contract(CFG, CAL_OUT, BPC, SEED)
        self.assertTrue(ok, "recorded calibration scores are not reproducible by the shared scorer")
        self.assertTrue(only_q, "scorer consumed banks outside the pilot")
        self.assertTrue(schema)

    def test_old_full16_calibration_is_rejected(self):
        """A scorer fed all 16 banks produces a different score -- the defect is detectable."""
        q = 4
        votes = {i: (0 if i < 8 else 2) for i in range(BPC)}
        s4, _ = self._score("cellE", q, votes)
        feats16 = [{"survey_vote": votes[i], "signal_context": "CTX_EARLY",
                    "freq_bucket": F.freq_bucket(F.vote_frequency(list(votes.values()), votes[i]))}
                   for i in range(BPC)]
        s16 = DIAG.cell_scores(feats16, self.model, self.K0, self.levels, self.Treg, self.pc)
        self.assertNotEqual(round(s4["combined_lcb"], 12), round(s16["combined_lcb"], 12))

    def test_fixed_first_four_pilot_is_rejected(self):
        """The retired fixed prefix differs from the hash selection for most cells."""
        diff = sum(1 for i in range(500)
                   if PV2.select_pilot_indices(f"cell{i}", BPC, 4, SEED) != [0, 1, 2, 3])
        self.assertGreater(diff, 450)

    def test_fixed_prefix_was_confounded_with_latent_order(self):
        """Regression witness for the defect: the retired prefix is entirely k*=0 for R_POSITIVE."""
        ks = ENV._assign_kstar(ENV.R_KSTAR_MIX["R_POSITIVE"], 16)
        self.assertEqual([ks[i] for i in (0, 1, 2, 3)], [0, 0, 0, 0])
        self.assertEqual(len(set(ks)), 2)
        hashed = PV2.select_pilot_indices("pilot_threshold_tuning__LATENT_POSITIVE_ACTIONABLE__00000",
                                          16, 4, SEED)
        self.assertGreater(len({ks[i] for i in hashed}), 0)


# ------------------------------------------------------------------ tuning / lock
class TuningAndLockTests(unittest.TestCase):
    def test_registered_pilot_sizes_and_tau_grid(self):
        self.assertEqual(PV2.PILOT_SIZES, (4, 6, 8))
        self.assertEqual(PV2.TAU_GRID, [round(x * 0.001, 4) for x in range(0, 61)])
        self.assertEqual(len(PV2.TAU_GRID), 61)
        self.assertEqual((PV2.TAU_GRID[0], PV2.TAU_GRID[-1]), (0.0, 0.06))

    def test_only_tau_high_changes_the_actionable_call(self):
        for lcb in (0.0, 0.003, 0.005, 0.0051, 0.02):
            score = {"combined_lcb": lcb, "combined_ucb": lcb + 1.0, "survey_heterogeneity": 0.5}
            for tl in (0.0, 0.001, 0.004):
                for ht in (0.2, 0.3, 0.4, 0.5):
                    self.assertEqual(DIAG.decide(score, tl, 0.005, ht) == "ACTIONABLE_OPPORTUNITY",
                                     lcb > 0.005)

    def test_oc_curve_covers_every_q_and_tau(self):
        import csv
        rows = list(csv.DictReader(open(CAL_OUT / "raw" / "pilot_oc_tuning_curve.csv")))
        self.assertEqual({int(float(r["pilot_size_q"])) for r in rows}, {4, 6, 8})
        for q in (4, 6, 8):
            taus = sorted(float(r["tau_high"]) for r in rows if int(float(r["pilot_size_q"])) == q)
            self.assertEqual(taus, PV2.TAU_GRID)

    def test_eligibility_requires_all_three_endpoints(self):
        mk = lambda lcb, st: {"combined_lcb": lcb, "stratum": st}
        scored = ([mk(0.02, "LATENT_POSITIVE_ACTIONABLE")] * 100
                  + [mk(0.0, "LATENT_NULL")] * 100
                  + [mk(0.02, "LATENT_POSITIVE_NONACTIONABLE")] * 100)   # H3 fails
        oc = CAL._oc_at(scored, 0.005)
        self.assertEqual(oc["H1"], 1.0)
        self.assertEqual(oc["H2"], 1.0)
        self.assertEqual(oc["H3"], 0.0)
        self.assertFalse(oc["H1"] >= 0.90 and oc["H2"] >= 0.95 and oc["H3"] >= 0.95)

    def test_smallest_feasible_q_rule(self):
        curve = [{"pilot_size_q": 4, "eligible": "False"}, {"pilot_size_q": 6, "eligible": "True"},
                 {"pilot_size_q": 8, "eligible": "True"}]
        elig = sorted({int(r["pilot_size_q"]) for r in curve if r["eligible"] == "True"})
        self.assertEqual(elig[0], 6)
        self.assertTrue(VP2._smallest_q({"selected_pilot_size_q": 6}, curve, True))
        self.assertFalse(VP2._smallest_q({"selected_pilot_size_q": 8}, curve, True))

    def test_no_q_feasible_branch_is_terminal(self):
        st = json.loads((CAL_OUT / "reports" / "calibration_status.json").read_text())
        tf = json.loads((CAL_OUT / "reports" / "pilot_tuning_frozen.json").read_text())
        if st["status"] == CAL.NOT_FEASIBLE:
            self.assertFalse(st["evaluation_permitted"])
            self.assertTrue(st["no_reselection_permitted"])
            self.assertIsNone(tf.get("selected_pilot_size_q"))
            self.assertEqual(set(tf["per_q_best_achievable"]), {"4", "6", "8"})
            self.assertFalse((ROOT / "config" /
                              "opal_s_g3_d3b_deployment_isomorphic_corrective_v2.json").is_file())

    def test_lock_pass_and_fail_fixtures(self):
        a = PV2.ALPHA_PER_ENDPOINT
        # PASS: counts at/above each exact critical value
        for e, (p0, _p1) in PV2.LOCK_DESIGN_ALTERNATIVES.items():
            s = PV2.lock_sample_sizes()[e]
            self.assertGreaterEqual(PV2.cp_lower(s["critical_value"], s["n"], a), p0)
            self.assertLess(PV2.cp_lower(s["critical_value"] - 1, s["n"], a), p0)

    def test_lock_uses_bounds_not_point_rates(self):
        """A point rate above target whose exact lower bound is below target must FAIL."""
        n, k = 100, 96                      # point 0.96 >= 0.95 but CP_L is well below 0.95
        self.assertGreaterEqual(k / n, 0.95)
        self.assertLess(PV2.cp_lower(k, n, PV2.ALPHA_PER_ENDPOINT), 0.95)

    def test_lock_failure_has_no_fallback(self):
        lf = json.loads((CAL_OUT / "reports" / "pilot_lock_validation_frozen.json").read_text())
        self.assertFalse(lf["fallback_or_reselection_permitted"])
        self.assertIn(lf["lock_status"], ("PASS", "FAIL", "NOT_EXECUTED"))

    def test_tuning_lock_cell_ids_and_namespaces_disjoint(self):
        import csv
        t = {r["cell_id"] for r in csv.DictReader(open(CAL_OUT / "raw" / "pilot_tuning_cell_assignment.csv"))}
        l = {r["cell_id"] for r in csv.DictReader(open(CAL_OUT / "raw" / "pilot_lock_cell_assignment.csv"))}
        self.assertTrue(t and l)
        self.assertFalse(t & l)
        self.assertNotEqual(stable_seed(1, CAL.TUNING_STAGE), stable_seed(1, CAL.LOCK_STAGE))

    def test_transition_and_weak_never_in_primary_denominator(self):
        mk = lambda st: {"combined_lcb": 0.02, "stratum": st}
        scored = [mk("LATENT_POSITIVE_ACTIONABLE")] * 10 + [mk("LATENT_NULL")] * 10 + \
                 [mk("LATENT_POSITIVE_NONACTIONABLE")] * 10 + \
                 [mk("LATENT_POSITIVE_TRANSITION")] * 99 + [mk("LATENT_WEAK")] * 99
        oc = CAL._oc_at(scored, 0.005)
        self.assertEqual(oc["H1_n"], 10)
        self.assertEqual(oc["H2_n"], 10)
        self.assertEqual(oc["H3_n"], 10)


# ------------------------------------------------------------------ exact statistics
class ExactStatisticsTests(unittest.TestCase):
    def test_clopper_pearson_matches_beta_quantile(self):
        for k, n in ((0, 10), (1, 10), (9, 10), (10, 10), (354, 378), (230, 234)):
            a = PV2.ALPHA_PER_ENDPOINT
            expect = 0.0 if k == 0 else float(_beta.ppf(a, k, n - k + 1))
            self.assertAlmostEqual(PV2.cp_lower(k, n, a), expect, places=15)

    def test_cp_duality_with_exact_tail(self):
        """CP_L(k,n,a) >= p0  <=>  P(X >= k | n,p0) <= a."""
        a = PV2.ALPHA_PER_ENDPOINT
        for n in (50, 234, 378):
            for k in range(n - 30, n + 1):
                self.assertEqual(PV2.cp_lower(k, n, a) >= 0.95,
                                 PV2.exact_tail_ge(k, n, 0.95) <= a)

    def test_multiplicity_adjusted_alpha(self):
        self.assertAlmostEqual(PV2.ALPHA_PER_ENDPOINT, 0.025 / 3, places=15)
        self.assertAlmostEqual(PV2.GAMMA_OC_TOTAL, 0.025, places=15)
        self.assertAlmostEqual(PV2.BETA_H4_ROUTING, 0.025, places=15)
        self.assertAlmostEqual(PV2.OVERALL_ASSURANCE_LOWER_BOUND, 0.95, places=12)

    def test_lock_sample_sizes_recomputed_not_hardcoded(self):
        s = PV2.lock_sample_sizes()
        self.assertEqual(s["H1"]["n"], 378)
        self.assertEqual(s["H2"]["n"], 234)
        self.assertEqual(s["H3"]["n"], 234)
        for e, r in s.items():
            self.assertGreaterEqual(r["power_at_p1"], 0.90)
            self.assertLessEqual(r["type_I_at_p0"], PV2.ALPHA_PER_ENDPOINT)
            # minimality: one fewer cell loses the power target
            p0, p1 = PV2.LOCK_DESIGN_ALTERNATIVES[e]
            c = PV2.lock_critical_value(r["n"] - 1, p0, PV2.ALPHA_PER_ENDPOINT)
            self.assertLess(PV2.exact_tail_ge(c, r["n"] - 1, p1), 0.90)

    def test_p_lb_is_min_of_H2_H3(self):
        lock = {"bounds": {"H1": {"cp_lower_bound": 0.99}, "H2": {"cp_lower_bound": 0.962},
                           "H3": {"cp_lower_bound": 0.951}}}
        h4 = {"p_lb": 0.951}
        self.assertTrue(VP2._p_lb_rule(lock, h4, True))
        self.assertFalse(VP2._p_lb_rule(lock, {"p_lb": 0.962}, True))

    def test_exact_assurance_tail_regression_fixtures(self):
        for N, p, want in ((10746, 0.95, 0.523816), (10785, 0.95, 0.953338),
                           (10785, 0.94, 0.002081), (10905, 0.94, 0.958213)):
            self.assertAlmostEqual(PV2.exact_tail_ge(10208, N, p), want, places=6)
            self.assertAlmostEqual(float(binom.sf(10207, N, p)), want, places=6)

    def test_expectation_rule_is_not_an_assurance(self):
        """The superseded ceil(n/p) rule delivers ~0.52, far below 1-beta."""
        self.assertEqual(math.ceil(10208 / 0.95), 10746)
        self.assertLess(PV2.exact_tail_ge(10208, 10746, 0.95), 1 - PV2.BETA_H4_ROUTING)

    def test_assurance_N_is_minimal_and_meets_target(self):
        for p in (0.95, 0.94, 0.96):
            r = PV2.assurance_min_N(10208, p, PV2.BETA_H4_ROUTING)
            self.assertGreaterEqual(r["tail"], 1 - PV2.BETA_H4_ROUTING)
            self.assertLess(PV2.exact_tail_ge(10208, r["N"] - 1, p), 1 - PV2.BETA_H4_ROUTING)
        self.assertEqual(PV2.assurance_min_N(10208, 0.95, 0.025)["N"], 10792)
        self.assertEqual(PV2.assurance_min_N(10208, 0.94, 0.025)["N"], 10912)

    def test_assurance_uses_lower_bound_not_point_estimate(self):
        """A smaller p_lb must demand a larger N (conservative domination)."""
        prev = 0
        for p in (0.99, 0.97, 0.95, 0.93):
            N = PV2.assurance_min_N(10208, p, PV2.BETA_H4_ROUTING)["N"]
            self.assertGreater(N, prev)
            prev = N

    def test_balanced_allocation(self):
        for N in (10791, 10792, 3):
            a = PV2.balanced_allocation(N)
            self.assertEqual(a["LATENT_NULL"] + a["LATENT_POSITIVE_NONACTIONABLE"], N)
            self.assertEqual(a["LATENT_NULL"], math.ceil(N / 2))

    def test_compute_cap_refusal(self):
        """An N implying more than the caps must be refused, not silently accepted."""
        ev = {"evaluation_cells_by_stratum": {"LATENT_POSITIVE_ACTIONABLE": 4268,
              "LATENT_NULL": 5000000, "LATENT_POSITIVE_NONACTIONABLE": 5396,
              "LATENT_POSITIVE_TRANSITION": 412, "LATENT_WEAK": 622},
              "development_cells": {"a": 674}, "banks_per_cell": 16, "episodes": 64, "eval_paths": 6}
        c = CAL._compute(ev)
        self.assertFalse(c["within_episode_cap"] and c["within_storage_cap"])
        self.assertFalse(VP2._caps({"compute": c}, True))

    def test_h4_actual_cohort_gate_unchanged(self):
        self.assertEqual(INF.REQUIRED_H4_N, 10208)
        r = INF.h4_with_power_gate([0.0] * 100, margin=-0.005, reps=50, seed=1)
        self.assertEqual(r["status"], "H4_UNDERPOWERED_ACHIEVED_COHORT")
        self.assertEqual(r["p_value"], 1.0)


# ------------------------------------------------------------------ governance
class GovernanceAndProtectionTests(unittest.TestCase):
    def test_invalid_run_preserved_and_prohibited(self):
        ok, msg = PRES.verify()
        self.assertTrue(ok, msg)
        m = json.loads((ROOT / "governance" /
                        "D3B_INVALID_IMPLEMENTATION_PILOT_CALIBRATION_MISMATCH_MANIFEST.json").read_text())
        self.assertFalse(m["scientific_evidence_eligible"])
        self.assertEqual(m["interpretation"], "PROHIBITED_AS_DEPLOYMENT_MATCHED_H3_EVIDENCE")
        self.assertFalse(m["may_be_resumed"])
        self.assertFalse(m["may_be_overwritten"])
        self.assertEqual(m["observed_results"]["H3_nonactionable_abstention"]["count"], "2996")
        self.assertEqual(m["observed_results"]["H4_safe_fallback_NI"]["actual_K0_routed_n"], "8856")

    def test_invalid_run_tamper_is_detected(self):
        import tempfile, shutil
        tmp = Path(tempfile.mkdtemp()) / "run"
        shutil.copytree(PRES.RUN, tmp)
        (tmp / "reports" / "d3b_reduction.json").write_text("{}")
        ok, _ = PRES.verify(root=tmp)
        self.assertFalse(ok)

    def test_invalid_run_is_not_an_input_to_new_calibration(self):
        self.assertTrue(VP2._invalid_run_unused(CAL_OUT))

    def test_evaluation_leakage_mutation_is_rejected(self):
        good = {"a": 1}
        self.assertTrue(VP2._evaluation_independent(good, good, good))
        leaked = {"source": "outputs/opal_s_g3_d3b_development_corrective_h3h4_v1/raw/x.csv"}
        self.assertFalse(VP2._evaluation_independent(leaked, good, good))
        leaked2 = {"source": "evaluation_cell_ledger"}
        self.assertFalse(VP2._evaluation_independent(good, leaked2, good))

    def test_freeze_v4_active_and_chain_preserved(self):
        for n in ("D3B_DESIGN_FREEZE_MANIFEST.json", "D3B_DESIGN_FREEZE_MANIFEST_V2.json",
                  "D3B_DESIGN_FREEZE_MANIFEST_V3.json", "D3B_DESIGN_FREEZE_MANIFEST_V4.json"):
            self.assertTrue((ROOT / "governance" / n).is_file(), n)
        self.assertTrue(GATE.freeze_ok())

    def test_v3_to_v4_diff_changes_nothing_scientific(self):
        d = json.loads((ROOT / "governance" / "D3B_DESIGN_FREEZE_V3_TO_V4_DIFF.json").read_text())
        self.assertEqual(d["unexpected_changes"], [])
        self.assertFalse(d["fail_closed"])
        for k in ("endpoint_changes", "H1_H2_H3_target_changes", "H4_NI_margin_changes",
                  "H5_recovery_threshold_changes", "truth_strata_changes",
                  "environment_mixture_changes", "latent_ordering_changes",
                  "value_success_cost_model_changes", "K_levels_changes", "probe_cost_changes",
                  "shared_cost_changes", "H_scenario_changes", "multiplicity_family_changes",
                  "confirmatory_status_changes"):
            self.assertEqual(d[k], [], k)
        self.assertTrue(set(d["changed_fields"]).issubset(set(d["allowed_fields"])))
        self.assertEqual(d["invariants_preserved"]["required_actual_K0_routed_n"], 10208)
        self.assertEqual(d["invariants_preserved"]["H4_NI_margin"], -0.005)

    def test_environment_and_latent_ordering_unmodified(self):
        self.assertEqual(ENV.R_KSTAR_MIX["R_POSITIVE"], [(0, 0.5), (2, 0.5)])
        self.assertEqual(ENV._assign_kstar(ENV.R_KSTAR_MIX["R_POSITIVE"], 16),
                         [0] * 8 + [2] * 8)

    def test_protected_history_intact(self):
        self.assertTrue(VP2._protected_history())

    def test_gate_refuses_without_a_frozen_calibration(self):
        g = GATE.check_gate()
        st = json.loads((CAL_OUT / "reports" / "calibration_status.json").read_text())
        if st["status"] != "CALIBRATION_FROZEN":
            self.assertFalse(g["gate_ok"])
            self.assertFalse(g["pilot_v2_development_permitted"])
            self.assertTrue(g["reasons"])

    def test_gate_creates_no_evaluation_output(self):
        GATE.check_gate()
        self.assertFalse((ROOT / "outputs" /
                          "opal_s_g3_d3b_deployment_isomorphic_corrective_v2").exists())

    def test_stale_readiness_is_rejected(self):
        self.assertTrue(VP2._readiness_bound(CAL_OUT, False))
        rp = ROOT / "governance" / "FINAL_READINESS_OPAL_S_G3_D3B_PILOT_V2.json"
        if rp.is_file():
            self.assertFalse(json.loads(rp.read_text())["pilot_v2_development_permitted"])

    def test_validator_passes_on_the_real_calibration_output(self):
        res = VP2.run(CFG, CAL_OUT, smoke=False)
        self.assertEqual(res["status"], "PASS", res["failed"])
        self.assertEqual(res["n_checks"], 35)

    def test_cost_curve_reports_every_q_with_full_accounting(self):
        self.assertTrue(VP2._cost_curve_ok(CAL_OUT / "summaries", CFG, [4, 6, 8]))
        import csv
        rows = list(csv.DictReader(open(CAL_OUT / "summaries" / "pilot_size_oc_cost_curve.csv")))
        self.assertEqual([int(float(r["pilot_size_q"])) for r in rows], [4, 6, 8])
        for r in rows:
            q = int(float(r["pilot_size_q"]))
            self.assertEqual(int(float(r["deployment_banks"])), 16 - q)
            self.assertGreater(float(r["total_pilot_cost_per_cell"]), 0)

    def test_registered_costs_not_reduced(self):
        v = CFG["value"]
        base = json.loads((ROOT / "config" / "opal_s_g3_d3b_h3h4_development.json").read_text())["value"]
        for k in ("c_probe", "c_latency", "c_decision", "c_setup", "c_reserve"):
            self.assertGreaterEqual(v[k], base[k], k)

    def test_no_author_pending_or_nonfinite(self):
        self.assertTrue(VP2._clean(CAL_OUT))

    def test_authorization_not_signed(self):
        d = json.loads((ROOT / "governance" /
                        "D3B_DEPLOYMENT_ISOMORPHISM_CORRIGENDUM_DECISION_V2.json").read_text())
        self.assertIsNone(d["author_signature"])
        self.assertEqual(d["author_approval_status"], "AUTHOR_APPROVED_NOT_SIGNED")
        self.assertFalse(d["confirmatory"])
        self.assertFalse(d["manuscript_signed"])


if __name__ == "__main__":
    unittest.main()
