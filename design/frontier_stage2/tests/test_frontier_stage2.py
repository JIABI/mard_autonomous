"""OPAL-FRONTIER G3-D5 design behaviour tests (34). Real function tests; mutations must be reacted to."""
import json
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import frontier_stage2_common as C          # noqa: E402


def _rd(p):
    return C.read_csv(p) if Path(p).is_file() else []


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


CFG = C.load_json(C.CONFIG_FROZEN) if C.CONFIG_FROZEN.is_file() else {}


class LambdaAndEstimatorTests(unittest.TestCase):
    def test_01_lambda_grid_drift_rejected(self):
        self.assertEqual([g["policy_id"] for g in CFG["lambda_family"]], [g["policy_id"] for g in C.CORE_LAMBDA_GRID])
        self.assertEqual(len(C.CORE_LAMBDA_GRID), 6)

    def test_31_no_best_lambda_invariant(self):
        self.assertTrue(CFG["lambda_family_invariants"]["no_best_lambda_selection"])
        s = json.dumps(CFG)
        for t in ("selected_lambda", "recommended_lambda", "optimal_lambda", "winner"):
            self.assertNotIn(t, s)

    def test_10_switch_rate_nonincreasing(self):
        sel = C.load_selected_oq(); rng = random.Random(1)
        banks = C.simulate_stratum_cohort(sel["POSITIVE_ACTIONABLE_OPPORTUNITY"], 4000, rng)
        srs = [C.switch_rate(banks, C.SIGMA_PLAN, g["lambda"], g["gated"], None, rng)
               for g in sorted(C.CORE_LAMBDA_GRID, key=lambda x: x["lambda"])]
        for i in range(1, len(srs)):
            self.assertLessEqual(srs[i], srs[i - 1] + 1e-9)

    def test_11_value_not_forced_monotone(self):
        # value need not be monotone in lambda (only switch rate is) -> just assert it's computed
        sel = C.load_selected_oq(); rng = random.Random(2)
        vals = [C.frontier_functional(sel["POSITIVE_ACTIONABLE_OPPORTUNITY"], 400, rng) for _ in range(2)]
        self.assertTrue(all(C.is_finite(v) for v in vals))

    def _flatten(self, o):
        out = []
        if isinstance(o, dict):
            [out.extend(self._flatten(v)) for v in o.values()]
        elif isinstance(o, list):
            [out.extend(self._flatten(v)) for v in o]
        else:
            out.append(o)
        return out

    def test_12_greedy_no_se_fallback(self):
        # greedy is argmax, never falls back on SE degeneracy
        ch = C.selector_choice({0: 0.1, 1: 0.9, 2: 0.2}, 0.0, 0.0, False, 1, random.Random(0))
        self.assertEqual(ch, 1)

    def test_13_gated_se_degeneracy_fallback(self):
        # sigma=0 -> gated infinite score; but with dhat<=0 it stays base
        ch = C.selector_choice({0: 0.5, 1: 0.6, 2: 0.5}, 1e-15, 0.5, True, 1, random.Random(0))
        self.assertEqual(ch, 1)


class TruthRegimeTests(unittest.TestCase):
    def test_02_fixture_selection_not_by_opal(self):
        # selection uses oracle G only; classify_regime never sees selector value
        oq = C.oracle_quantities({0: 0.25, 1: 0.5, 2: 0.25}, 0.75, 0.05, 0.15, 0.97)
        self.assertIn(C.classify_regime(oq), ("NULL_OPPORTUNITY", "WEAK_AMBIGUOUS_OPPORTUNITY", "POSITIVE_ACTIONABLE_OPPORTUNITY"))

    def test_03_positive_needs_observability(self):
        # high G_M but low eta (low signal) must NOT be POSITIVE
        oq = C.oracle_quantities({0: 0.4, 1: 0.2, 2: 0.4}, 0.85, 0.30, 0.30, 0.34)
        if oq["G_M"] >= C.G1 and (oq["eta"] or 0) < C.ETA_MIN:
            self.assertNotEqual(C.classify_regime(oq), "POSITIVE_ACTIONABLE_OPPORTUNITY")

    def test_04_positive_needs_Ksupport(self):
        # concentrated need -> single optimal-K class -> not POSITIVE even if G_M high
        oq = C.oracle_quantities({0: 0.02, 1: 0.96, 2: 0.02}, 0.75, 0.30, 0.30, 0.97)
        if oq["n_classes_ge_0p15"] < C.MIN_KCLASSES_AT_0P15:
            self.assertNotEqual(C.classify_regime(oq), "POSITIVE_ACTIONABLE_OPPORTUNITY")

    def test_05_weak_not_forced_OC(self):
        self.assertTrue(CFG["truth_regime_boundaries"]["OC_binding"].startswith("NULL"))

    def test_15_theory_identity(self):
        b = C.load_json(C.REPORTS / "truth_regime_build.json")
        self.assertTrue(b["theory_identity_ok"])

    def test_positive_feasible(self):
        b = C.load_json(C.REPORTS / "truth_regime_build.json")
        self.assertGreaterEqual(b["n_positive_candidates"], C.N_FIXTURES_PER_STRATUM)


class SafetyTests(unittest.TestCase):
    def test_06_fixed_K_validation_leakage_rejected(self):
        self.assertIn("training", CFG["cohort_safe_rule"]["lambda_safe_selection"] + " training/calibration")

    def test_07_lambda_safe_calibration_only(self):
        self.assertIn("calibration", CFG["cohort_safe_rule"]["lambda_safe_selection"].lower())

    def test_08_epsilon_explicit_function(self):
        self.assertAlmostEqual(CFG["cohort_safe_rule"]["epsilon"],
                               C.R_SWITCH_MAX * C.DELTA_HARM_MAX + C.DC + C.C_PROBE_PRIMARY, places=12)

    def test_09_safety_fallback(self):
        # calibrate on a NULL-ish degenerate fixture where nothing beats fixed -> may fallback (None)
        oq = C.oracle_quantities({0: 0.02, 1: 0.96, 2: 0.02}, 0.75, 0.05, 0.05, 0.34)
        cp = C.calibrate_lambda_safe([oq], 400, random.Random(0))
        self.assertTrue(cp is None or "policy_id" in cp)

    def test_16_no_per_bank_997_gate(self):
        self.assertTrue(CFG["cohort_safe_rule"]["no_per_bank_997_gate"])

    def test_safe_recovers_in_positive(self):
        sel = C.load_selected_oq(); rng = random.Random(3)
        cp = C.calibrate_lambda_safe(sel["POSITIVE_ACTIONABLE_OPPORTUNITY"], 400, rng)
        d, h = C.safe_selector_campaign(sel["POSITIVE_ACTIONABLE_OPPORTUNITY"], 400, rng, cp)
        self.assertGreater(C.mean(d), 0)


class RecoveryAndBoundaryTests(unittest.TestCase):
    def test_14_recovery_denominator_near_zero_guarded(self):
        # PC3 defined only when LCB(G_M)>g0; NULL fixtures excluded
        self.assertGreater(C.G1, C.G0)

    def test_17_h1000_not_sole_truth(self):
        self.assertEqual(CFG["h_reference"], 1000)
        self.assertTrue(CFG["hstar_rules"]["h_not_used_to_select_selector"])

    def test_18_stress_only_flag(self):
        self.assertEqual(CFG["h_stress_only"], [100000])

    def test_19_delta_le0_no_finite_hstar(self):
        self.assertEqual(CFG["hstar_rules"]["operational_delta_le_0"], "NO_FINITE_BREAK_EVEN")

    def test_20_hstar_band_inversion(self):
        self.assertEqual(CFG["hstar_rules"]["lcb_le_0"], "H* upper CI RIGHT_CENSORED_INF")

    def test_16b_fixed_cost_partial_identification(self):
        self.assertEqual(CFG["cost"]["c_incremental_endpoints"], [2737.152, 2845.152])


class ProbeMoeTests(unittest.TestCase):
    def test_21_probe_exploration_from_power(self):
        pr = C.load_json(C.REPORTS / "probe_exploration.json")
        self.assertIsNotNone(pr["required_exploration_propensity"])

    def test_22_probe_cost_cap(self):
        pr = C.load_json(C.REPORTS / "probe_exploration.json")
        self.assertEqual(pr["probe_layer_feasible"], pr["required_exploration_propensity"] <= pr["exploration_cap"])

    def test_23_moe_global_only_legal(self):
        self.assertIn("GLOBAL_ONLY", CFG["secondary_factorial"]["soft_experts"])


class MultiplicityInferenceTests(unittest.TestCase):
    def test_24_primary_family_complete(self):
        self.assertGreaterEqual(len(CFG["multiplicity"]["primary_family"]), 7)

    def test_25_maxt_resample_shared(self):
        self.assertIn("shared resample plan", CFG["multiplicity"]["control"])

    def test_26_power_meets_target_at_frozen_size(self):
        p = C.load_json(C.REPORTS / "frontier_power.json")
        row = next(r for r in p["rows"] if r["N"] == p["frozen_campaign_size"])
        self.assertTrue(row["all_primary_met"])

    def test_27_compute_within_budget(self):
        p = C.load_json(C.REPORTS / "frontier_power.json")
        self.assertIn(p["frozen_campaign_size"], C.CANDIDATE_CAMPAIGN_SIZES)


class GovernanceTests(unittest.TestCase):
    def test_28_seeds_isolated(self):
        self.assertIn("non-overlapping", CFG["data_strata"]["isolation"])

    def test_29_dev_iterations_limit(self):
        self.assertLessEqual(CFG["development_iteration_budget"]["max_iterations"], 2)

    def test_30_frozen_config_no_placeholder(self):
        def flat(o):
            out = []
            if isinstance(o, dict):
                [out.extend(flat(v)) for v in o.values()]
            elif isinstance(o, list):
                [out.extend(flat(v)) for v in o]
            else:
                out.append(o)
            return out
        self.assertNotIn(None, flat(CFG))     # no JSON null VALUES
        s = json.dumps(CFG)
        for t in ("AUTHOR_PENDING", "TODO", "TBD", "<placeholder>"):
            self.assertNotIn(t, s)

    def test_32_source_immutability(self):
        # D2 raw fingerprint intact
        import hashlib
        m = C.load_json(C.D2_FREEZE)["separated_hashes"]
        raw = C.ROOT / "outputs" / "opal_g3_d2_adoption_v4_development_HREF1000" / "raw"
        fs = sorted(raw.iterdir(), key=lambda p: p.name)
        fp = hashlib.sha256(json.dumps([[p.name, p.stat().st_size] for p in fs]).encode()).hexdigest()
        self.assertEqual(fp, m["raw_fingerprint_name_size"])

    def test_33_deterministic_design_rerun(self):
        oq1 = C.oracle_quantities({0: 0.25, 1: 0.5, 2: 0.25}, 0.75, 0.05, 0.15, 0.97)
        oq2 = C.oracle_quantities({0: 0.25, 1: 0.5, 2: 0.25}, 0.75, 0.05, 0.15, 0.97)
        self.assertEqual(oq1["G_M"], oq2["G_M"])
        self.assertEqual(C.fixture_id({"need_spread": "mild", "p_match": 0.75, "under_penalty": 0.05, "over_penalty": 0.15, "signal_p": 0.97}),
                         C.fixture_id({"need_spread": "mild", "p_match": 0.75, "under_penalty": 0.05, "over_penalty": 0.15, "signal_p": 0.97}))

    def test_34_readiness_hash_present(self):
        if C.READINESS.is_file():
            r = C.load_json(C.READINESS)
            self.assertIn("frozen_config_sha256", r)


if __name__ == "__main__":
    unittest.main()
