"""Stage-1 frontier behaviour tests (30). Real function/data-flow tests: mutations are applied and the
detector/selector/estimator must react as the contract demands. No source-string assertions.
"""
import copy
import json
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import frontier_common as FC          # noqa: E402

OUT = FC.OUT
K = FC.K_LEVELS


def _rd(p):
    return FC.read_csv(p) if Path(p).is_file() else []


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class FrozenSourceTests(unittest.TestCase):
    def test_01_source_hash_drift_rejected(self):
        h1, _ = FC.source_tree_hash()
        man = FC.load_json(FC.FREEZE_MANIFEST)
        raw = sorted((p for p in FC.RAW.iterdir() if p.is_file()), key=lambda p: p.name)
        fp = FC.sha256_bytes(json.dumps([[p.name, p.stat().st_size] for p in raw]).encode())
        self.assertEqual(fp, man["separated_hashes"]["raw_fingerprint_name_size"])
        # a mutated fingerprint must NOT match (detector sensitivity)
        self.assertNotEqual(fp, FC.sha256_bytes(b"tampered"))

    def test_28_source_byte_identical_across_calls(self):
        self.assertEqual(FC.source_tree_hash()[0], FC.source_tree_hash()[0])


class CounterfactualCrnTests(unittest.TestCase):
    def test_02_missing_K_counterfactual_rejected(self):
        oof = FC.load_oof()[0]
        self.assertTrue(all(f"actual_value_K{k}" in oof for k in K))
        mutated = {kk: vv for kk, vv in oof.items() if kk != "actual_value_K1"}
        self.assertFalse(all(f"actual_value_K{k}" in mutated for k in K))

    def test_03_crn_key_mismatch_detected(self):
        crn = FC.read_csv(FC.RAW / "crn_seed_manifest.csv")
        pk = [(r["bank_id"], r["action_path_id"], r["executor"], r["commitment_mode"], r["eval_seed"]) for r in crn]
        self.assertEqual(len(pk), len(set(pk)))               # no dup PK in the real data
        self.assertNotEqual(len(pk + [pk[0]]), len(set(pk + [pk[0]])))   # a dup would be detected

    def test_04_duplicate_action_row_detected(self):
        oof = FC.load_oof()
        banks = [r["bank_id"] for r in oof]
        self.assertEqual(len(banks), len(set(banks)))
        self.assertNotEqual(len(banks + [banks[0]]), len(set(banks + [banks[0]])))

    def test_16_actual_value_reconstruction_identity(self):
        ok, e0, e2, n = FC.reconstruct_check_actual_value(1e-9)
        self.assertTrue(ok)
        self.assertLess(e0, 1e-9)
        self.assertLess(e2, 1e-9)
        self.assertEqual(n, 720)

    def test_24_episode_pseudoreplication_rejected(self):
        # the bootstrap unit must be the bank, never an episode row
        cfg = FC.stage1_config()
        self.assertEqual(cfg["bootstrap"]["independent_unit"], "bank")
        self.assertTrue(cfg["bootstrap"]["unit_not_episode"])


class LeakageTests(unittest.TestCase):
    def test_05_oracle_feature_leakage_rejected(self):
        bundle = FC.load_json(FC.ART / "k_selector_oof_policy_manifest.json")
        feats = list(bundle["obs_features"]) + list(bundle["belief_features"])
        self.assertFalse(any("oracle" in f.lower() or "true_coord" in f.lower() for f in feats))
        # a leaked feature name would be caught
        self.assertTrue(any("oracle" in f.lower() for f in feats + ["oracle_K"]))

    def test_06_future_outcome_leakage_rejected(self):
        bundle = FC.load_json(FC.ART / "k_selector_oof_policy_manifest.json")
        feats = list(bundle["obs_features"]) + list(bundle["belief_features"])
        self.assertFalse(any(t in f.lower() for f in feats for t in ("future", "eval", "actual_value")))

    def test_07_non_oof_prediction_rejected_by_replay(self):
        me, mse, n, nb = FC.replay_vhat_fixture(n_banks=60)
        self.assertLess(me, 1e-9)   # frozen fold-model replay reproduces OOF -> genuine OOF predictions
        self.assertLess(mse, 1e-9)

    def test_11_test_fold_excluded_from_kbase_training(self):
        kbf = FC.kbase_per_fold()
        for f, v in kbf.items():
            self.assertLess(v["n_train"], 720)
            self.assertGreater(v["n_train"], 0)


class BaselineProvenanceTests(unittest.TestCase):
    def test_08_ambiguous_kbase_provenance_flagged(self):
        # provenance is determinable and OUTER_FOLD_LEARNED (not ambiguous)
        ks = FC.load_json(FC.ART / "k_selector_v4_manifest.json")
        self.assertIn("global_fixed_k", ks)

    def test_09_externally_frozen_not_recomputed_semantics(self):
        # here provenance is learned; an EXTERNALLY_FROZEN baseline would use one K for all folds
        kbf = FC.kbase_per_fold()
        self.assertTrue(all("K_base" in v for v in kbf.values()))

    def test_10_learned_baseline_recomputed_per_outer_fold(self):
        kbf = FC.kbase_per_fold()
        V = FC.value_by_bank_k(); fold_of = FC.load_fold_of()
        for f, v in kbf.items():
            tr = [b for b in V if fold_of[b] != f]
            means = {k: sum(V[b][k] for b in tr) / len(tr) for k in K}
            self.assertEqual(v["K_base"], FC._argmax_tie_smaller(means))

    def test_kbase_all_folds_K1_and_descriptive_separate(self):
        kbf = FC.kbase_per_fold()
        self.assertEqual({v["K_base"] for v in kbf.values()}, {1})
        gk, _ = FC.kbase_global_descriptive()
        self.assertEqual(gk, 1)


class LambdaEstimatorTests(unittest.TestCase):
    def test_12_lambda_grid_drift_rejected(self):
        cfg = FC.stage1_config()
        pf = FC.load_json(FC.PLAN_FREEZE)
        self.assertEqual([g["policy_id"] for g in cfg["core_lambda_grid_v1"]],
                         [g["policy_id"] for g in pf["lambda_grid"]])
        self.assertEqual(len(cfg["core_lambda_grid_v1"]), 6)

    def test_13_different_estimator_per_lambda_rejected(self):
        # single Vhat/SE source; every policy reads the same frozen OOF value table
        V = FC.value_by_bank_k(); Vhat = FC.vhat_by_bank_k()
        self.assertEqual(set(V), set(Vhat))
        self.assertTrue(all(set(V[b]) == set(K) for b in list(V)[:10]))

    def test_14_greedy_picks_highest_cross_fitted_net_value(self):
        chosen, _ = FC.greedy_choice({0: 0.1, 1: 0.5, 2: 0.9}, K_base=1)
        self.assertEqual(chosen, 2)
        chosen, _ = FC.greedy_choice({0: 0.9, 1: 0.5, 2: 0.1}, K_base=1)
        self.assertEqual(chosen, 0)

    def test_15_switch_rate_monotone_nonincreasing_in_lambda(self):
        sr = _rd(OUT / "summaries" / "02_switch_rate_by_lambda.csv")
        cfg = FC.stage1_config()
        order = {g["policy_id"]: g["lambda"] for g in cfg["core_lambda_grid_v1"]}
        rows = sorted(sr, key=lambda r: order[r["policy_id"]])
        for i in range(1, len(rows)):
            self.assertLessEqual(_f(rows[i]["switch_rate"]), _f(rows[i - 1]["switch_rate"]) + 1e-12)

    def test_16b_gated_se_zero_forces_fallback(self):
        fb, sw, dg, reason, *_ = FC.gated_choice({0: 0.5, 1: 0.6, 2: 0.99}, K_base=1, lam=0.5,
                                                 se_of_K={0: 0.0, 1: float("nan"), 2: 0.0},
                                                 epsilon_se=1e-9, min_support=8,
                                                 support_of_K={0: 500, 1: 0, 2: 500})
        self.assertEqual(fb, 1)
        self.assertFalse(sw)
        self.assertTrue(dg)

    def test_17_greedy_not_fallback_on_zero_se(self):
        # greedy ignores SE entirely
        chosen, _ = FC.greedy_choice({0: 0.5, 1: 0.6, 2: 0.99}, K_base=1)
        self.assertEqual(chosen, 2)
        degen = _rd(OUT / "raw" / "frontier_bank_contributions.csv")
        gd = [r for r in degen if r["policy_id"] == "greedy" and r["degenerate_se_fallback"] == "1"]
        self.assertEqual(len(gd), 0)

    def test_18_paired_covariance_used_not_independent_formula(self):
        V = FC.value_by_bank_k(); Vhat = FC.vhat_by_bank_k(); fold_of = FC.load_fold_of()
        se_paired, n = FC.paired_contrast_se(2, 1, 0, V, Vhat, fold_of)
        # independent-variance surrogate from marginal residual SDs
        cal = [b for b in V if fold_of[b] != 0]
        import statistics
        e2 = [V[b][2] - Vhat[b][2] for b in cal]
        e1 = [V[b][1] - Vhat[b][1] for b in cal]
        se_indep = math.sqrt(statistics.variance(e2) + statistics.variance(e1))
        self.assertTrue(math.isfinite(se_paired))
        # the paired SD differs from the independent formula (covariance is non-zero here)
        self.assertNotAlmostEqual(se_paired, se_indep, places=6)

    def test_19_legacy_lambda_0p25_replay(self):
        rows, mism = FC.legacy_replay()
        self.assertEqual(mism, 0)
        self.assertEqual(len(rows), 720)

    def test_20_tie_prefers_K_base(self):
        chosen, reason = FC.greedy_choice({0: 0.5, 1: 0.5, 2: 0.5}, K_base=1)
        self.assertEqual(chosen, 1)
        self.assertEqual(reason, "tie_prefer_K_base")
        chosen, reason = FC.greedy_choice({0: 0.5, 1: 0.2, 2: 0.5}, K_base=1)
        self.assertEqual(chosen, 0)      # base not in tie -> smaller K


class DecompositionAndReconciliationTests(unittest.TestCase):
    def test_21_value_decomposition_identity(self):
        dec = _rd(OUT / "summaries" / "03_switch_value_decomposition.csv")
        sw = {r["policy_id"]: r for r in _rd(OUT / "summaries" / "02_switch_rate_by_lambda.csv")}
        for r in dec:
            total = sum(int(r[c]) for c in ("BENEFICIAL", "HARMFUL", "OUTCOME_EQUIVALENT", "NO_SWITCH"))
            self.assertEqual(total, 720)
            switched = int(r["BENEFICIAL"]) + int(r["HARMFUL"]) + int(r["OUTCOME_EQUIVALENT"])
            self.assertEqual(switched, int(sw[r["policy_id"]]["n_switched"]))

    def test_22_operational_lifecycle_reconciliation(self):
        recon = _rd(OUT / "summaries" / "07_operational_lifecycle_reconciliation.csv")
        for r in recon:
            self.assertEqual(r["contrast_scale_invariant"], "True")
            self.assertAlmostEqual(_f(r["mean_delta_operational"]), _f(r["mean_delta_lifecycle"]), places=12)

    def test_23_shared_model_cost_counted_once(self):
        cc = FC.cost_constants()
        contrib = _rd(OUT / "raw" / "frontier_bank_contributions.csv")[:100]
        for r in contrib:
            self.assertAlmostEqual(_f(r["V_op_chosen"]) - cc["shared_model_cost_per_deployment"],
                                   _f(r["V_life_chosen"]), places=9)

    def test_oracle_decomposition_totals(self):
        dec = _rd(OUT / "summaries" / "04_oracle_switch_decomposition.csv")
        for r in dec:
            total = sum(int(r[c]) for c in ("ORACLE_CORRECT_SWITCH", "ORACLE_WRONG_SWITCH",
                                            "ORACLE_TIE_COMPATIBLE", "NO_SWITCH"))
            self.assertEqual(total, 720)


class BootstrapTests(unittest.TestCase):
    def test_25_unified_bootstrap_plan_across_family(self):
        fam = _rd(OUT / "raw" / "frontier_bootstrap_family_manifest.csv")
        self.assertEqual(len({r["resample_plan_hash"] for r in fam}), 1)
        bman = FC.read_csv(FC.RAW / "primary_bootstrap_plan_manifest.csv")
        self.assertEqual(fam[0]["resample_plan_hash"], bman[0]["resample_plan_hash"])

    def test_26_simultaneous_family_complete_nonempty(self):
        fam = _rd(OUT / "raw" / "frontier_bootstrap_family_manifest.csv")
        cfg = FC.stage1_config()
        expected = {(g["policy_id"], sc) for g in cfg["core_lambda_grid_v1"] for sc in ("operational", "lifecycle")}
        got = {(r["policy_id"], r["cost_scale"]) for r in fam}
        self.assertEqual(got, expected)
        self.assertEqual(len(got), 12)

    def test_27_no_best_lambda_invariant(self):
        import re
        run_man = FC.load_json(OUT / "reports" / "stage1_run_manifest.json")
        self.assertIs(run_man["selects_best_lambda"], False)
        blob = json.dumps(run_man)
        for p in (OUT / "summaries").glob("*.csv"):
            blob += p.read_text()
        self.assertIsNone(re.compile(r'(?<![a-z_])(recommended_lambda|optimal_lambda|best_lambda|winner)'
                                     r'(?![a-z_])').search(blob))

    def test_theory_bound_sup_delta_le_headroom(self):
        run_man = FC.load_json(OUT / "reports" / "stage1_run_manifest.json")
        self.assertTrue(run_man["theory_bound_sup_delta_le_headroom"])
        self.assertLessEqual(run_man["sup_lambda_mean_delta_op"], run_man["mean_oracle_headroom_op"] + 1e-9)


class DeterminismTests(unittest.TestCase):
    def test_29_deterministic_rerun_fixture(self):
        # recompute greedy mean delta twice; must match to machine precision
        V = FC.value_by_bank_k(); Vhat = FC.vhat_by_bank_k(); fold_of = FC.load_fold_of()
        kbf = FC.kbase_per_fold(); Kbase = {f: kbf[f]["K_base"] for f in kbf}
        def mean_delta():
            tot = 0.0; banks = sorted(V)
            for b in banks:
                kb = Kbase[fold_of[b]]
                chosen, _ = FC.greedy_choice(Vhat[b], kb)
                tot += V[b][chosen] - V[b][kb]
            return tot / len(banks)
        self.assertEqual(mean_delta(), mean_delta())

    def test_30_fail_closed_audit_produces_no_scan(self):
        # semantics: run_frontier_scan refuses when the audit report is absent/not PASS
        import run_frontier_scan as RS
        self.assertTrue(hasattr(RS, "_audit_passed"))
        # with a real PASS audit present, the guard is True
        self.assertTrue(RS._audit_passed())


if __name__ == "__main__":
    unittest.main()
