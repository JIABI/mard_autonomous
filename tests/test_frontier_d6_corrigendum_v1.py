"""D6 DESIGN CORRIGENDUM V1 tests — verify every revoked defect is fixed: cluster->iid (M_primary=1, CP n =
distinct fixtures), disjoint without-replacement partitions, exact-n-or-fail sampler, no plaintext validation
seed, cross-process-stable SHA-256 seeds, assurance LCB distinct + recomputed, adverse not certified,
sensitivity estimation-only, n_pos_cal=0, library >= 10x + doubling stable, no experiment output, zero drift."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CV1 = ROOT / "design" / "frontier_d6" / "corrigendum_v1"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(CV1))
import d6c_common as D                 # noqa: E402
import compute_d6c_power as P          # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

GOV = ROOT / "governance"
R = D.REPORTS
RES = FC.load_json(R / "D6_DESIGN_CORRIGENDUM_V1_RESULT.json")
BEST = RES.get("selected_design")


def _rows(n):
    return FC.read_csv(R / n)


def _b(x):
    return str(x) in ("True", "true", "1", "1.0")


class RevocationTests(unittest.TestCase):
    def test_d6_old_readiness_revoked(self):
        rr = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1.json")
        self.assertEqual(rr["status"], "D6_DESIGN_READINESS_REVOKED")
        self.assertFalse(rr["implementation_permitted"])
        self.assertEqual(len(rr["defects"]), 10)

    def test_d6_old_validation_seed_revoked(self):
        sr = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_VALIDATION_SEED_REVOCATION_V1.json")
        self.assertFalse(sr["old_commitment_valid"])
        self.assertEqual(sr["old_validation_seed_status"], "EXPOSED_IN_SOURCE_INVALIDATED")
        self.assertFalse(sr["design_task_creates_final_validation_seed"])

    def test_d6_no_plaintext_validation_seed(self):
        # scan the RNG-bearing design/power modules; literals built by concatenation so this test stays clean
        seed_val = "OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_MASTER_SEED" + "_v1_sealed"
        seed_var = "_VALIDATION_MASTER_SEED" + "_PLAINTEXT"
        for name in ("d6c_common.py", "compute_d6c_power.py", "register_v1.py", "freeze_d6_corrigendum_v1.py"):
            t = (CV1 / name).read_text()
            self.assertNotIn(seed_val, t, name)
            self.assertNotIn(seed_var, t, name)


class SeedTests(unittest.TestCase):
    def test_d6_no_python_hash_seed(self):
        import ast

        def calls_hash(src):
            return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash"
                       for n in ast.walk(ast.parse(src)))
        for f in CV1.glob("*.py"):
            self.assertFalse(calls_hash(f.read_text()), f.name)   # AST: real hash() calls only, not docstrings

    def test_d6_seed_stable_across_processes(self):
        code = ("import sys; sys.path.insert(0, r'%s'); sys.path.insert(0, r'%s'); import d6c_common as D; "
                "print(D.seed_int('NS','a',1, 2.5))" % (str(CV1), str(ROOT / "src")))
        outs = []
        for hs in ("0", "1", "random"):
            env = dict(os.environ, PYTHONHASHSEED=hs)
            outs.append(subprocess.check_output([sys.executable, "-c", code], env=env).decode().strip())
        self.assertEqual(len(set(outs)), 1, outs)


class SamplerTests(unittest.TestCase):
    def test_d6_sampler_returns_exact_n_or_fails(self):
        out, aud = D.sample_population_exact(30, "NULL_OPPORTUNITY", "D6C_UT_EXACT")
        self.assertEqual(len(out), 30)
        self.assertEqual(aud["returned_n"], 30)
        self.assertTrue(aud["all_distinct"])

    def test_d6_null_population_not_silently_short(self):
        with self.assertRaises(RuntimeError):
            D.sample_population_exact(25, "NULL_OPPORTUNITY", "D6C_UT_SHORT", max_draws=800)

    def test_d6_sampling_without_replacement(self):
        g = D.rng("D6C_UT_WOR")
        idx = g.choice(20000, size=1500, replace=False)
        self.assertEqual(len(set(idx.tolist())), 1500)


class PrimaryInferenceTests(unittest.TestCase):
    def test_d6_primary_m_equals_one(self):
        self.assertEqual(D.M_PRIMARY, 1)
        self.assertEqual(RES["m_primary"], 1)

    def test_d6_cp_n_equals_fixture_count(self):
        self.assertIsNotNone(BEST)
        self.assertEqual(BEST["total_campaigns"], BEST["total_fixtures"])
        self.assertEqual(BEST["total_banks"], BEST["total_fixtures"] * 200)

    def test_d6_repeated_campaigns_not_iid_primary(self):
        # the CP sample size is the number of DISTINCT fixtures, never fixtures*M (the revoked cluster-as-iid bug)
        cpa = _rows("06_cp_assumption_audit.csv")
        row = [r for r in cpa if r["assumption"] == "cp_n_equals_distinct_fixtures_not_pooled_campaigns"][0]
        self.assertTrue(_b(row["holds"]))
        self.assertNotIn("* M", (CV1 / "compute_d6c_power.py").read_text().split("k_lock = int")[1][:80])

    def test_d6_cp_assumptions_checked(self):
        cpa = _rows("06_cp_assumption_audit.csv")
        self.assertGreaterEqual(len(cpa), 6)
        self.assertTrue(all(_b(r["holds"]) for r in cpa))


class MethodTests(unittest.TestCase):
    def test_d6_threshold_order_statistic_rule(self):
        tc = _rows("04_threshold_class_rule.csv")[0]
        self.assertTrue(_b(tc["frozen_before_calibration"]))
        thr = D.threshold_class([0.5, 0.2, 0.2, 0.4])
        self.assertEqual(thr[0], D.NEG_INF)
        self.assertEqual(thr[-1], D.POS_INF)
        self.assertEqual(list(thr[1:-1]), [0.2, 0.4, 0.5])   # sorted unique

    def test_d6_tuning_lock_independent(self):
        cpa = _rows("06_cp_assumption_audit.csv")
        self.assertTrue(_b([r for r in cpa if r["assumption"] == "risk_lock_independent_of_tuning"][0]["holds"]))

    def test_d6_lock_validation_independent(self):
        pda = _rows("05_partition_disjointness_audit.csv")[0]
        self.assertEqual(int(pda["max_overlap_any_rep_any_candidate"]), 0)
        self.assertTrue(_b(pda["disjoint"]))

    def test_d6_partitions_disjoint(self):
        self.assertTrue(all(int(r["max_partition_overlap"]) == 0 for r in
                            [dict(max_partition_overlap=x["max_overlap_any_rep_any_candidate"])
                             for x in _rows("05_partition_disjointness_audit.csv")]))

    def test_d6_risk_lock_fallback(self):
        # a clearly adverse operating tau (true R0 high) must trigger risk-lock fallback (UCB>0.05)
        n = 400
        kmax = P._kmax_table(n)
        k_bad = int(0.08 * n)          # R0=0.08 -> ~32 flags >> kmax -> lock fails
        self.assertGreater(k_bad, kmax)
        self.assertGreater(FC.cp_upper(k_bad, n, D.RISK_ALPHA), D.FPR_TARGET)

    def test_d6_validation_never_changes_tau(self):
        src = (CV1 / "compute_d6c_power.py").read_text()
        # tau ('chosen') is selected in the tuning block before the lock count; validation only compares
        # s_val > chosen and never reassigns chosen after the validation count
        self.assertIn("chosen = float(", src.split("k_lock = int")[0])
        self.assertIn("s_val > chosen", src)
        after_val = src.split("k_val = int")[1].split("\ndef ")[0]
        self.assertNotIn("chosen =", after_val)


class AssuranceTests(unittest.TestCase):
    def test_d6_assurance_point_and_lcb_distinct(self):
        self.assertIsNotNone(BEST)
        self.assertIn("assurance_point", BEST)
        self.assertIn("assurance_cp_lcb", BEST)
        self.assertLess(BEST["assurance_cp_lcb"], BEST["assurance_point"] + 1e-9)
        self.assertNotAlmostEqual(BEST["assurance_cp_lcb"], BEST["assurance_point"], places=6)

    def test_d6_assurance_lcb_recomputed(self):
        recomputed = FC.cp_lower(int(BEST["success"]), int(BEST["R_outer"]), D.ALPHA_MC)
        self.assertAlmostEqual(recomputed, BEST["assurance_cp_lcb"], places=9)
        self.assertGreaterEqual(BEST["assurance_cp_lcb"], D.ASSURANCE_TARGET)
        self.assertGreaterEqual(BEST["assurance_point"], D.POINT_SUCCESS_TARGET)

    def test_d6_adverse_fpr_not_certified(self):
        adv = _rows("08_adverse_risk_rejection_oc.csv")
        self.assertTrue(all(float(r["cert_probability"]) <= 0.10 for r in adv))
        self.assertTrue(RES["adverse_risk_not_certified"])


class SensitivityAndCostTests(unittest.TestCase):
    def test_d6_sensitivity_estimation_only(self):
        self.assertFalse(RES["sensitivity_binding"])
        ke = _rows("13_knife_edge_assurance.csv")
        s = [r for r in ke if r["quantity"] == "POS_sensitivity"][0]
        self.assertEqual(s["role"], "ESTIMATION_ONLY")
        self.assertFalse(_b(s["admissible_binary_claim"]))
        self.assertLessEqual(BEST["sensitivity_ci_halfwidth"], D.SENS_CI_HALFWIDTH_TARGET)

    def test_d6_positive_calibration_removed(self):
        self.assertEqual(RES["n_pos_cal"], 0)
        self.assertEqual(P.N_POS_CAL, 0)

    def test_d6_library_large_enough(self):
        lib = _rows("03_design_power_library_audit.csv")
        self.assertTrue(all(_b(r["ten_x_rule_ok"]) for r in lib))
        self.assertGreaterEqual(P.L_NULL, 10 * P.MAX_NULL_NEED)

    def test_d6_library_doubling_stability(self):
        self.assertTrue(RES["library_doubling_stable"])

    def test_d6_cache_invalidates_on_code_change(self):
        key = P._cache_key()
        self.assertIn("code_hash", key)
        # the cache key binds the actual source hashes -> any code change changes the key -> cache invalidates
        self.assertEqual(key["code_hash"], FC.sha_obj({"d6c_common": FC.sha_file(CV1 / "d6c_common.py"),
                                                       "compute": FC.sha_file(CV1 / "compute_d6c_power.py")}))


class IntegrityTests(unittest.TestCase):
    def test_d6_no_old_grid_reuse(self):
        reg = FC.load_json(D.CONT_POP)["independence_audit"]
        self.assertTrue(reg["no_D5_D5B_lattice_point"])
        self.assertTrue(reg["D5B_fixture_ids_absent"])
        self.assertEqual(reg["on_exact_lattice_axis_values"], 0)

    def test_d6_no_experiment_output(self):
        # No FORMAL experiment output / run. (The production generator src/opal/generate_frontier_d6.py was later
        # created under the AUTHORIZED implementation task; a generator FILE is not an experiment run — only a
        # formal output dir or a granted experiment permission would be. This assertion is strengthened to check
        # the real invariant rather than the now-superseded design-phase file-absence proxy.)
        self.assertFalse((ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation").exists())
        self.assertFalse((ROOT / "outputs" / "opal_frontier_g3_d6_corrigendum_v1").exists())
        rd = ROOT / "governance" / "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V1.json"
        if rd.is_file():
            d = FC.load_json(rd)
            self.assertFalse(d["experiment_run_permitted"])
            self.assertFalse(d["independent_validation_permitted"])
            self.assertFalse(d["calibration_run_permitted"])

    def test_d6_source_immutability(self):
        # old D6 design preserved (revoked, not overwritten) + D5 dev raw unchanged
        snap = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_PRECORRIGENDUM_V1_HASHES.json")
        for rel, rec in snap["files"].items():
            if rec.get("present"):
                self.assertEqual(FC.sha_file(ROOT / rel), rec["sha256"], rel)
        from opal import corrective_reanalysis_v1 as CR
        self.assertEqual(CR.verify_source_unchanged()["source_raw_changed_files"], [])

    def test_d6_readiness_and_status(self):
        self.assertEqual(RES["status"], "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1")
        self.assertFalse(RES["experiment_run_permitted"])
        rd = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS.json")
        self.assertEqual(rd["status"], "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1")
        self.assertFalse(rd["experiment_run_permitted"])
        self.assertTrue(rd["validation_seed_required_at_future_run_gate"])


if __name__ == "__main__":
    unittest.main()
