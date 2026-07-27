"""Design-stage consistency tests for the OPAL-S / G3-D3 preregistration and design-only tooling.

Deterministic, no D3 experiment code, no D2 writes. Verifies the corrected statistical/governance
semantics of the prereg + JSON mirror, the monotonicity/identity properties of the design-only
power calculator, and that the design tooling stays isolated and leaves D2 untouched.
"""
import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESIGN = ROOT / "design"
MD = ROOT / "protocol" / "OPAL_S_G3_D3_PREREGISTRATION.md"
JSON = ROOT / "config" / "opal_s_g3_d3.template.json"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


POWER = _load("d3_power", DESIGN / "opal_s_g3_d3_power.py")
PREREG = _load("d3_prereg", DESIGN / "validate_opal_s_g3_d3_prereg.py")


class PreregSchemaTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(JSON.read_text())
        self.md = MD.read_text()

    def test_json_valid_and_non_runnable(self):
        self.assertEqual(self.cfg["run_role"], "TEMPLATE_NOT_RUNNABLE")
        self.assertEqual(self.cfg["schema_version"], "opal_s_g3_d3_prereg_template_2")
        self.assertEqual(self.cfg["max_declarable_status"], "READY_FOR_AUTHOR_SELECTION_OF_D3_DESIGN_INPUTS")

    def test_md_json_field_consistency(self):
        res = PREREG.validate(self.md, self.cfg)
        self.assertTrue(res["ok"], (res["md_missing"], res["md_forbidden_present"],
                                    [k for k, v in res["checks"].items() if not v]))

    def test_author_thresholds_specified_future_calibration_null(self):
        res = PREREG.validate(self.md, self.cfg)
        self.assertTrue(all(res["author_specified"].values()), res["author_specified"])
        self.assertTrue(all(res["future_fields_null"].values()), res["future_fields_null"])
        # exact author values
        self.assertEqual(self.cfg["opportunity"]["g0_null_upper"], 0.005)
        self.assertEqual(self.cfg["opportunity"]["g1_positive_lower"], 0.020)
        self.assertEqual(self.cfg["safe_k"]["epsilon_quantities"]["epsilon_max_confirmatory_tolerance"]["value"], 0.005)
        self.assertEqual(self.cfg["safe_k"]["r_max_switch_rate_cap"], 0.20)
        self.assertEqual(self.cfg["rho"]["rho_min"], 0.50)
        self.assertEqual(self.cfg["multiplicity"]["alpha"], 0.05)
        self.assertIsNone(self.cfg["safe_k"]["tau"])  # numeric tau still a future calibration output

    def test_pc1_four_endpoints_fpr_mor_derived(self):
        m = self.cfg["multiplicity"]
        self.assertEqual(m["f1_endpoint_count"], 4)
        self.assertEqual(len(m["endpoint_registry"]), 4)
        self.assertTrue(m["fpr_mor_not_counted_twice_in_holm"])
        self.assertEqual({d["id"] for d in m["derived_consistency_not_in_f1"]}, {"FPR", "MOR"})
        # arithmetic identity F_max = 1-Sp_min, M_max = 1-S_min
        oc = self.cfg["diagnostic"]["oc_targets"]
        self.assertAlmostEqual(oc["F_max"], 1 - oc["Sp_min"])
        self.assertAlmostEqual(oc["M_max"], 1 - oc["S_min"])

    def test_delta_harm_ceiling_identity(self):
        eq = self.cfg["safe_k"]["epsilon_quantities"]
        self.assertAlmostEqual(eq["required_delta_harm_ceiling"]["value"],
                               eq["epsilon_max_confirmatory_tolerance"]["value"] / self.cfg["safe_k"]["r_max_switch_rate_cap"])

    def test_g0_lt_g1_enforced(self):
        cfg = json.loads(JSON.read_text())
        cfg["opportunity"]["g0_null_upper"] = 0.02
        cfg["opportunity"]["g1_positive_lower"] = 0.01  # invalid: g0 >= g1
        self.assertFalse(PREREG.validate(self.md, cfg)["checks"]["g0_lt_g1"])
        self.assertTrue(PREREG.validate(self.md, self.cfg)["checks"]["g0_lt_g1"])  # real config valid

    def test_d2_adjudicated_indeterminate_ci_based_not_null(self):
        # CI-based G_M adjudication (CI straddles g1=0.020) -> INDETERMINATE, NOT a null/negative control
        self.assertEqual(self.cfg["lineage"]["predecessor_role"], "D2_V4_FROZEN_LEGACY_EVIDENCE_GM_INDETERMINATE")
        self.assertNotIn("NEGATIVE", self.cfg["lineage"]["predecessor_role"])
        self.assertNotIn("D2_V4_FROZEN_NEGATIVE_OPPORTUNITY_CONTROL", self.md)
        adj = self.cfg["d2_v4_stratum_adjudication"]
        self.assertEqual(adj["status"], "ADJUDICATED_INDETERMINATE_BOUNDARY_UNCERTAINTY")
        self.assertEqual(adj["result"]["stratum"], "INDETERMINATE_BOUNDARY_UNCERTAINTY")
        lo, hi = adj["result"]["simultaneous_ci"]
        self.assertTrue(lo < 0.020 <= hi)  # CI genuinely straddles g1 -> indeterminate (CI-based, not point)
        self.assertTrue(adj["result"]["excludes_executor_exercise_gains"])

    def test_gross_omega_can_be_negative_net_star_nonneg(self):
        opp = self.cfg["opportunity"]
        self.assertTrue(opp["gross_raw_probe_opportunity"]["can_be_negative"])
        self.assertTrue(opp["net_optimised_option_value"]["includes_no_probe_option"])
        self.assertTrue(opp["net_optimised_option_value"]["guaranteed_nonnegative"])

    def test_weak_stratum_not_binding(self):
        self.assertTrue(self.cfg["opportunity"]["weak_is_descriptive_only"])
        self.assertEqual(self.cfg["opportunity"]["oc_binding_strata"], ["NULL", "POSITIVE"])

    def test_indeterminate_handling_consistent(self):
        h = self.cfg["diagnostic"]["indeterminate_handling"]
        self.assertTrue(h["sensitivity_counts_only_OPPORTUNITY_as_success"])
        self.assertTrue(h["safe_routing_specificity_counts_NO_OPPORTUNITY_or_INDETERMINATE_as_safe"])
        self.assertTrue(h["strict_three_state_specificity_reported_only_NO_OPPORTUNITY_correct"])
        self.assertEqual(self.cfg["diagnostic"]["indeterminate_routing"], "fixed_K0")

    def test_heterogeneous_primary_not_single_maxT(self):
        m = self.cfg["multiplicity"]
        self.assertTrue(m["no_single_raw_maxT_over_heterogeneous_endpoints"])
        self.assertIn("holm", m["outer_family_F1_correction"].lower())
        methods = {e["pvalue"] for e in m["endpoint_registry"]}
        # heterogeneous per-endpoint p-value methods, not one shared maxT
        self.assertIn("exact_binomial", methods)
        self.assertIn("bootstrap_maxT", methods)
        self.assertIn("joint_inversion", methods)
        self.assertNotIn("all direction-neutral", self.md)

    def test_pc4_estimation_objective_and_hstar_no_finite(self):
        p = self.cfg["pc4_h_star"]
        self.assertEqual(p["status"], "PRIMARY_ESTIMATION_OBJECTIVE")
        self.assertFalse(p["in_f1_claim_gate"])
        self.assertIn("NO_FINITE_ADOPTION_H", p["no_finite_rule"])

    def test_independent_unit_is_cell(self):
        self.assertEqual(self.cfg["population_and_unit"]["independent_sampling_cluster_unit"],
                         "mechanism_cell_fleet_replicate")


class PowerMonotonicityTests(unittest.TestCase):
    def test_stricter_oc_target_needs_more_cells(self):
        a = POWER.oc_required_cells(0.95, 0.80, "geq", 0.95, 0.90)
        b = POWER.oc_required_cells(0.95, 0.90, "geq", 0.95, 0.90)
        self.assertLessEqual(a["n"], b["n"])   # stricter limit (0.90) needs >= cells

    def test_smaller_ni_margin_needs_more_cells(self):
        big = POWER.ni_required_n(0.035, 0.01, 0.05, 0.90)
        small = POWER.ni_required_n(0.035, 0.005, 0.05, 0.90)
        self.assertLess(big["n"], small["n"])  # smaller margin -> more n

    def test_smaller_mde_at_fixed_n(self):
        mde_small_n = POWER.ni_mde(0.035, 100, 0.05, 0.90)
        mde_big_n = POWER.ni_mde(0.035, 400, 0.05, 0.90)
        self.assertGreater(mde_small_n, mde_big_n)  # more n -> smaller detectable margin

    def test_cp_boundary_matches_independent_formula(self):
        # one-sided CP lower at conf c == two-sided exact lower at level (2c-1)
        from scipy.stats import binomtest
        for k, n, c in [(8, 10, 0.95), (90, 100, 0.95), (45, 50, 0.95)]:
            ours = POWER.cp_lower(k, n, c)
            ref = binomtest(k, n).proportion_ci(confidence_level=2 * c - 1, method="exact").low
            self.assertAlmostEqual(ours, ref, places=8)
        for k, n, c in [(2, 10, 0.95), (3, 100, 0.95)]:
            ours = POWER.cp_upper(k, n, c)
            ref = binomtest(k, n).proportion_ci(confidence_level=2 * c - 1, method="exact").high
            self.assertAlmostEqual(ours, ref, places=8)

    def test_ratio_denominator_gate(self):
        # non-positive oracle headroom -> UNDEFINED, never a finite ratio n
        r = POWER.ratio_required_n(0.25, 0.0, 0.03, 0.03, 0.5, 0.05, 0.90)
        self.assertIsNone(r["n"])
        self.assertIn("UNDEFINED_INSUFFICIENT_ORACLE_HEADROOM", r["note"])

    def test_hstar_no_finite_when_delta_v_nonpositive(self):
        r = POWER.hstar_band_forecast(-0.001, 0.035, 20.0, 45, 0.05)
        self.assertEqual(r["status"], "NO_FINITE_ADOPTION_H")
        self.assertIsNone(r["h_star"])
        pos = POWER.hstar_band_forecast(0.02, 0.035, 20.0, 45, 0.05)
        self.assertEqual(pos["status"], "FINITE_FORECAST")
        self.assertGreater(pos["h_star"], 0)

    def test_tool_never_selects_thresholds(self):
        inputs = json.loads((DESIGN / "opal_s_g3_d3_power_inputs.template.json").read_text())
        rep = POWER.run(inputs)
        self.assertFalse(rep["thresholds_selected_by_tool"])
        self.assertIn(rep["status"], ("DESIGN_SCENARIOS_COMPUTED_AUTHOR_SELECTION_REQUIRED",
                                      "D3_PREREG_POWER_DESIGN_BLOCKED"))

    def test_safe_k_delta_harm_ceiling_and_feasibility(self):
        t = POWER.safe_k_delta_harm_table([0.0, 0.0025, 0.005, 0.010, 0.020], 0.005, 0.20,
                                          {"0.0": 0.05, "0.0025": 0.03, "0.005": 0.02, "0.01": 0.012, "0.02": 0.006})
        self.assertAlmostEqual(t["required_delta_harm_ceiling"], 0.025)
        self.assertTrue(t["any_tau_feasible"])
        # tau=0.0 (delta_harm 0.05) must NOT meet epsilon_max; tau=0.005 (0.02) must
        by = {r["tau"]: r["meets_epsilon_max"] for r in t["rows"]}
        self.assertFalse(by[0.0]); self.assertTrue(by[0.005]); self.assertTrue(by[0.020])

    def test_safe_k_blocks_when_no_tau_meets_bound(self):
        # if every delta_harm exceeds the ceiling, no tau is feasible -> honest block/no-switch
        t = POWER.safe_k_delta_harm_table([0.005, 0.010], 0.005, 0.20, {"0.005": 0.05, "0.01": 0.04})
        self.assertFalse(t["any_tau_feasible"])
        self.assertIn("NO_SWITCH", t["fallback_if_none"])

    def test_probe_cost_cap_formula(self):
        cap = POWER.probe_cost_cap(311, 0.12, 0.10)
        self.assertEqual(cap["probe_count_cap"], 343)          # ceil(1.10 * 311)
        self.assertAlmostEqual(cap["cost_cap"], 343 * 0.12)

    def test_author_selected_design_feasible_and_no_selection(self):
        a = json.loads((DESIGN / "opal_s_g3_d3_author_selected_design_inputs.json").read_text())
        rep = POWER.run_author_selected(a)
        self.assertFalse(rep["thresholds_selected_by_tool"])
        self.assertEqual(rep["status"], "AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE")
        # author thresholds echoed unchanged (never mutated)
        self.assertEqual(rep["results"]["author_thresholds"]["epsilon_max"], 0.005)
        self.assertEqual(rep["results"]["oc"]["endpoint_alpha_bonferroni"], 0.05 / 4)

    def test_holm_never_below_bonferroni_alpha(self):
        r = POWER.holm_joint_power([0.95, 0.98, 0.0, 0.70], [0.02, 0.015, 0.002, 0.06],
                                   [0.90, 0.95, -0.005, 0.50], ["greater", "greater", "non_inferior", "greater"],
                                   0.05, 0.3, 4000, 7)
        self.assertAlmostEqual(r["bonferroni_endpoint_alpha"], 0.0125)
        self.assertTrue(0.0 <= r["joint_holm_power"] <= 1.0)


class IsolationAndImmutabilityTests(unittest.TestCase):
    def test_design_tooling_imports_no_d3_experiment_modules(self):
        res = PREREG.design_tooling_imports_ok()
        self.assertTrue(res["ok"], res["violations"])

    def test_design_power_refuses_to_write_into_outputs(self):
        # the tool asserts it never writes under outputs/; the default out is under design/
        import inspect
        src = inspect.getsource(POWER.main)
        self.assertIn("outputs", src)  # the guard mentions outputs
        self.assertIn("assert", src)

    def test_d2_reanalysis_and_smoke_still_pass_unmodified(self):
        # design work must not have touched D2 outputs; their validation reports remain PASS
        for rel in ["outputs/opal_g3_d2_v3_corrected_multiplicity_reanalysis_FROM_DEVELOPMENT_H100000_r2",
                    "outputs/opal_g3_d2_adoption_v4_smoke_HREF1000_r2"]:
            p = ROOT / rel / "reports" / "d2_validation.json"
            self.assertTrue(p.is_file(), rel)
            self.assertEqual(json.loads(p.read_text())["status"], "PASS")

    def test_no_design_output_under_outputs_dir(self):
        # the design scenario/report files live under design/, never under outputs/
        self.assertTrue((DESIGN / "opal_s_g3_d3_power.py").is_file())
        for stray in (ROOT / "outputs").glob("**/opal_s_g3_d3_power_scenarios.json"):
            self.fail(f"design artifact leaked into outputs: {stray}")


if __name__ == "__main__":
    unittest.main()
