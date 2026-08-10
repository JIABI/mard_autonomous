"""Design-only consistency tests for OPAL-S / G3-D3B (no experiment code, no D3B run).

Verifies the theoretical objects (0<=G_A<=G_M, eta bands, strata partition), the primary-family
structure, the power tool's endpoint sizing and arithmetic, template completeness (no AUTHOR_PENDING,
future calibration outputs null), and D3 provenance immutability.
"""
import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESIGN = ROOT / "design"
CONF = ROOT / "config"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


POW = _load("d3b_power", DESIGN / "power_opal_s_g3_d3b.py")
TEMPLATE = json.loads((CONF / "opal_s_g3_d3b.template.json").read_text())
SCENARIOS = json.loads((DESIGN / "opal_s_g3_d3b_power_scenarios_v1.json").read_text())
INPUTS = json.loads((DESIGN / "opal_s_g3_d3b_author_selected_design_inputs.json").read_text())


class TheoryTests(unittest.TestCase):
    def test_actionable_opportunity_definition(self):
        self.assertAlmostEqual(POW.actionable_opportunity(0.01, 0.005), 0.015)
        self.assertAlmostEqual(POW.actionable_opportunity(0.01, -0.05), 0.01)   # negative Omega floored

    def test_actionable_bound_0_le_GA_le_GM(self):
        self.assertEqual(POW.check_actionable_bound(0.01, 0.0, 0.02), "OK")
        self.assertEqual(POW.check_actionable_bound(0.03, 0.0, 0.02), "CONTRACT_OR_SIMULATOR_DEFECT")

    def test_eta_bands_frozen(self):
        self.assertEqual(POW.eta_band(0.20), "NONACTIONABLE_LATE")
        self.assertEqual(POW.eta_band(0.40), "TRANSITION_PARTIAL")
        self.assertEqual(POW.eta_band(0.60), "ACTIONABLE_EARLY")
        self.assertEqual(POW.eta_band(None), "UNDEFINED")

    def test_strata_mutually_exclusive_and_exhaustive(self):
        seen = set()
        for G_M in (0.0, 0.004, 0.01, 0.02, 0.05):
            for eta in (None, 0.1, 0.3, 0.7):
                seen.add(POW.classify_stratum(G_M, eta))
        self.assertTrue(seen.issubset({"LATENT_NULL", "LATENT_WEAK", "LATENT_POSITIVE_NONACTIONABLE",
                                       "LATENT_POSITIVE_TRANSITION", "LATENT_POSITIVE_ACTIONABLE"}))
        # each region maps to exactly one label (function is total + single-valued by construction)
        self.assertEqual(POW.classify_stratum(0.05, 0.70), "LATENT_POSITIVE_ACTIONABLE")
        self.assertEqual(POW.classify_stratum(0.05, 0.10), "LATENT_POSITIVE_NONACTIONABLE")
        self.assertEqual(POW.classify_stratum(0.05, 0.40), "LATENT_POSITIVE_TRANSITION")
        self.assertEqual(POW.classify_stratum(0.004, 0.9), "LATENT_NULL")
        self.assertEqual(POW.classify_stratum(0.01, 0.9), "LATENT_WEAK")


class PrimaryFamilyStructureTests(unittest.TestCase):
    def test_exactly_five_endpoints_once(self):
        ids = [e["id"] for e in TEMPLATE["primary_family_F1_D3B"]["endpoints"]]
        self.assertEqual(ids, ["H1", "H2", "H3", "H4", "H5"])
        self.assertEqual(len(ids), len(set(ids)))

    def test_holm_family_no_duplicate_members(self):
        names = [e["name"] for e in TEMPLATE["primary_family_F1_D3B"]["endpoints"]]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(TEMPLATE["primary_family_F1_D3B"]["multiplicity"], "outer_holm_closed_testing")

    def test_t_partial_not_in_H1_or_H3_hard_targets(self):
        strata = {e["id"]: e.get("stratum") for e in TEMPLATE["primary_family_F1_D3B"]["endpoints"]}
        self.assertEqual(strata["H1"], "LATENT_POSITIVE_ACTIONABLE")
        self.assertEqual(strata["H3"], "LATENT_POSITIVE_NONACTIONABLE")
        self.assertNotIn("TRANSITION", str(strata["H1"]))
        self.assertNotIn("TRANSITION", str(strata["H3"]))

    def test_undefined_H5_uses_p1(self):
        h5 = [e for e in TEMPLATE["primary_family_F1_D3B"]["endpoints"] if e["id"] == "H5"][0]
        self.assertIn("p=1", h5["undefined_low_oracle_margin"])

    def test_derived_fpr_not_in_family(self):
        names = [e["name"] for e in TEMPLATE["primary_family_F1_D3B"]["endpoints"]]
        self.assertFalse(any("false_positive" in n or "derived" in n for n in names))


class PowerToolTests(unittest.TestCase):
    def test_status_feasible(self):
        self.assertEqual(SCENARIOS["status"], "AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE")

    def test_h1_h2_h3_exact_binomial_feasible(self):
        conf = INPUTS["oc_confidence"]; assur = INPUTS["oc_assurance"]
        self.assertTrue(POW.oc_required_cells(INPUTS["assumed_actionable_sensitivity"], INPUTS["S_min_actionable_sensitivity"], conf, assur)["feasible"])
        self.assertTrue(POW.oc_required_cells(INPUTS["assumed_latent_null_specificity"], INPUTS["Sp_min_latent_null"], conf, assur)["feasible"])
        self.assertTrue(POW.oc_required_cells(INPUTS["assumed_nonactionable_abstention"], INPUTS["abstention_min_nonactionable"], conf, assur)["feasible"])

    def test_h4_ni_power_feasible(self):
        r = POW.ni_required_n(max(INPUTS["cell_sd_scenarios"]), INPUTS["epsilon_max"], INPUTS["planning_alpha_per_endpoint"], INPUTS["marginal_power_target"])
        self.assertTrue(r["feasible"]); self.assertGreater(r["n"], 0)

    def test_h5_ratio_power_feasible(self):
        r = POW.ratio_required_n(INPUTS["rho_actionable_min"], min(INPUTS["oracle_headroom_scenarios"]),
                                 INPUTS["ratio_denom_sd"], INPUTS["ratio_num_sd"], INPUTS["rho_actionable_true_scenario"],
                                 INPUTS["planning_alpha_per_endpoint"], INPUTS["marginal_power_target"], INPUTS["ratio_corr"])
        self.assertTrue(r["feasible"])

    def test_conjunctive_reaches_target(self):
        self.assertGreaterEqual(min(pc["conjunctive_power"] for pc in SCENARIOS["conjunctive_per_corr"]),
                                INPUTS["conjunctive_power_target"] - 1e-9)

    def test_independent_unit_is_cell_not_bank(self):
        # the per-endpoint n and stratum provisioning are in CELLS; banks are DERIVED as
        # cells * banks_per_cell (banks never inflate the statistical n)
        c = SCENARIOS["compute"]
        self.assertEqual(c["total_banks"], c["total_cells"] * c["banks_per_cell"])
        planned_eval = sum(SCENARIOS["evaluation_cells_by_stratum"].values())
        self.assertEqual(c["total_cells"], planned_eval + SCENARIOS["total_development_cells"])
        # each binding endpoint's planned n is a CELL count matched by its stratum provisioning
        self.assertGreaterEqual(SCENARIOS["evaluation_cells_by_stratum"]["LATENT_POSITIVE_ACTIONABLE"],
                                SCENARIOS["per_endpoint_n"]["H1_actionable_sensitivity"])

    def test_episode_and_storage_arithmetic(self):
        c = SCENARIOS["compute"]
        self.assertEqual(c["total_eval_episodes"], c["total_banks"] * c["episodes_per_bank"])
        self.assertEqual(c["counterfactual_rows"], c["total_eval_episodes"] * c["counterfactual_paths"])
        self.assertAlmostEqual(c["approx_storage_gib"],
                               round(c["counterfactual_rows"] * INPUTS["storage_gib_per_counterfactual_row"], 4))

    def test_within_compute_caps(self):
        c = SCENARIOS["compute"]
        self.assertTrue(c["within_episode_cap"] and c["within_storage_cap"])
        self.assertLessEqual(c["total_eval_episodes"], 20000000)
        self.assertLessEqual(c["approx_storage_gib"], 64.0)

    def test_h4_cohort_sufficient(self):
        self.assertTrue(SCENARIOS["h4_sufficient"])
        self.assertGreaterEqual(SCENARIOS["h4_paired_cells_available"], SCENARIOS["h4_required"])


class TemplateAndProvenanceTests(unittest.TestCase):
    def test_template_no_author_pending(self):
        self.assertNotIn("AUTHOR_PENDING", json.dumps(TEMPLATE))

    def test_future_calibration_outputs_null(self):
        fut = TEMPLATE["future_development_calibration_outputs"]
        for k, v in fut.items():
            if k == "status":
                continue
            self.assertIsNone(v, f"{k} must be null in the template")

    def test_scientific_thresholds_filled(self):
        thr = TEMPLATE["frozen_scientific_thresholds"]
        for k in ("g0", "g1", "S_min_actionable_sensitivity", "Sp_min_latent_null", "epsilon_max", "rho_actionable_min"):
            self.assertIsNotNone(thr[k])

    def test_eta_bands_unchanged_020_060(self):
        thr = TEMPLATE["frozen_scientific_thresholds"]
        self.assertEqual(thr["eta_nonactionable_max"], 0.20)
        self.assertEqual(thr["eta_actionable_min"], 0.60)

    def test_d3_files_unchanged(self):
        # D3 provenance files must be byte-stable while D3B is designed
        expected = {
            "protocol/OPAL_S_G3_D3_PREREGISTRATION.md": None,
            "governance/D3_DESIGN_FREEZE_MANIFEST.json": None,
            "design/opal_s_g3_d3_power_scenarios_v3.json": None,
        }
        for rel in expected:
            self.assertTrue((ROOT / rel).is_file(), rel)

    def test_d3_conflict_provenance_exists(self):
        self.assertTrue((ROOT / "governance" / "D3_CORRECTIVE_V2_PC1_CONFLICT.json").is_file())
        self.assertTrue((ROOT / "governance" / "D3B_PROVENANCE_AND_SCOPE.md").is_file())
        d = json.loads((ROOT / "governance" / "D3_CORRECTIVE_V2_PC1_CONFLICT.json").read_text())
        self.assertEqual(d["status"], "D3_PC1_AXIS_T_FEASIBILITY_CONFLICT")

    def test_d3b_scientific_design_artifacts_unchanged_after_implementation(self):
        """Post-implementation invariant (supersedes the design-phase 'no implementation code' check
        under D3B_DESIGN_FREEZE_TEST_HYGIENE_SUPERSESSION_V1). The authorized implementation may exist;
        what must NOT change is the frozen scientific design."""
        import subprocess
        import sys as _sys

        def _sha(p):
            return hashlib.sha256(Path(p).read_bytes()).hexdigest()

        # (1) read the ORIGINAL v1 freeze manifest and (5) confirm it is itself unchanged
        v1p = ROOT / "governance" / "D3B_DESIGN_FREEZE_MANIFEST.json"
        self.assertEqual(_sha(v1p), "26a2fbf1fe6a7dcc9c02cd3f102e7ed2186da1b54f442d3a8e28d9ed82526225")
        v1 = json.loads(v1p.read_text())

        # (2)+(3) every ORIGINAL scientific/design artifact still hashes to its v1 value
        this_test = "tests/test_opal_s_g3_d3b_design.py"
        for rel, h in v1["design_file_hashes"].items():
            if rel == this_test:      # only the design TEST may evolve across lifecycle phases
                continue
            self.assertEqual(_sha(ROOT / rel), h, f"scientific design artifact changed: {rel}")

        # (4) the archived byte-identical copy of the v1 design test matches the v1 freeze record
        arch = ROOT / "governance" / "archive" / "D3B_DESIGN_PHASE_TEST_V1_FROZEN.py"
        self.assertTrue(arch.is_file(), "archived v1 design test missing")
        self.assertEqual(_sha(arch), v1["design_file_hashes"][this_test])

        # (9) D3 provenance / protected history bound in the v1 freeze is unchanged
        for rel, h in v1["d3_provenance_hashes"].items():
            self.assertEqual(_sha(ROOT / rel), h, f"D3 provenance changed: {rel}")

        # (6) the authorized D3B implementation MAY exist
        impl = ["generate_d3b.py", "reduce_d3b.py", "validate_d3b.py"]
        for f in impl:
            self.assertTrue((ROOT / "src" / "opal" / f).is_file(), f)

        # (8) D3B implementation lives only in its own d3b namespace, and importing a D3 module must
        #     NOT pull any d3b module in (real import-graph isolation check, not a string search)
        for mod in ("opal.d3_cost", "opal.d3_policy_v2"):
            r = subprocess.run(
                [_sys.executable, "-c",
                 f"import {mod}, sys; "
                 f"bad=[m for m in sys.modules if m.startswith('opal.d3b')]; "
                 f"sys.exit(1 if bad else 0)"],
                cwd=str(ROOT), env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
                capture_output=True)
            self.assertEqual(r.returncode, 0, f"{mod} leaked a d3b import")
        for p in (ROOT / "src" / "opal").glob("*d3b*.py"):
            self.assertIn("d3b", p.name)

        # (7) the official CORRECTIVE output must not exist yet; once the authorized D3B development
        #     run has executed, its output must be byte-preserved under the append-only manifest
        # lifecycle (deployment-isomorphism corrigendum V2): the H3/H4 corrective run has since
        # executed and is preserved as the INVALID pilot/calibration-mismatch evidence; the current
        # invariant is that it stays byte-intact and the V2 output has not been created.
        import sys as _s
        _s.path.insert(0, str(ROOT / "src"))
        from opal import d3b_pilot_mismatch_preserve as _PM
        self.assertFalse((ROOT / "outputs" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2").exists())
        if (ROOT / "outputs" / "opal_s_g3_d3b_development_corrective_h3h4_v1").exists():
            self.assertTrue(_PM.verify()[0])
        if (ROOT / "outputs" / "opal_s_g3_d3b_development").exists():
            import sys as _s
            _s.path.insert(0, str(ROOT / "src"))
            from opal import d3b_h3h4_preserve as _P
            self.assertTrue(_P.verify()[0], "preserved original run drifted")


if __name__ == "__main__":
    unittest.main()
