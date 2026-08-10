"""Behavior and data-flow tests for the independent measured-HTE layer."""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opal.hte_exact import audit as A  # noqa: E402
from opal.hte_exact import adapter as D  # noqa: E402
from opal.hte_exact import common as C  # noqa: E402
from opal.hte_exact import engine as E  # noqa: E402
from opal.hte_exact import fixture as F  # noqa: E402
from opal.hte_exact import validate as V  # noqa: E402

SMOKE_CONFIG = ROOT / "config" / "opal_hte_exact_smoke_v1.json"


class TemporaryHTE(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="opal_hte_test_"))
        self.canonical = self.tmp / "canonical"
        self.output = self.tmp / "analysis"
        F.generate(self.canonical, seed=101)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)


class CompatibilityAuditTests(TemporaryHTE):
    def test_complete_fixture_passes(self):
        result = A.audit(SMOKE_CONFIG, self.canonical)
        self.assertEqual(result["status"], "HTE_COMPATIBILITY_AUDIT_PASS")
        self.assertFalse(result["formal_evidence_eligible"])

    def test_missing_action_fails_positivity(self):
        rows = C.read_csv(self.canonical / C.OUTCOME_FILE)
        victim = C.unit_key(rows[0])
        rows = [
            r for r in rows
            if not (C.unit_key(r) == victim and r["action_id"] == "K2")
        ]
        C.write_csv(self.canonical / C.OUTCOME_FILE, rows)
        manifest = C.read_json(self.canonical / C.SOURCE_MANIFEST)
        manifest["canonical_files"][C.OUTCOME_FILE] = C.sha256_file(
            self.canonical / C.OUTCOME_FILE
        )
        C.write_json(self.canonical / C.SOURCE_MANIFEST, manifest)
        result = A.audit(SMOKE_CONFIG, self.canonical)
        self.assertIn("20_complete_action_coverage_every_unit", result["failed"])

    def test_family_split_leakage_fails(self):
        rows = C.read_csv(self.canonical / C.OUTCOME_FILE)
        family = rows[0]["family_id"]
        rows[0]["partition"] = "CALIBRATION"
        C.write_csv(self.canonical / C.OUTCOME_FILE, rows)
        manifest = C.read_json(self.canonical / C.SOURCE_MANIFEST)
        manifest["canonical_files"][C.OUTCOME_FILE] = C.sha256_file(
            self.canonical / C.OUTCOME_FILE
        )
        C.write_json(self.canonical / C.SOURCE_MANIFEST, manifest)
        result = A.audit(SMOKE_CONFIG, self.canonical)
        self.assertIn("13_family_level_partitions_disjoint", result["failed"])

    def test_post_decision_feature_fails(self):
        rows = C.read_csv(self.canonical / C.OBSERVABLE_FILE)
        rows[0]["available_before_decision"] = "false"
        rows[0]["source_stage"] = "LOCKED_OUTCOME"
        C.write_csv(self.canonical / C.OBSERVABLE_FILE, rows)
        manifest = C.read_json(self.canonical / C.SOURCE_MANIFEST)
        manifest["canonical_files"][C.OBSERVABLE_FILE] = C.sha256_file(
            self.canonical / C.OBSERVABLE_FILE
        )
        C.write_json(self.canonical / C.SOURCE_MANIFEST, manifest)
        result = A.audit(SMOKE_CONFIG, self.canonical)
        self.assertIn("23_observables_are_decision_time_only", result["failed"])
        self.assertIn("24_no_locked_outcome_stage_in_observables", result["failed"])

    def test_synthetic_source_cannot_be_relabelled_formal(self):
        cfg = C.read_json(SMOKE_CONFIG)
        cfg.update({
            "run_role": C.EVIDENCE_ROLE,
            "protocol_status": "FROZEN_DATASET_SPECIFIC",
            "external_evaluation_authorized": True,
            "synthetic_fixture": False,
        })
        config = self.tmp / "bad_formal.json"
        C.write_json(config, cfg)
        result = A.audit(config, self.canonical)
        self.assertIn("05_measured_physical_outcomes", result["failed"])
        self.assertFalse(result["formal_evidence_eligible"])


class FullFactorialAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="opal_hte_adapter_"))
        self.raw = self.tmp / "raw.csv"
        self.mapping = self.tmp / "mapping.json"
        rows = []
        for f_index, additive in enumerate(("A0", "A1", "A2")):
            for ligand, base, value in (
                ("L0", "B0", 0.40), ("L1", "B0", 0.62), ("L1", "B1", 0.78)
            ):
                rows.append({
                    "additive": additive, "substrate": f"S{f_index}",
                    "ligand": ligand, "base": base,
                    "descriptor": 0.1 + f_index,
                    "yield": value + 0.01 * f_index,
                })
        C.write_csv(self.raw, rows)
        family_partition = {
            f"family:additive=A0": "DEVELOPMENT",
            f"family:additive=A1": "CALIBRATION",
            f"family:additive=A2": "LOCKED_EVALUATION",
        }
        self.spec = {
            "schema": "OPAL_HTE_FULL_FACTORIAL_MAPPING_V1",
            "status": "FROZEN_BEFORE_LOCKED_OUTCOME_ACCESS",
            "source_id": "TEST_PHYSICAL_HTE", "source_url": "https://example.org",
            "source_version": "test-v1", "license_status": "PASS",
            "dataset_id": "TEST_HTE", "family_columns": ["additive"],
            "unit_columns": ["additive", "substrate"],
            "condition_columns": ["ligand", "base"],
            "outcome_column": "yield", "outcome_bounds": [0, 1],
            "registered_actions": ["K0", "K1", "K2"],
            "action_bundle_sizes": {"K0": 1, "K1": 2, "K2": 3},
            "bundle_selection_method": "GREEDY_MAX_MEAN_BEST_MEASURED_YIELD_DEVELOPMENT_ONLY",
            "bundle_selection_algorithm_frozen_before_any_outcome_access": True,
            "action_bundles": {
                "K0": ["ligand=L0|base=B0"],
                "K1": ["ligand=L0|base=B0", "ligand=L1|base=B0"],
                "K2": [
                    "ligand=L0|base=B0", "ligand=L1|base=B0",
                    "ligand=L1|base=B1",
                ],
            },
            "action_costs": {"K0": 0.01, "K1": 0.02, "K2": 0.03},
            "family_partition": family_partition,
            "numeric_feature_columns": ["descriptor"],
            "categorical_feature_levels": {
                "substrate": ["S0", "S1", "S2"]
            },
            "replicate_aggregation": "NO_REPLICATES_ONE_MEASUREMENT_PER_UNIT_ACTION",
            "mapping_frozen_before_locked_outcome_access": True,
            "bundle_selected_from_development_families_only": True,
            "physical_design_contract": {
                "static_potential_outcomes_supported": True,
                "carryover_or_order_effect_status": "ABSENT_BY_PARALLEL_DESIGN",
                "interference_status": "ABSENT_BY_PHYSICAL_ISOLATION",
            },
        }
        C.write_json(self.mapping, self.spec)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_adapter_builds_measured_nested_capacity_actions(self):
        canonical = self.tmp / "canonical"
        result = D.canonicalize(self.raw, self.mapping, canonical)
        self.assertEqual(result["n_units"], 3)
        rows = C.read_csv(canonical / C.OUTCOME_FILE)
        by = {(r["unit_id"], r["action_id"]): float(r["outcome"]) for r in rows}
        unit = "unit:additive=A0__substrate=S0"
        self.assertAlmostEqual(by[(unit, "K0")], 0.40)
        self.assertAlmostEqual(by[(unit, "K1")], 0.62)
        self.assertAlmostEqual(by[(unit, "K2")], 0.78)
        audit = A.audit(SMOKE_CONFIG, canonical)
        self.assertEqual(audit["status"], "HTE_COMPATIBILITY_AUDIT_PASS")

    def test_adapter_rejects_non_nested_bundles(self):
        bad = copy.deepcopy(self.spec)
        bad["action_bundles"]["K1"] = ["ligand=L1|base=B0"]
        C.write_json(self.mapping, bad)
        with self.assertRaises(C.HTEContractError):
            D.canonicalize(self.raw, self.mapping, self.tmp / "canonical")

    def test_adapter_rejects_missing_measured_condition(self):
        rows = C.read_csv(self.raw)
        rows = [
            r for r in rows
            if not (r["additive"] == "A2" and r["ligand"] == "L1" and r["base"] == "B1")
        ]
        C.write_csv(self.raw, rows)
        with self.assertRaises(C.HTEContractError):
            D.canonicalize(self.raw, self.mapping, self.tmp / "canonical")

    def test_bundle_selection_ignores_locked_evaluation_outcomes(self):
        design = copy.deepcopy(self.spec)
        design["status"] = "FROZEN_BUNDLE_SELECTION_ALGORITHM_BEFORE_OUTCOME_ACCESS"
        design.pop("action_bundles")
        design.pop("mapping_frozen_before_locked_outcome_access")
        design.pop("bundle_selected_from_development_families_only")
        design_path = self.tmp / "bundle_design.json"
        C.write_json(design_path, design)
        first_path = self.tmp / "mapping_first.json"
        first = D.freeze_development_action_bundles(
            self.raw, design_path, first_path
        )
        rows = C.read_csv(self.raw)
        for row in rows:
            if row["additive"] == "A2":
                row["yield"] = 1.0 - float(row["yield"])
        C.write_csv(self.raw, rows)
        second_path = self.tmp / "mapping_second.json"
        second = D.freeze_development_action_bundles(
            self.raw, design_path, second_path
        )
        self.assertEqual(first["action_bundles"], second["action_bundles"])
        self.assertFalse(first["locked_evaluation_outcomes_used"])
        self.assertFalse(second["locked_evaluation_outcomes_used"])


class InformationSeparationTests(TemporaryHTE):
    def _fit(self):
        outcomes, observables, _ = C.load_canonical(self.canonical)
        dev_o = [r for r in outcomes if r["partition"] == "DEVELOPMENT"]
        dev_x = [r for r in observables if r["partition"] == "DEVELOPMENT"]
        policy = C.fit_ridge_value_policy(
            dev_o, dev_x, ["K0", "K1", "K2"], "higher_is_better",
            alpha=0.01, tau=0.05,
        )
        return policy, outcomes, observables

    def test_fit_rejects_calibration_outcome(self):
        _, outcomes, observables = self._fit()
        mixed = [r for r in outcomes if r["partition"] == "DEVELOPMENT"]
        mixed.append(next(r for r in outcomes if r["partition"] == "CALIBRATION"))
        dev_x = [r for r in observables if r["partition"] == "DEVELOPMENT"]
        with self.assertRaises(C.HTEContractError):
            C.fit_ridge_value_policy(
                mixed, dev_x, ["K0", "K1", "K2"], "higher_is_better",
                alpha=0.01, tau=0.05,
            )

    def test_locked_outcome_mutation_cannot_change_assignment(self):
        policy, outcomes, observables = self._fit()
        locked_x = [r for r in observables if r["partition"] == "LOCKED_EVALUATION"]
        before = C.assign_policy(policy, locked_x)
        # The assignment API receives no outcome table. Arbitrarily mutating
        # locked outcomes therefore cannot alter an action.
        for row in outcomes:
            if row["partition"] == "LOCKED_EVALUATION":
                row["outcome"] = 1.0 - float(row["outcome"])
        after = C.assign_policy(policy, locked_x)
        self.assertEqual(
            [r["selected_action"] for r in before],
            [r["selected_action"] for r in after],
        )

    def test_assignment_hash_changes_when_decision_feature_changes(self):
        policy, _, observables = self._fit()
        locked_x = [copy.deepcopy(r) for r in observables if r["partition"] == "LOCKED_EVALUATION"]
        first = C.assign_policy(policy, locked_x)
        locked_x[0]["feature_value"] = float(locked_x[0]["feature_value"]) + 0.2
        second = C.assign_policy(policy, locked_x)
        key = C.unit_key(locked_x[0])
        a = {C.unit_key(r): r for r in first}
        b = {C.unit_key(r): r for r in second}
        self.assertNotEqual(a[key]["decision_input_sha256"], b[key]["decision_input_sha256"])


class ExactEvaluationTests(TemporaryHTE):
    def test_evaluator_rejects_missing_assignment(self):
        E.run(SMOKE_CONFIG, self.canonical, self.output)
        outcomes = [
            r for r in C.read_csv(self.canonical / C.OUTCOME_FILE)
            if r["partition"] == "LOCKED_EVALUATION"
        ]
        assignments = C.read_csv(self.output / "raw" / C.ASSIGNMENT_FILE)[:-1]
        policy = C.RidgeValuePolicy.from_dict(
            C.read_json(self.output / "raw" / "frozen_policy_bundle.json")
        )
        with self.assertRaises(C.HTEContractError):
            C.evaluate_assignments(
                outcomes, assignments, ["K0", "K1", "K2"],
                policy.fixed_action, "higher_is_better", 0.02, 0.10, 0.005,
            )

    def test_fixed_action_is_selected_on_development_only(self):
        outcomes, _, _ = C.load_canonical(self.canonical)
        dev = [r for r in outcomes if r["partition"] == "DEVELOPMENT"]
        fixed, means = C.select_fixed_action(
            dev, ["K0", "K1", "K2"], "higher_is_better"
        )
        self.assertEqual(fixed, max(means, key=means.get))
        self.assertEqual(fixed, "K1")

    def test_active_and_fallback_branches_are_exercised(self):
        E.run(SMOKE_CONFIG, self.canonical, self.output)
        rows = C.read_csv(self.output / "raw" / "exact_measured_unit_evaluation.csv")
        self.assertTrue(any(C.as_bool(r["active"]) for r in rows))
        self.assertTrue(any(C.as_bool(r["fallback"]) for r in rows))
        self.assertTrue(all(C.as_bool(r["exact_counterfactual_lookup"]) for r in rows))

    def test_recovered_fraction_is_guarded_for_null(self):
        E.run(SMOKE_CONFIG, self.canonical, self.output)
        summary = {
            r["truth_stratum"]: r for r in C.read_csv(
                self.output / "summary" / "exact_measured_policy_summary.csv"
            )
        }
        # NULL headroom can be slightly positive but is still mathematically
        # valid; an actually non-positive denominator must never be divided.
        toy = C.summarize_unit_evaluation([
            {
                "truth_stratum": "NULL", "active": False, "fallback": True,
                "delta_vs_fixed": 0.0, "oracle_headroom": 0.0,
            }
        ])
        null = next(r for r in toy if r["truth_stratum"] == "NULL")
        self.assertIsNone(null["recovered_fraction"])
        self.assertEqual(
            null["recovered_fraction_status"],
            "NOT_DEFINED_NONPOSITIVE_HEADROOM",
        )
        self.assertIn("POSITIVE", summary)


class EndToEndValidationTests(TemporaryHTE):
    def test_smoke_passes_independent_validator(self):
        E.run(SMOKE_CONFIG, self.canonical, self.output)
        result = V.validate(SMOKE_CONFIG, self.canonical, self.output)
        self.assertEqual(result["status"], "HTE_EXACT_VALIDATION_PASS")
        self.assertEqual(result["n_failed"], 0)

    def test_validator_detects_tampered_executed_value(self):
        E.run(SMOKE_CONFIG, self.canonical, self.output)
        path = self.output / "raw" / "exact_measured_unit_evaluation.csv"
        rows = C.read_csv(path)
        rows[0]["delta_vs_fixed"] = float(rows[0]["delta_vs_fixed"]) + 0.2
        C.write_csv(path, rows)
        result = V.validate(SMOKE_CONFIG, self.canonical, self.output)
        self.assertIn("17_exact_numeric_values_recompute", result["failed"])

    def test_protected_history_is_unchanged(self):
        self.assertTrue(E.protected_unchanged())

    def test_implementation_readiness_hash_is_current(self):
        readiness = C.read_json(E.READINESS)
        tree_hash, n_files = E.implementation_tree_hash()
        self.assertEqual(readiness["implementation_tree_sha256"], tree_hash)
        self.assertEqual(readiness["implementation_files_bound"], n_files)


if __name__ == "__main__":
    unittest.main()
