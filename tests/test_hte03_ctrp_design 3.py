"""Behavior tests for the frozen outcome-blind HTE03 CTRP design."""
from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "design" / "hte_exact" / "build_ctrp_design.py"
SPEC = importlib.util.spec_from_file_location("hte03_ctrp_design", MODULE_PATH)
DESIGN = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(DESIGN)


class HTE03CTRPDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = DESIGN.load_config()
        cls.state = DESIGN.preflight(cls.cfg)
        cls.data = DESIGN.read_design_metadata(cls.cfg, cls.state)
        cls.panel, cls.families = DESIGN.select_panel(cls.cfg, cls.data)

    def test_source_and_metadata_audit_are_bound_and_outcome_blind(self):
        self.assertFalse(
            self.state["source_snapshot"]["outcome_values_accessed"]
        )
        self.assertFalse(
            self.state["metadata_audit"]["outcome_values_accessed"]
        )
        self.assertTrue(self.state["metadata_audit"]["source_hashes_bound"])

    def test_design_projection_excludes_every_prohibited_outcome(self):
        prohibited = set(
            self.cfg["outcome_columns_prohibited_during_design"]
        )
        for frame in self.data.values():
            self.assertFalse(set(frame.columns) & prohibited)

    def test_outcome_blind_panel_is_exactly_reconstructable(self):
        observed = {
            row["axis"]: (row["master_cpd_id"], row["cpd_name"])
            for row in self.panel
        }
        self.assertEqual(observed, {
            "MICROTUBULE": ("26956", "paclitaxel"),
            "TOPOISOMERASE": ("36599", "doxorubicin"),
            "PROTEASOME": ("411737", "bortezomib"),
            "HDAC": ("56554", "vorinostat"),
        })
        self.assertTrue(all(
            row["selection_used_outcome_values"] is False
            for row in self.panel
        ))

    def test_panel_joint_support_and_partitions_are_exact(self):
        counts = self.families["partition"].value_counts().to_dict()
        self.assertEqual(len(self.families), 629)
        self.assertEqual(counts, {
            "LOCKED_EVALUATION": 259,
            "CALIBRATION": 244,
            "DEVELOPMENT": 126,
        })
        self.assertEqual(
            len(set(self.families[self.cfg["family"]["key"]])),
            len(self.families),
        )

    def test_panel_selection_is_metadata_row_order_invariant(self):
        shuffled = {
            key: frame.sample(
                frac=1.0, random_state=index + 7
            ).reset_index(drop=True)
            for index, (key, frame) in enumerate(self.data.items())
        }
        second, families = DESIGN.select_panel(self.cfg, shuffled)
        self.assertEqual(
            [row["master_cpd_id"] for row in self.panel],
            [row["master_cpd_id"] for row in second],
        )
        self.assertEqual(
            set(self.families[self.cfg["family"]["key"]]),
            set(families[self.cfg["family"]["key"]]),
        )

    def test_observables_are_predecision_and_non_outcome(self):
        registry, rows = DESIGN.build_family_observables(
            self.cfg, self.data, self.families
        )
        self.assertEqual(len(rows), 629)
        self.assertTrue(all(
            row["available_before_decision"] is True
            and row["outcome_derived"] is False
            for row in registry
        ))
        rendered = json.dumps(rows)
        for forbidden in self.cfg[
            "outcome_columns_prohibited_during_design"
        ]:
            self.assertNotIn(forbidden, rendered)

    def test_exact_cp_family_requirement_and_risk_rule(self):
        self.assertEqual(
            DESIGN.max_qualifying_events(104, 0.005, 0.05), 0
        )
        self.assertLessEqual(DESIGN.cp_upper(0, 104, 0.005), 0.05)
        self.assertGreater(DESIGN.cp_upper(1, 104, 0.005), 0.05)

    def test_power_tables_use_partition_families_not_curve_rows(self):
        counts = self.families["partition"].value_counts()
        power = DESIGN.power_tables(self.cfg, counts)
        self.assertTrue(power["null_prevalence"])
        self.assertTrue(power["risk_oc"])
        self.assertTrue(power["value_power"])
        self.assertTrue(power["value_mde"])
        self.assertTrue(all(
            row["locked_families"] == 259
            for row in power["value_mde"]
        ))

    def test_built_report_is_outcome_blind_and_not_hte04_authority(self):
        summary = json.loads(
            (DESIGN.REPORT / "01_design_summary.json").read_text()
        )
        attestation = json.loads(
            (
                DESIGN.REPORT
                / "11_outcome_blindness_attestation.json"
            ).read_text()
        )
        self.assertEqual(
            summary["status"],
            "HTE03_CTRP_OUTCOME_BLIND_DESIGN_FEASIBLE",
        )
        self.assertFalse(summary["formal_hte04_evaluation_permitted"])
        self.assertFalse(summary["outcome_values_accessed"])
        self.assertFalse(attestation["outcome_values_accessed"])
        self.assertFalse(attestation["locked_evaluation_accessed"])

    def test_design_freeze_is_current(self):
        result = DESIGN.freeze_check()
        self.assertTrue(result["freeze_current"], result["drift"])
        self.assertFalse(result["hte04_locked_evaluation_permitted"])

    def test_protected_history_is_unchanged(self):
        self.assertTrue(DESIGN.protected_history_unchanged())


if __name__ == "__main__":
    unittest.main()

