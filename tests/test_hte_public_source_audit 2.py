"""Tests for the outcome-blind HTE public-source compatibility audit."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "design" / "hte_exact" / "audit_public_sources.py"
SPEC = importlib.util.spec_from_file_location("hte_source_audit", MODULE_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(AUDIT)


class MetadataOnlyTests(unittest.TestCase):
    def test_hte02_loader_excludes_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            pd.DataFrame({
                "SCREEN_ID": ["S1"],
                "NOTEBOOK_ID": ["N1"],
                "REACTION_ID": ["R1"],
                "Reactant_1_ID": ["A"],
                "Reactant_2_ID": ["B"],
                "catalyst": ["C"],
                "ligand": ["L"],
                "yie_react": ["SECRET_SENTINEL"],
                "Product_Selectivity": ["SECRET_SENTINEL_2"],
            }).to_csv(path, index=False)
            frame, excluded = AUDIT.read_hte02_metadata_only(path)
            self.assertNotIn("yie_react", frame.columns)
            self.assertNotIn("Product_Selectivity", frame.columns)
            self.assertEqual(
                excluded, ["Product_Selectivity", "yie_react"]
            )
            self.assertNotIn("SECRET_SENTINEL", frame.to_csv(index=False))

    def test_outcome_named_allowlist_entry_is_rejected(self):
        self.assertEqual(
            AUDIT._outcome_columns(["SCREEN_ID", "yield", "score_proxy"]),
            ["score_proxy", "yield"],
        )

    def test_exact_family_requirement(self):
        self.assertEqual(AUDIT._minimum_zero_event_n(0.005, 0.05), 104)
        self.assertEqual(AUDIT._minimum_zero_event_n(0.05, 0.05), 59)

    def test_power_counts_families_not_rows(self):
        cfg = {
            "risk_target": 0.05,
            "risk_alpha_primary": 0.005,
            "risk_alpha_sensitivity": 0.05,
        }
        hte01 = {"descriptor_complete_additive_families": 22}
        hte02 = {"n_independent_screen_identifiers_across_classes": 91}
        result = AUDIT.power_report(hte01, hte02, cfg)
        self.assertEqual(result["status"], "DESIGN_NOT_FEASIBLE")
        self.assertTrue(all(
            not row["family_count_feasible"] for row in result["rows"]
        ))


if __name__ == "__main__":
    unittest.main()
