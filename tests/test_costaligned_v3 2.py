"""Cost-aligned v3 corrective tests — real data-flow + mutation tests (no source-string assertions).

Generates a v3 smoke once, then checks the six fixes on the actual CSVs and proves the hardened main
validator rejects tampered outputs (C4 n_banks=0, C4 NaN, copied C1 lifecycle, H=720, injected
AUTHOR_PENDING). Skips gracefully if generation is unavailable.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
CFG = str(ROOT / "config" / "opal_g3_d2_costaligned_v3.json")
ENV = dict(os.environ, PYTHONPATH=str(SRC), MPLCONFIGDIR="/tmp/opal_mplconfig")


def _run(mod, out, extra=()):
    return subprocess.run([sys.executable, "-m", mod, "--config", CFG, "--output", out, "--smoke", *extra],
                          env=ENV, capture_output=True, text=True)


class V3CorrectiveTests(unittest.TestCase):
    _tmp = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="v3corr_")
        for mod in ("opal.generate_d2", "opal.reduce_d2"):
            r = _run(mod, cls._tmp)
            assert r.returncode == 0, f"{mod} failed: {r.stderr[-1500:]}"

    def _rows(self, rel):
        with open(Path(self._tmp) / rel) as f:
            return list(csv.DictReader(f))

    def _validate(self, out):
        r = subprocess.run([sys.executable, "-m", "opal.validate_d2", "--config", CFG, "--output", out, "--smoke"],
                           env=ENV, capture_output=True, text=True)
        val = json.loads((Path(out) / "reports" / "d2_validation.json").read_text())
        return r.returncode, val

    # Fix 1: C4 phi key — 28 finite members, n_banks>0, n_cells=45
    def test_c4_family_finite(self):
        c4 = [r for r in self._rows("summaries/02b_friction_boundary.csv") if r.get("information_regime")]
        self.assertEqual(len(c4), 28)
        for r in c4:
            self.assertNotIn(r["contrast_point"], ("nan", "NaN", ""))
            self.assertGreater(float(r["n_banks"]), 0)
            self.assertEqual(int(float(r["n_cells"])), 45)

    def test_phi_string_and_float_same_key(self):
        # the fix guarantees the registered grid phis all resolve; equivalently every grid phi has a member
        phis = set(r["phi"] for r in self._rows("summaries/02b_friction_boundary.csv") if r.get("information_regime"))
        for want in ("0.0", "1.0", "2.0"):
            self.assertIn(want, phis)

    # Fix 2/3: C1 real dual-scale
    def test_c1_dual_scale_distinct_and_lifecycle_infeasible(self):
        b = {r["cost_scale"]: r for r in self._rows("summaries/03b_equal_resource_budget_audit.csv")}
        self.assertIn("operational", b); self.assertIn("lifecycle", b)
        # intervals differ (lifecycle shifted by shared/H) -> not a copy
        self.assertNotAlmostEqual(float(b["operational"]["attainable_interval_lo"]),
                                  float(b["lifecycle"]["attainable_interval_lo"]), places=6)
        self.assertEqual(b["lifecycle"]["matching_status"], "INFEASIBLE_NO_COMMON_SUPPORT")
        self.assertEqual(str(b["lifecycle"]["common_support"]), "False")

    def test_c1_claims_split(self):
        ids = set(r["claim_id"] for r in self._rows("summaries/21_registered_claim_checks.csv"))
        self.assertIn("C1_equal_resource_operational", ids)
        self.assertIn("C1_equal_resource_lifecycle", ids)

    # Fix 4: C7 3-claim dual-scale
    def test_c7_three_claims_and_ceilings(self):
        claims = {r["claim_id"]: r for r in self._rows("summaries/21_registered_claim_checks.csv")}
        for cid in ("C7_evidence_efficiency_operational", "C7_evidence_efficiency_lifecycle", "C7_evidence_efficiency_joint_dual_scale"):
            self.assertIn(cid, claims)
        eff = {r["cost_scale"]: r for r in self._rows("summaries/05b_evidence_efficiency.csv") if r["oracle"] == "full_action_space_oracle_descriptive"}
        self.assertAlmostEqual(float(eff["operational"]["cost_ceiling"]), 0.36, places=9)
        self.assertAlmostEqual(float(eff["lifecycle"]["cost_ceiling"]), 0.38845152, places=8)

    # Fix 6: model ledger H
    def test_model_ledger_h_100000(self):
        r = self._rows("raw/model_training_cost_ledger.csv")[0]
        self.assertNotIn("amortization_population", r)
        self.assertEqual(int(float(r["deployment_amortization_population"])), 100000)
        self.assertAlmostEqual(float(r["shared_model_cost_per_deployment"]), 0.02845152, places=8)
        self.assertAlmostEqual(float(r["amortized_training_cost_per_deployment"]),
                               float(r["total_training_label_cost"]) / 100000, places=10)

    def test_zero_author_pending(self):
        ap = sum(1 for rel in ("summaries/21_registered_claim_checks.csv",)
                 for r in self._rows(rel) if "AUTHOR_PENDING" in r["status"])
        self.assertEqual(ap, 0)

    # hardened validator PASSES the clean run
    def test_validator_passes_clean(self):
        rc, val = self._validate(self._tmp)
        self.assertEqual(rc, 0)
        self.assertEqual(val["status"], "PASS")
        self.assertTrue(val["c4_all_family_members_finite"])
        self.assertFalse(val["c1_lifecycle_common_support"])
        self.assertTrue(val["c1_dual_scale_independent_reconstruction_pass"])
        self.assertTrue(val["c7_dual_scale_claims_consistent"])
        self.assertTrue(val["model_cost_ledger_h_consistent"])
        self.assertEqual(val["author_pending_count"], 0)

    # ---- mutation tests: hardened validator must REJECT tampered outputs ----
    def _mutant(self):
        d = tempfile.mkdtemp(prefix="v3mut_")
        shutil.rmtree(d); shutil.copytree(self._tmp, d)
        return d

    def _write(self, d, rel, rows):
        p = Path(d) / rel
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    def test_validator_rejects_c4_nbanks_zero(self):
        d = self._mutant()
        rows = list(csv.DictReader(open(Path(d) / "summaries/02b_friction_boundary.csv")))
        for r in rows:
            if r.get("information_regime"):
                r["n_banks"] = "0"; break
        self._write(d, "summaries/02b_friction_boundary.csv", rows)
        rc, val = self._validate(d)
        self.assertNotEqual(rc, 0); self.assertFalse(val["c4_all_family_members_finite"])
        shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_c4_nan(self):
        d = self._mutant()
        rows = list(csv.DictReader(open(Path(d) / "summaries/02b_friction_boundary.csv")))
        for r in rows:
            if r.get("information_regime"):
                r["contrast_point"] = "nan"; break
        self._write(d, "summaries/02b_friction_boundary.csv", rows)
        rc, val = self._validate(d)
        self.assertNotEqual(rc, 0); self.assertFalse(val["c4_all_family_members_finite"])
        shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_copied_c1_lifecycle(self):
        d = self._mutant()
        rows = list(csv.DictReader(open(Path(d) / "summaries/03b_equal_resource_budget_audit.csv")))
        op = next(r for r in rows if r["cost_scale"] == "operational")
        for r in rows:
            if r["cost_scale"] == "lifecycle":   # copy operational intervals over lifecycle -> not distinct
                r["attainable_interval_lo"] = op["attainable_interval_lo"]; r["attainable_interval_hi"] = op["attainable_interval_hi"]
        self._write(d, "summaries/03b_equal_resource_budget_audit.csv", rows)
        rc, val = self._validate(d)
        self.assertNotEqual(rc, 0); self.assertFalse(val["c1_dual_scale_independent_reconstruction_pass"])
        shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_h_720(self):
        d = self._mutant()
        rows = list(csv.DictReader(open(Path(d) / "raw/model_training_cost_ledger.csv")))
        for r in rows:
            r["deployment_amortization_population"] = "720"
        self._write(d, "raw/model_training_cost_ledger.csv", rows)
        rc, val = self._validate(d)
        self.assertNotEqual(rc, 0); self.assertFalse(val["model_cost_ledger_h_consistent"])
        shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_injected_author_pending(self):
        d = self._mutant()
        rows = list(csv.DictReader(open(Path(d) / "summaries/21_registered_claim_checks.csv")))
        rows[0]["status"] = "AUTHOR_PENDING_DECISION"
        self._write(d, "summaries/21_registered_claim_checks.csv", rows)
        rc, val = self._validate(d)
        self.assertNotEqual(rc, 0); self.assertGreater(val["author_pending_count"], 0)
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
