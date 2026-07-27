"""Adoption-v4 integration tests — real data flow (contract, H scenarios, H*, cross-fitted K selector,
soft experts, probe option value, factorial ablation, unified primary family) + validator mutation
rejection. Generates one adoption smoke; skips gracefully if generation is unavailable.
"""
from __future__ import annotations

import csv
import hashlib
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
CFG = str(ROOT / "config" / "opal_g3_d2_adoption_v4.json")
ENV = dict(os.environ, PYTHONPATH=str(SRC), MPLCONFIGDIR="/tmp/opal_mplconfig")
C_SHARED = 2845.152


class ManifestCorrigendumTests(unittest.TestCase):
    """D2 §9.3: the provenance corrigendum documents the real manifest errors, preserves the
    original manifest, and the validator is corrigendum-AWARE (accepts the documented mismatch,
    rejects an undocumented one)."""

    def _corr(self):
        return json.loads((ROOT / "governance" / "D2_V4_PROVENANCE_CORRIGENDUM_V1.json").read_text())

    def test_corrigendum_documents_real_errors_and_preserves_original(self):
        c = self._corr()
        # original manifest preserved: recorded sha256 matches the file on disk (not overwritten)
        orig = ROOT / c["original_manifest"]["path"]
        self.assertTrue(orig.is_file())
        self.assertEqual(hashlib.sha256(orig.read_bytes()).hexdigest(), c["original_manifest"]["sha256"])
        # documents both real errors
        self.assertEqual(c["erroneous_fields"]["deployment_contract_path"],
                         "governance/DEPLOYMENT_AMORTIZATION_CONTRACT_V1.json")
        self.assertEqual(c["erroneous_fields"]["gate.phase"], "non_evidentiary_smoke")
        self.assertEqual(c["corrected_fields"]["deployment_contract_path"],
                         "governance/DEPLOYMENT_AMORTIZATION_CONTRACT_V2.json")
        self.assertEqual(c["corrected_fields"]["gate.phase"], "development")
        # shared cost identity holds; raw declared unmodified
        self.assertTrue(c["supporting_evidence"]["shared_cost_identity"]["identity_holds"])
        self.assertIn("NOT regenerated", c["raw_unmodified_declaration"])

    def test_validator_is_corrigendum_aware(self):
        from opal.validate_d2 import _manifest_provenance_ok
        man = json.loads((ROOT / self._corr()["original_manifest"]["path"]).read_text())
        dac = json.loads((ROOT / "config" / "opal_g3_d2_adoption_v4_development.json").read_text())["deployment_amortization_contract"]
        # with the corrigendum present -> accepted
        self.assertTrue(_manifest_provenance_ok(man, dac, ROOT))
        # with NO corrigendum (empty project root) -> the documented mismatch is NOT silently accepted
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "governance").mkdir()
            self.assertFalse(_manifest_provenance_ok(man, dac, Path(tmp)))


class ClaimStatusDirectionTests(unittest.TestCase):
    """Multiplicity status semantics (D2 §9.2): a significant FAVOURABLE result is SUPPORT, a
    significant ADVERSE result is FAIL (never INCONCLUSIVE), and a CI that crosses the margin is
    INCONCLUSIVE. Locks the C2/C5 wiring so an adverse C2/C5 can never regress to INCONCLUSIVE."""

    def _inf(self):
        from opal import inference_d2 as INF
        return INF

    def test_greater_directional(self):
        INF = self._inf()
        self.assertEqual(INF.claim_status(0.045, 0.040, 0.050, 0.0, "greater"), "SUPPORT")   # favourable
        self.assertEqual(INF.claim_status(-0.045, -0.050, -0.040, 0.0, "greater"), "FAIL")   # adverse -> FAIL
        self.assertEqual(INF.claim_status(0.02, -0.01, 0.05, 0.0, "greater"), "INCONCLUSIVE")  # crosses

    def test_non_inferior_directional(self):
        INF = self._inf()
        # non_inferior: SUPPORT if hi < margin; FAIL if lo >= margin (regret significantly exceeds margin)
        self.assertEqual(INF.claim_status(0.005, 0.002, 0.008, 0.01, "non_inferior"), "SUPPORT")
        self.assertEqual(INF.claim_status(0.020, 0.017, 0.023, 0.01, "non_inferior"), "FAIL")   # C5-shaped adverse
        self.assertEqual(INF.claim_status(0.010, 0.005, 0.015, 0.01, "non_inferior"), "INCONCLUSIVE")

    def test_02d_primary_family_adverse_is_FAIL_on_full_data(self):
        # the UNIFIED primary family (02d) — not just the 21 claim table — must show significant
        # ADVERSE C2/C5 as FAIL (their simultaneous bands are entirely on the adverse side).
        p = ROOT / "outputs" / "opal_g3_d2_adoption_v4_development_HREF1000" / "summaries" / "02d_primary_multiplicity_family.csv"
        if not p.is_file():
            self.skipTest("dev 02d absent")
        rows = {r["member"]: r for r in csv.DictReader(open(p))}
        for member, mar in (("P2_C2_flexible_vs_hard", 0.0), ("P4_C5_operational_noninferior_information_oracle", -0.01)):
            r = rows.get(member)
            if not r or r["status"] in ("NOT_EVALUATED_SMOKE",):
                continue
            hi = float(r["simult_hi"])
            if hi < mar:                      # simultaneous band entirely on the adverse side
                self.assertEqual(r["status"], "FAIL",
                                 f"{member} simult_hi={hi} < margin={mar} must be FAIL, got {r['status']}")

    def test_c5_adverse_is_fail_not_inconclusive_on_full_data(self):
        # the frozen full-dev reanalysis must show C5 (regret non-inferiority) as FAIL, not INCONCLUSIVE
        p = ROOT / "outputs" / "opal_g3_d2_v3_corrected_multiplicity_reanalysis_FROM_DEVELOPMENT_H100000_r2" \
            / "summaries" / "21_registered_claim_checks.csv"
        if not p.is_file():
            self.skipTest("reanalysis output absent")
        rows = list(csv.DictReader(open(p)))
        c5 = [r for r in rows if r["claim_id"].startswith("C5_regret")]
        self.assertTrue(c5)
        for r in c5:
            self.assertIn(r["status"], ("FAIL", "SUPPORT"))  # never INCONCLUSIVE for a significant CI
        # and the unified primary multiplicity family is non-empty
        fam = ROOT / "outputs" / "opal_g3_d2_v3_corrected_multiplicity_reanalysis_FROM_DEVELOPMENT_H100000_r2" \
            / "summaries" / "02d_primary_multiplicity_family.csv"
        members = [r["member"] for r in csv.DictReader(open(fam))]
        self.assertNotIn("NONE", members)
        self.assertGreaterEqual(len(members), 1)


class ProbeNegativeOptionMaxTests(unittest.TestCase):
    """Regression: the probe gross/net option-value maximum must use a -inf-safe initialisation so
    that a bank whose every candidate is NEGATIVE keeps its true (negative) maximum instead of
    being clamped to 0. reduce_d2 and validate_d2 must reconcile such banks with 0 violations."""

    def _cc(self):
        from opal import cost_contract as CC
        return CC

    def test_reconcile_max_keeps_negative_and_zero_only_when_empty(self):
        CC = self._cc()
        self.assertEqual(CC.probe_option_reconcile_max([-0.12, -0.03, -0.20]), -0.03)  # true negative max
        self.assertEqual(CC.probe_option_reconcile_max([]), 0.0)                        # no candidate -> 0
        self.assertEqual(CC.probe_option_reconcile_max([-0.5]), -0.5)

    def test_twelve_all_negative_candidate_banks_reconcile_zero_violations(self):
        CC = self._cc()
        # 12 banks, each 3 candidates with strictly NEGATIVE gross AND net option values
        raw = []
        for i in range(12):
            base = -0.01 * (i + 1)
            for j in range(3):
                g = base - 0.005 * j            # negative gross
                n = g - 0.02                    # net = gross - cost (more negative)
                raw.append({"bank_id": f"NEG_{i:02d}", "candidate": f"probe_{j}",
                            "gross_option_value": g, "net_option_value": n})
        # summary per bank via the SHARED helper (what reduce_d2 writes)
        from collections import defaultdict
        gv = defaultdict(list); nv = defaultdict(list)
        for r in raw:
            gv[r["bank_id"]].append(r["gross_option_value"]); nv[r["bank_id"]].append(r["net_option_value"])
        summ = {b: (CC.probe_option_reconcile_max(gv[b]), CC.probe_option_reconcile_max(nv[b])) for b in gv}
        # every summary gross/net is the true NEGATIVE maximum, never 0
        for b, (g, n) in summ.items():
            self.assertLess(g, 0.0); self.assertLess(n, 0.0)
        # reconciliation (reducer/validator invariant): summary == helper(raw) -> 0 violations
        agg_bad = sum(1 for b in summ
                      if abs(summ[b][0] - CC.probe_option_reconcile_max(gv[b])) > 1e-9
                      or abs(summ[b][1] - CC.probe_option_reconcile_max(nv[b])) > 1e-9)
        self.assertEqual(agg_bad, 0)
        # the OLD 0-initialised logic WOULD have clamped these to 0 -> mismatch (proves the fix matters)
        old_gmax = {b: max([0.0] + gv[b]) for b in gv}
        self.assertTrue(all(old_gmax[b] == 0.0 for b in old_gmax))              # old bug clamps to 0
        self.assertTrue(any(abs(summ[b][0] - old_gmax[b]) > 1e-9 for b in summ))  # would have flagged


class SoftExpertsWiringTests(unittest.TestCase):
    """B3 behavior tests: soft/global value policy is belief-dependent, cross-fitted (no outer-test
    leakage into selection), and its prediction drives the selected K (real numbers, not file existence)."""

    def _synthetic(self, seed=0, n=180):
        import numpy as np
        rng = np.random.default_rng(seed)
        feats = ["f1", "f2"]; bfeats = ["post_mean_r", "post_var_r"]
        banks = [f"b{i:03d}" for i in range(n)]; cell_of = {b: f"c{i%45}" for i, b in enumerate(banks)}
        rows = [{"bank_id": b, "f1": float(rng.normal()), "f2": float(rng.normal())} for b in banks]
        bfby = {r["bank_id"]: {"post_mean_r": float(rng.uniform(0, 3)), "post_var_r": float(rng.uniform(0.05, 1.0))} for r in rows}
        val = {}
        for r in rows:
            b = r["bank_id"]; pm = bfby[b]["post_mean_r"]
            val[b] = {0: 0.6 + 0.02 * r["f1"], 1: 0.6 + 0.15 * (pm > 1.5) + rng.normal(0, 0.01), 2: 0.6 + 0.02 * r["f2"]}
        return rows, val, cell_of, bfby, feats, bfeats

    def test_soft_value_policy_is_belief_dependent(self):
        from opal import soft_experts_v4 as SE
        rows, val, cell_of, bfby, feats, bfeats = self._synthetic()
        res, oof, fold, inner, bundle = SE.fit_soft_experts(rows, val, cell_of, feats, bfby, bfeats,
                                                            master=1, min_support=15, outer_folds=5, inner_folds=4)
        self.assertTrue(res["per_fold_hyperparameters"]); self.assertTrue(res["outer_test_excluded_from_selection"])
        f0 = bundle["fold_of"][rows[0]["bank_id"]]
        k_lo = SE.predict_k_soft(bundle, f0, rows[0], {"post_mean_r": 0.2, "post_var_r": 0.8})
        k_hi = SE.predict_k_soft(bundle, f0, rows[0], {"post_mean_r": 2.8, "post_var_r": 0.1})
        self.assertNotEqual(k_lo, k_hi)              # a probe-updated belief changes the selected K

    def test_soft_ood_belief_falls_back_to_global(self):
        from opal import soft_experts_v4 as SE
        rows, val, cell_of, bfby, feats, bfeats = self._synthetic(seed=3)
        res, oof, fold, inner, bundle = SE.fit_soft_experts(rows, val, cell_of, feats, bfby, bfeats,
                                                            master=2, min_support=15, outer_folds=5, inner_folds=4)
        f0 = bundle["fold_of"][rows[0]["bank_id"]]
        # a wildly out-of-support belief must not crash and returns a valid K (global-only fallback path)
        k = SE.predict_k_soft(bundle, f0, rows[0], {"post_mean_r": 1e6, "post_var_r": 1e6})
        self.assertIn(k, (0, 1, 2))

    def test_soft_outer_test_perturbation_invariance(self):
        # perturbing an OUTER-TEST bank's value must NOT change that fold's selected hyperparameters
        from opal import soft_experts_v4 as SE
        rows, val, cell_of, bfby, feats, bfeats = self._synthetic(seed=5)
        res1, *_ , b1 = SE.fit_soft_experts(rows, val, cell_of, feats, bfby, bfeats, master=9, min_support=15)
        # perturb the value of a bank in outer fold 0's TEST set
        tb = next(b for b in b1["fold_of"] if b1["fold_of"][b] == 0)
        val2 = {b: dict(val[b]) for b in val}; val2[tb] = {0: 9.9, 1: -9.9, 2: 9.9}
        res2, *_, b2 = SE.fit_soft_experts(rows, val2, cell_of, feats, bfby, bfeats, master=9, min_support=15)
        # fold 0's hyperparameter selection uses ONLY fold-0 training banks (which exclude the perturbed
        # fold-0 TEST bank), so fold 0's selected E must be invariant to that outer-test bank's outcome.
        self.assertEqual(res1["selected_expert_count_by_fold"][0], res2["selected_expert_count_by_fold"][0])


class AdoptionV4Tests(unittest.TestCase):
    _tmp = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="adopt_")
        for mod in ("opal.generate_d2", "opal.reduce_d2"):
            r = subprocess.run([sys.executable, "-m", mod, "--config", CFG, "--output", cls._tmp, "--smoke"],
                               env=ENV, capture_output=True, text=True)
            assert r.returncode == 0, f"{mod} failed: {r.stderr[-1500:]}"

    def _rows(self, rel):
        with open(Path(self._tmp) / rel) as f:
            return list(csv.DictReader(f))

    def _validate(self, out):
        r = subprocess.run([sys.executable, "-m", "opal.validate_d2", "--config", CFG, "--output", out, "--smoke"],
                           env=ENV, capture_output=True, text=True)
        return r.returncode, json.loads((Path(out) / "reports" / "d2_validation.json").read_text())

    # contracts
    def test_v1_contract_hash_unchanged(self):
        base = json.loads((ROOT / "governance" / "adoption_v4_baseline_hashes.json").read_text())
        cur = hashlib.sha256((ROOT / "governance" / "DEPLOYMENT_AMORTIZATION_CONTRACT_V1.json").read_bytes()).hexdigest()
        self.assertEqual(cur, base["governance/DEPLOYMENT_AMORTIZATION_CONTRACT_V1.json"]["sha256"])

    def test_v2_contract_href_1000_selfhash(self):
        c = json.loads((ROOT / "governance" / "DEPLOYMENT_AMORTIZATION_CONTRACT_V2.json").read_text())
        self.assertEqual(c["primary_reference_H"], 1000)
        body = dict(c); body.pop("contract_sha256", None)
        self.assertEqual(hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode()).hexdigest(), c["contract_sha256"])

    def test_h_scenarios_and_costs(self):
        reg = list(csv.DictReader(open(ROOT / "governance" / "H_SCENARIO_REGISTRY_V1.csv")))
        H = {int(r["H"]): r for r in reg}
        self.assertEqual(sorted(H), [250, 1000, 3000, 10000, 100000])
        for h, r in H.items():
            self.assertAlmostEqual(float(r["shared_cost_per_deployment"]), C_SHARED / h, places=8)
        self.assertEqual(H[100000]["primary_eligible"], "false")
        self.assertEqual(H[1000]["primary_eligible"], "true")

    # H* band inversion
    def test_hstar_identity_and_censoring(self):
        for r in self._rows("summaries/27_adoption_boundary_hstar.csv"):
            if r["operational_contrast"] in ("NA", ""):
                self.assertIn(r["boundary_status"], ("NO_FINITE_ADOPTION_H", "NONFINITE", "NO_FAMILY_MEMBER"))
                continue
            d = float(r["operational_contrast"])
            if d > 0:
                self.assertAlmostEqual(float(r["h_star_point"]), C_SHARED / d, places=3)
            else:
                self.assertIn(r["boundary_status"], ("NO_FINITE_ADOPTION_H", "NONFINITE"))

    def test_h_scenario_ablation_no_relabel_copy(self):
        rows = self._rows("summaries/28_h_scenario_ablation.csv")
        # each H recomputes shared/H (not a copied H=100000 row)
        for r in rows:
            self.assertAlmostEqual(float(r["shared_cost_per_deployment"]), C_SHARED / int(r["H"]), places=8)
        self.assertTrue(all(r["primary_eligible"] == "False" for r in rows if int(r["H"]) == 100000))

    # unified primary family
    def test_primary_family_nonempty_p1_p4_shared_bootstrap(self):
        fam = self._rows("summaries/02d_primary_multiplicity_family.csv")
        members = [r["member"] for r in fam]
        for m in ("P1_C1_equal_resource_operational", "P2_C2_flexible_vs_hard",
                  "P3_active_endpoint_friction_response", "P4_C5_operational_noninferior_information_oracle"):
            self.assertIn(m, members)
        self.assertEqual(len(set(r["shared_resample_hash"] for r in fam)), 1)   # single shared bootstrap

    def test_family_manifests_are_distinct_files(self):
        for f in ("raw/primary_max_t_bootstrap_family_manifest.csv", "raw/adoption_boundary_bootstrap_family_manifest.csv",
                  "raw/c4_legacy_max_t_bootstrap_family_manifest.csv"):
            self.assertTrue((Path(self._tmp) / f).is_file(), f)

    # cross-fitted K selector
    def test_k_selector_oof_and_diversity(self):
        koof = self._rows("raw/k_selector_oof_predictions.csv")
        self.assertTrue(koof)
        man = json.loads((Path(self._tmp) / "artifacts" / "k_selector_v4_manifest.json").read_text())
        self.assertIn("fold_map_hash", man)
        self.assertEqual(set(man["k_distribution"].keys()), {"0", "1", "2"})
        # OOF rows carry per-K predictions + regret + fold (leakage-free traceability)
        for col in ("Vhat_K0", "Vhat_K1", "Vhat_K2", "decision_regret", "fold", "oracle_K_descriptive"):
            self.assertIn(col, koof[0])

    # soft experts
    def test_soft_experts_manifest_and_fallback(self):
        m = json.loads((Path(self._tmp) / "artifacts" / "soft_experts_v4_manifest.json").read_text())
        self.assertTrue(m["per_fold_hyperparameters"]); self.assertTrue(m["outer_test_excluded_from_selection"])
        self.assertIn(m["modal_expert_count"], (0, 1, 2, 3))
        self.assertIn("min_effective_support", m)
        if m["modal_expert_count"] == 0:
            self.assertTrue(m["degraded_to_global_only"])   # honest global-only in smoke

    # probe option value + factorial
    def test_probe_option_value_and_factorial(self):
        po = self._rows("summaries/31_probe_option_value.csv")
        self.assertTrue(any(r["bank_id"] == "SUMMARY" for r in po))
        fac = self._rows("summaries/30_factorial_ablation.csv")
        pols = set(r["policy"] for r in fac)
        self.assertEqual(len(pols), 9)   # 3 value-model x 3 information, executed
        self.assertIn("soft_experts_learned_K__active_decision_probe", pols)
        self.assertIn("global_fixed_K__no_probe_survey", pols)
        # H stress column flagged, H=1000 lifecycle present
        self.assertIn("lifecycle_value_H1000", fac[0]); self.assertIn("lifecycle_value_H100000_flag", fac[0])

    # ------------------------------------------------------------ B5 executed factorial
    def test_factorial_is_executed_per_component(self):
        reg = self._rows("raw/factorial_component_registry.csv")
        self.assertEqual(len(reg), 6)
        self.assertEqual(len(set(r["digest"] for r in reg)), 6)         # distinct component digests
        self.assertEqual(set(r["factor"] for r in reg), {"value_model", "information"})
        led = self._rows("raw/factorial_resource_ledger.csv")
        pols = {r["policy_id"] for r in led}
        self.assertEqual(len(pols), 9)
        self.assertEqual(len({r["policy_digest"] for r in led}), 9)     # distinct policy digests
        # each policy executed on every in-support bank (45), with its own operational utility
        from collections import Counter
        cnt = Counter(r["policy_id"] for r in led)
        self.assertTrue(all(n == 45 for n in cnt.values()), dict(cnt))
        # no policy id is a legacy arm alias
        legacy = {"full_opal", "full_opal_static_no_probe", "best_fixed_k", "reserve_all_with_microgate"}
        self.assertEqual(pols & legacy, set())
        # lifecycle scaling only applies to learned policies
        for r in self._rows("summaries/30_factorial_ablation.csv"):
            base = float(r["operational_value"]); h = r["lifecycle_value_H1000"]
            if r["learned_model_dependent"] == "True":
                self.assertAlmostEqual(float(h), base - C_SHARED / 1000, places=6)
            else:
                self.assertAlmostEqual(float(h), base, places=6)

    def test_validator_rejects_duplicate_component_digest(self):
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        p = Path(d) / "raw" / "factorial_component_registry.csv"
        rows = list(csv.DictReader(open(p))); fn = list(rows[0].keys())
        rows[1]["digest"] = rows[0]["digest"]   # collapse two components onto one digest
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
        rc, val = self._validate(d); a = val["adoption_v4"]
        self.assertFalse(a["factorial_ablation_complete"])
        self.assertLess(a["factorial_diagnostics"]["distinct_component_digests"], 6)
        self.assertNotEqual(rc, 0)
        shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_legacy_arm_alias(self):
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        p = Path(d) / "raw" / "factorial_resource_ledger.csv"
        rows = list(csv.DictReader(open(p))); fn = list(rows[0].keys())
        for r in rows:
            if r["policy_id"] == "soft_experts_learned_K__active_decision_probe":
                r["policy_id"] = "full_opal"   # relabel an executed policy as a legacy arm
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
        rc, val = self._validate(d); a = val["adoption_v4"]
        self.assertFalse(a["factorial_ablation_complete"])
        self.assertGreater(a["factorial_diagnostics"]["legacy_aliases"], 0)
        self.assertNotEqual(rc, 0)
        shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_missing_factorial_policy(self):
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        p = Path(d) / "raw" / "factorial_resource_ledger.csv"
        rows = [r for r in csv.DictReader(open(p)) if r["policy_id"] != "global_fixed_K__full_panel_probe"]
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        rc, val = self._validate(d); a = val["adoption_v4"]
        self.assertFalse(a["factorial_ablation_complete"])
        self.assertLess(a["factorial_diagnostics"]["n_policies"], 9)
        self.assertNotEqual(rc, 0)
        shutil.rmtree(d, ignore_errors=True)

    # ------------------------------------------------------------ B6 bootstrap resample plan
    def test_primary_bootstrap_plan_is_real_and_shared(self):
        plan = self._rows("raw/primary_bootstrap_resample_plan.csv")
        self.assertTrue(plan)
        for col in ("replicate", "cell", "position", "sampled_bank_id"):
            self.assertIn(col, plan[0])
        man = self._rows("raw/primary_bootstrap_plan_manifest.csv")
        self.assertTrue(man)
        reps = int(man[0]["reps"])
        self.assertEqual(len(set(r["replicate"] for r in plan)), reps)   # every replicate persisted
        # all P1..P4 members carry ONE shared hash == the plan/manifest hash (single shared draw)
        fam = self._rows("summaries/02d_primary_multiplicity_family.csv")
        hashes = set(r["shared_resample_hash"] for r in fam)
        self.assertEqual(len(hashes), 1)
        self.assertEqual(hashes, {man[0]["resample_plan_hash"]})
        # and the hash is derived from sampled ids, NOT the member names
        from opal.governance import stable_hash
        name_hash = stable_hash(sorted(set(r["member"] for r in fam)))
        self.assertNotEqual(man[0]["resample_plan_hash"], name_hash)

    def test_validator_replays_bootstrap_plan(self):
        rc, val = self._validate(self._tmp); a = val["adoption_v4"]
        self.assertTrue(a["primary_bootstrap_plan_pass"])
        diag = a["primary_bootstrap_plan_diagnostics"]
        for k in ("replay_hash_matches_manifest", "replay_rows_match_persisted",
                  "family_hashes_singleton", "family_hash_equals_replay", "not_member_name_hash"):
            self.assertTrue(diag[k], k)

    def test_validator_rejects_tampered_bootstrap_plan(self):
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        p = Path(d) / "raw" / "primary_bootstrap_resample_plan.csv"
        rows = list(csv.DictReader(open(p))); fn = list(rows[0].keys())
        rows[0]["sampled_bank_id"] = "TAMPERED_BANK"   # a sampled id the seed replay can never produce
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
        rc, val = self._validate(d); a = val["adoption_v4"]
        self.assertFalse(a["primary_bootstrap_plan_pass"])
        self.assertFalse(a["primary_bootstrap_plan_diagnostics"]["replay_rows_match_persisted"])
        self.assertNotEqual(rc, 0)
        shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_member_name_hash(self):
        # regressing the shared hash back to a member-NAME hash must be rejected
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        from opal.governance import stable_hash
        p = Path(d) / "summaries" / "02d_primary_multiplicity_family.csv"
        rows = list(csv.DictReader(open(p))); fn = list(rows[0].keys())
        name_hash = stable_hash(sorted(set(r["member"] for r in rows)))
        for r in rows:
            r["shared_resample_hash"] = name_hash
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
        rc, val = self._validate(d); a = val["adoption_v4"]
        self.assertFalse(a["primary_bootstrap_plan_pass"])
        self.assertFalse(a["primary_bootstrap_plan_diagnostics"]["family_hash_equals_replay"])
        self.assertNotEqual(rc, 0)
        shutil.rmtree(d, ignore_errors=True)

    # ------------------------------------------------------------ B7 independent H* family
    def test_hstar_family_independent_of_c4(self):
        r27 = self._rows("summaries/27_adoption_boundary_hstar.csv")
        self.assertEqual(len(r27), 14)          # 2 regimes x 7 phi
        man = self._rows("raw/adoption_boundary_bootstrap_family_manifest.csv")
        self.assertEqual(len(man), 14)
        self.assertEqual(set(r["family_size"] for r in man), {"14"})
        self.assertEqual(len(set(r["seed"] for r in man)), 1)     # single own seed
        self.assertNotEqual(man[0]["seed"], man[0]["c4_seed"])    # independent of the C4 joint family
        # report 27 inverts the H* family's own critical value, not C4's
        self.assertEqual(set(r["crit_maxt"] for r in r27), {man[0]["crit_maxt"]})
        rc, val = self._validate(self._tmp)
        self.assertTrue(val["adoption_v4"]["hstar_family_independent_of_c4"])

    def test_hstar_band_inversion_and_censoring(self):
        r27 = self._rows("summaries/27_adoption_boundary_hstar.csv")
        seen_finite = seen_censored = False
        for r in r27:
            d = r["operational_contrast"]
            if d in ("NA", "") or float(d) <= 0:
                self.assertIn(r["boundary_status"], ("NO_FINITE_ADOPTION_H", "NONFINITE", "NO_FAMILY_MEMBER"))
                seen_censored = seen_censored or True
            else:
                self.assertAlmostEqual(float(r["h_star_point"]), C_SHARED / float(d), places=3)
                seen_finite = True
        self.assertTrue(seen_finite)   # smoke has at least one finite supported H*

    def test_endpoint_marginal_vs_simultaneous_separated(self):
        ep = self._rows("summaries/29_friction_endpoint_response.csv")
        self.assertEqual(len(ep), 2)
        for col in ("marginal_ci_lo", "marginal_ci_hi", "simultaneous_ci_lo", "simultaneous_ci_hi"):
            self.assertIn(col, ep[0])
        for r in ep:
            # simultaneous band is never narrower than the marginal band
            self.assertLessEqual(float(r["simultaneous_ci_lo"]), float(r["marginal_ci_lo"]) + 1e-9)
            self.assertGreaterEqual(float(r["simultaneous_ci_hi"]), float(r["marginal_ci_hi"]) - 1e-9)
        rc, val = self._validate(self._tmp)
        self.assertTrue(val["adoption_v4"]["endpoint_marginal_simultaneous_separated"])

    def test_validator_rejects_hstar_seed_collision_with_c4(self):
        # forcing the H* family seed to equal the C4 seed removes its independence
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        p = Path(d) / "raw" / "adoption_boundary_bootstrap_family_manifest.csv"
        rows = list(csv.DictReader(open(p))); fn = list(rows[0].keys())
        for r in rows:
            r["seed"] = r["c4_seed"]
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
        rc, val = self._validate(d); a = val["adoption_v4"]
        self.assertFalse(a["hstar_family_independent_of_c4"])
        self.assertFalse(a["hstar_family_diagnostics"]["seed_differs_from_c4"])
        self.assertNotEqual(rc, 0)
        shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_endpoint_simultaneous_narrower_than_marginal(self):
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        p = Path(d) / "summaries" / "29_friction_endpoint_response.csv"
        rows = list(csv.DictReader(open(p))); fn = list(rows[0].keys())
        # make the simultaneous band strictly NARROWER than the marginal (invalid)
        rows[0]["simultaneous_ci_lo"] = str(float(rows[0]["marginal_ci_lo"]) + 1.0)
        rows[0]["simultaneous_ci_hi"] = str(float(rows[0]["marginal_ci_hi"]) - 1.0)
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
        rc, val = self._validate(d); a = val["adoption_v4"]
        self.assertFalse(a["endpoint_marginal_simultaneous_separated"])
        self.assertNotEqual(rc, 0)
        shutil.rmtree(d, ignore_errors=True)

    # validator passes clean, rejects tampering
    def test_validator_passes_clean(self):
        rc, val = self._validate(self._tmp)
        self.assertEqual(rc, 0, val.get("status"))
        self.assertEqual(val["status"], "PASS")
        self.assertTrue(val["primary_multiplicity_family_nonempty"])
        self.assertTrue(val["hstar_outputs_complete"])
        self.assertTrue(val["cross_fitted_k_selector_pass"])

    def test_validator_rejects_empty_02d(self):
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        p = Path(d) / "summaries" / "02d_primary_multiplicity_family.csv"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["family_id", "member", "status"])
            w.writeheader(); w.writerow({"family_id": "X", "member": "NONE", "status": "EMPTY_FAMILY_ERROR"})
        rc, val = self._validate(d)
        self.assertNotEqual(rc, 0); self.assertFalse(val["primary_multiplicity_family_nonempty"])
        shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_h100000_primary(self):
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        rows = list(csv.DictReader(open(Path(d) / "summaries" / "28_h_scenario_ablation.csv")))
        for r in rows:
            if int(r["H"]) == 100000:
                r["primary_eligible"] = "True"
        with open(Path(d) / "summaries" / "28_h_scenario_ablation.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        rc, val = self._validate(d)
        self.assertNotEqual(rc, 0); self.assertFalse(val["adoption_v4"]["h_stress_not_primary"])

    # ---------------------------------------------------------------- B4 probe omega ledger
    def test_probe_omega_per_candidate_identity(self):
        # raw ledger is PER-CANDIDATE and the gross/resource/latency/net identity holds on every row
        rows = self._rows("raw/probe_omega_ledger.csv")
        self.assertTrue(rows)
        self.assertIn("candidate", rows[0]); self.assertIn("identity_ok", rows[0])
        self.assertGreater(len(set(r["candidate"] for r in rows)), 1)   # no_probe + real candidates
        for r in rows:
            g, rc, lc, ne = (float(r["gross_option_value"]), float(r["probe_resource_cost"]),
                             float(r["latency_cost"]), float(r["net_option_value"]))
            self.assertAlmostEqual(ne, g - rc - lc, places=9)
            self.assertEqual(str(r["identity_ok"]), "True")

    def test_probe_omega_reconciliation_and_ci_files(self):
        rec = self._rows("summaries/31c_probe_omega_reconciliation.csv")
        self.assertTrue(rec and all(str(r["ok"]) == "True" for r in rec))
        checks = set(r["check"] for r in rec)
        self.assertIn("crn_operational_utility_reconciles_resource_ledger", checks)
        self.assertIn("action_before_after_matches_reservation_ledger", checks)
        ci = self._rows("summaries/31b_probe_realized_gain_ci.csv")
        fams = set(r["family"] for r in ci)
        self.assertIn("realized_gain_all_banks", fams)
        self.assertIn("realized_gain_given_action_changed", fams)

    def test_validator_probe_omega_recompute_pass_clean(self):
        rc, val = self._validate(self._tmp)
        a = val["adoption_v4"]
        self.assertTrue(a["probe_omega_recompute_pass"])
        diag = a["probe_omega_diagnostics"]
        self.assertEqual(diag["identity_bad"], 0); self.assertEqual(diag["raw_summary_bad"], 0)
        self.assertEqual(diag["decision_action_bad"], 0); self.assertGreater(diag["decision_checked"], 0)
        self.assertEqual(diag["realized_gain_bad"], 0); self.assertGreater(diag["realized_gain_checked"], 0)
        self.assertTrue(a["probe_option_value_reconciles"])

    def test_validator_rejects_broken_omega_identity(self):
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        p = Path(d) / "raw" / "probe_omega_ledger.csv"
        rows = list(csv.DictReader(open(p))); fn = list(rows[0].keys())
        rows[0]["net_option_value"] = str(float(rows[0]["net_option_value"]) + 1.0)   # break the identity
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
        rc, val = self._validate(d); a = val["adoption_v4"]
        self.assertFalse(a["probe_omega_recompute_pass"])
        self.assertGreater(a["probe_omega_diagnostics"]["identity_bad"], 0)
        self.assertFalse(a["probe_option_value_reconciles"]); self.assertNotEqual(rc, 0)
        shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_broken_realized_gain(self):
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        p = Path(d) / "summaries" / "31_probe_option_value.csv"
        rows = list(csv.DictReader(open(p))); fn = list(rows[0].keys())
        for r in rows:
            if r["bank_id"] not in ("SUMMARY", "") and r.get("realized_gain_crn_net", "") not in ("", None):
                r["realized_gain_crn_net"] = str(float(r["realized_gain_crn_net"]) + 1.0); break
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
        rc, val = self._validate(d); a = val["adoption_v4"]
        self.assertGreater(a["probe_omega_diagnostics"]["realized_gain_bad"], 0)
        self.assertFalse(a["probe_omega_recompute_pass"]); self.assertNotEqual(rc, 0)
        shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_action_reservation_mismatch(self):
        # tamper the full_opal reserved K so the re-derived decision action no longer matches it
        d = tempfile.mkdtemp(prefix="admut_"); shutil.rmtree(d); shutil.copytree(self._tmp, d)
        p = Path(d) / "raw" / "resource_cost_ledger.csv"
        rows = list(csv.DictReader(open(p))); fn = list(rows[0].keys())
        for r in rows:
            if r["arm"] == "full_opal":
                r["k_reserved"] = "7"   # not a valid K level -> predict_k in {0,1,2} can never match
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
        rc, val = self._validate(d); a = val["adoption_v4"]
        self.assertGreater(a["probe_omega_diagnostics"]["decision_action_bad"], 0)
        self.assertFalse(a["probe_omega_recompute_pass"]); self.assertNotEqual(rc, 0)
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
