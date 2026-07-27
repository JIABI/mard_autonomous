"""D6 Corrigendum V1 PRODUCTION implementation behavior tests (§12) — exercise real code + data flow (never
string-existence asserts). Mutation tests copy the smoke output, tamper one ledger, and confirm the validator
catches it. The smoke output dir is produced by run_opal_frontier_g3_d6.sh --smoke-only (a prerequisite)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d6_common as D6          # noqa: E402
from opal import frontier_d6_gate as GATE          # noqa: E402
from opal import validate_frontier_d6 as VAL       # noqa: E402
from opal import reduce_frontier_d6 as RED         # noqa: E402
from opal import frontier_d5_common as FC          # noqa: E402

SMOKE = ROOT / "reports" / "opal_frontier_g3_d6_implementation_smoke_v1"
SCRATCH = Path("/private/tmp/claude-501/-Users-bella-PycharmProjects-pythonProject-mard/"
               "5d5e324a-dd9a-4658-a5b3-f4f45be72bd5/scratchpad")


def _copy_smoke():
    d = Path(tempfile.mkdtemp(dir=str(SCRATCH), prefix="d6mut_"))
    shutil.copytree(SMOKE, d / "run")
    return d / "run"


def _revalidate(d):
    return VAL.validate(d)


class ScorerTests(unittest.TestCase):
    def test_trace_scorer_equals_frozen(self):
        eq = D6.scorer_equivalence(300)
        self.assertTrue(eq["equivalent"])
        self.assertEqual(eq["max_abs_diff"], 0.0)

    def test_trace_returns_200_banks_and_matches(self):
        g = D6.D6C.rng("UT_TRACE"); gmap = D6.load_frozen_gmap()
        c = D6.D6C.sample_fixture(g); c["fixture_id"] = D6.fixture_id(c)
        key = ("UT", c["fixture_id"], 0)
        s1, banks = D6.campaign_trace(c, gmap, key)
        s2 = D6.D6C.campaign_score(c, gmap, key)
        self.assertEqual(len(banks), 200)
        self.assertEqual(s1, s2)

    def test_vectorized_oracle_matches_scalar(self):
        v = D6.D6C.verify_vectorised(3000)
        self.assertTrue(v["exact_match"])


class SeedTests(unittest.TestCase):
    def test_sha256_seed_deterministic_across_processes(self):
        code = ("import sys; sys.path.insert(0, r'%s'); from opal import frontier_d6_common as D6; "
                "print(D6.D6C.seed_int('NS','x',7))" % str(ROOT / "src"))
        outs = [subprocess.check_output([sys.executable, "-c", code], env=dict(os.environ, PYTHONHASHSEED=h)).strip()
                for h in ("0", "1", "random")]
        self.assertEqual(len(set(outs)), 1)

    def test_python_hash_does_not_affect_result(self):
        s1 = D6.SeedProvider("public", public_namespace="NSX").stream_seed("FIXTURE", "NULL_TUNING")
        s2 = D6.SeedProvider("public", public_namespace="NSX").stream_seed("FIXTURE", "NULL_TUNING")
        self.assertEqual(s1, s2)

    def test_hmac_secret_seed_deterministic_and_secret_dependent(self):
        com = "a" * 64
        a = D6.SeedProvider("secret", secret_bytes=b"seed-A", audit_commitment=com).stream_seed("X")
        b = D6.SeedProvider("secret", secret_bytes=b"seed-A", audit_commitment=com).stream_seed("X")
        c = D6.SeedProvider("secret", secret_bytes=b"seed-B", audit_commitment=com).stream_seed("X")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        # audit stream digest is derived from the PUBLIC commitment (differs across commitments), not the secret
        d1 = D6.SeedProvider("secret", secret_bytes=b"seed-A", audit_commitment="a" * 64).stream_digest("S")
        d2 = D6.SeedProvider("secret", secret_bytes=b"seed-A", audit_commitment="b" * 64).stream_digest("S")
        self.assertNotEqual(d1, d2)


class SamplerTests(unittest.TestCase):
    def test_exact_n_or_fail_closed(self):
        g = D6.SeedProvider("public", public_namespace="UT_SAMP").rng("F")
        with self.assertRaises(RuntimeError):
            D6.sample_partition(20, "NULL_OPPORTUNITY", g, max_draws=800)

    def test_sampler_returns_distinct(self):
        g = D6.SeedProvider("public", public_namespace="UT_SAMP2").rng("F")
        fx, aud = D6.sample_partition(12, "NULL_OPPORTUNITY", g)
        self.assertEqual(aud["returned_n"], 12)
        self.assertTrue(aud["all_distinct"])
        self.assertEqual(aud["oracle_fixed_K"], 1)


class SmokeStructureTests(unittest.TestCase):
    def test_smoke_validator_pass(self):
        v = _revalidate(SMOKE)
        self.assertEqual(v["status"], "D6_FORMAL_VALIDATION_PASS")
        self.assertEqual(v["n_failed"], 0)

    def test_smoke_partitions_disjoint(self):
        fx = FC.read_csv(SMOKE / "raw" / "fixture_registry.csv")
        ids = {p: {r["fixture_id"] for r in fx if r["partition"] == p} for p in D6.PARTITIONS}
        for i, a in enumerate(D6.PARTITIONS):
            for b in D6.PARTITIONS[i + 1:]:
                self.assertEqual(len(ids[a] & ids[b]), 0)

    def test_smoke_one_campaign_200_banks(self):
        camp = FC.read_csv(SMOKE / "raw" / "campaign_registry.csv")
        self.assertTrue(all(int(r["n_banks"]) == 200 for r in camp))
        per_fix = {}
        for r in camp:
            per_fix.setdefault(r["fixture_id"], 0)
            per_fix[r["fixture_id"]] += 1
        self.assertTrue(all(v == 1 for v in per_fix.values()))

    def test_smoke_non_evidentiary(self):
        meta = FC.load_json(SMOKE / "generate_meta.json")
        self.assertFalse(meta["evidentiary"])

    def test_observable_has_no_oracle_fields(self):
        obs = FC.read_csv(SMOKE / "raw" / "observable_survey_ledger.csv")[0]
        self.assertNotIn("need_latent", obs)
        self.assertNotIn("greedy_delta", obs)
        self.assertIn("signal_observable", obs)

    def test_decision_ledger_has_no_eval_fields(self):
        pol = FC.read_csv(SMOKE / "raw" / "policy_assignment_ledger.csv")[0]
        for f in ("need_latent", "success_chosen", "greedy_delta", "truenet_chosen"):
            self.assertNotIn(f, pol)


class MutationTests(unittest.TestCase):
    def _fail_check(self, mutate, check):
        d = _copy_smoke()
        try:
            mutate(d)
            v = _revalidate(d)
            self.assertEqual(v["status"], "D6_FORMAL_VALIDATION_FAILED")
            self.assertIn(check, v["failed"])
        finally:
            shutil.rmtree(d.parent, ignore_errors=True)

    def test_m_gt_1_rejected(self):
        def mut(d):
            rows = FC.read_csv(d / "raw" / "campaign_registry.csv")
            dup = dict(rows[0]); dup["campaign_id"] = rows[0]["campaign_id"] + ":extra"
            FC.write_csv(d / "raw" / "campaign_registry.csv", rows + [dup])
        self._fail_check(mut, "04_one_campaign_per_fixture")

    def test_wrong_bank_count_rejected(self):
        def mut(d):
            rows = FC.read_csv(d / "raw" / "potential_outcome_ledger.csv")
            cid = rows[0]["campaign_id"]
            kept = [r for r in rows if not (r["campaign_id"] == cid and int(r["bank_id"].split(":")[-1]) >= 199)]
            FC.write_csv(d / "raw" / "potential_outcome_ledger.csv", kept)
        self._fail_check(mut, "06_banks_200")

    def test_raw_to_summary_mutation_caught(self):
        def mut(d):
            rows = FC.read_csv(d / "summary" / "08_score_distribution.csv")
            rows[0]["mean"] = str(float(rows[0]["mean"]) + 0.5)
            FC.write_csv(d / "summary" / "08_score_distribution.csv", rows)
        self._fail_check(mut, "35_raw_to_summary")

    def test_output_manifest_mutation_caught(self):
        def mut(d):
            rows = FC.read_csv(d / "summary" / "10_cost_and_resource_summary.csv")
            rows[0]["total_banks"] = "999999"
            FC.write_csv(d / "summary" / "10_cost_and_resource_summary.csv", rows)
        # this trips the output-hash manifest consistency check (34) and/or resource totals (36)
        d = _copy_smoke()
        try:
            mut(d); v = _revalidate(d)
            self.assertEqual(v["status"], "D6_FORMAL_VALIDATION_FAILED")
            self.assertTrue({"34_output_hashes_consistent", "36_resource_totals"} & set(v["failed"]))
        finally:
            shutil.rmtree(d.parent, ignore_errors=True)

    def test_seed_plaintext_injection_rejected(self):
        def mut(d):
            rows = FC.read_csv(d / "raw" / "seed_derivation_audit.csv")
            rows[0]["seed_namespace_hash"] = "PLAINTEXTSECRETSEEDVALUE1234567890"  # not hex, not descriptive
            FC.write_csv(d / "raw" / "seed_derivation_audit.csv", rows)
        self._fail_check(mut, "33_no_seed_plaintext")

    def test_weak_regime_rejected(self):
        def mut(d):
            rows = FC.read_csv(d / "raw" / "fixture_registry.csv")
            rows[0]["regime"] = "WEAK_AMBIGUOUS_OPPORTUNITY"
            FC.write_csv(d / "raw" / "fixture_registry.csv", rows)
        self._fail_check(mut, "17_no_weak_in_primary")

    def test_wrong_oracle_K_rejected(self):
        def mut(d):
            rows = FC.read_csv(d / "raw" / "fixture_registry.csv")
            rows[0]["oracle_fixed_K"] = "2"
            FC.write_csv(d / "raw" / "fixture_registry.csv", rows)
        self._fail_check(mut, "16_oracle_fixed_K_1")


class ThresholdAndClaimTests(unittest.TestCase):
    def test_tau_uses_tuning_only_and_is_lowest_passing(self):
        by = VAL._scores_by_partition(SMOKE / "raw")
        tune = [s for (_, s, _, _) in by["NULL_TUNING"]]
        tau, km, feasible = D6.select_tau(tune)
        self.assertTrue(feasible)
        # lowest passing: exactly km tuning scores exceed tau; a lower candidate would fail the UCB screen
        k_at = int((np.asarray(tune) > tau).sum())
        self.assertLessEqual(FC.cp_upper(k_at, len(tune), D6.RISK_ALPHA), D6.FPR_TARGET)
        self.assertTrue(VAL._tau_lowest(tune, tau, feasible))

    def test_validation_tau_equals_selected(self):
        p4 = FC.load_json(SMOKE / "reports" / "04_primary_claim.json")
        by = VAL._scores_by_partition(SMOKE / "raw")
        tau, _, _ = D6.select_tau([s for (_, s, _, _) in by["NULL_TUNING"]])
        self.assertEqual(p4["tau"], tau)

    def test_lock_failure_triggers_fallback(self):
        # all-high lock scores (definitely above any tau) -> k_lock=n -> UCB=1 -> fallback
        r = D6.risk_lock([10.0] * 50, tau=0.0)
        self.assertFalse(r["active_diagnostic"])
        self.assertEqual(r["fallback"], "ALWAYS_FIXED_K")

    def test_sensitivity_has_no_binding_threshold(self):
        p5 = FC.load_json(SMOKE / "reports" / "05_sensitivity_estimation.json")
        self.assertIsNone(p5["binding_threshold"])
        self.assertEqual(p5["role"], "ESTIMATION_ONLY")

    def test_cp_arithmetic_boundaries(self):
        self.assertAlmostEqual(FC.cp_upper(0, 100, 0.005), 1 - 0.005 ** (1 / 100), places=12)
        self.assertEqual(FC.cp_lower(0, 50, 0.005), 0.0)
        self.assertEqual(D6.kmax(140), 0)
        self.assertEqual(D6.kmax(500), 12)


class GovernanceTests(unittest.TestCase):
    def test_seed_commitment_ceremony_rejections(self):
        self.assertFalse(GATE.register_run_commitments("a" * 64, "a" * 64)["registered"])   # identical
        self.assertFalse(GATE.register_run_commitments("xyz", "a" * 64)["registered"])       # not sha256
        seed = SCRATCH / "d6_ceremony_seed.txt"; seed.write_bytes(os.urandom(48))
        import hashlib
        good = hashlib.sha256(seed.read_bytes()).hexdigest()
        ok, dg, reason = GATE._verify_seed(str(seed), "b" * 64)
        self.assertFalse(ok); self.assertEqual(reason, "SEED_COMMITMENT_MISMATCH")
        ok, dg, reason = GATE._verify_seed(str(seed), good)
        self.assertTrue(ok)

    def test_seed_file_inside_repo_rejected(self):
        with self.assertRaises(ValueError):
            D6.read_seed_file("config/opal_frontier_g3_d6_calibration_v1.json")

    def test_calibration_refused_without_readiness_or_commitment(self):
        self.assertFalse(GATE.calibration("/nonexistent/seed.txt")["ran"])

    def test_validation_refused_without_calibration(self):
        self.assertFalse(GATE.independent_validation("/nonexistent/seed.txt")["ran"])

    def test_old_revoked_readiness_cannot_authorize(self):
        rev = FC.load_json(ROOT / "governance" / "OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1.json")
        self.assertEqual(rev["status"], "D6_DESIGN_READINESS_REVOKED")
        self.assertFalse(rev["implementation_permitted"])

    def test_immutability_zero_drift(self):
        imm = GATE.immutability_drift()
        self.assertTrue(imm["zero_drift"])
        self.assertEqual(imm["d5_dev_raw_changed"], [])

    def test_scope_note_marks_scorer_as_simulation_endpoint(self):
        note = FC.load_json(ROOT / "governance" / "OPAL_FRONTIER_G3_D6_CERTIFICATION_SCOPE_NOTE_V1.json")
        role = note["campaign_score_information_role"]
        self.assertEqual(role["endpoint_type"], "SIMULATION_EVALUATION_DIAGNOSTIC_ENDPOINT")
        self.assertTrue(role["not_a_real_time_observable"])

    def test_runner_modes_exit_codes(self):
        r = subprocess.run(["bash", str(ROOT / "run_opal_frontier_g3_d6.sh"), "--audit-only"],
                           cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        j = json.loads(r.stdout)
        self.assertTrue(j["PASS"])
        r2 = subprocess.run(["bash", str(ROOT / "run_opal_frontier_g3_d6.sh")], cwd=str(ROOT),
                            capture_output=True, text=True)
        self.assertEqual(r2.returncode, 2)   # no mode -> usage error


class SmokeEndToEndTest(unittest.TestCase):
    def test_full_smoke_pipeline_reduced_status(self):
        st = FC.load_json(SMOKE / "reports" / "00_run_status.json")
        self.assertIn(st["primary_claim_status"],
                      ("SUPPORTED", "NOT_SUPPORTED", "NOT_EVALUABLE_LOCK_FALLBACK"))
        self.assertFalse(st["experiment_run_permitted"])


if __name__ == "__main__":
    unittest.main()
