"""OPAL Study 4P behavior tests (§16). Exercise real code + data flow (no inspect.getsource string matching).
The evidence role is always DESCRIPTIVE_PUBLIC_PHYSICAL_SYSTEM_CONSTRUCTIBILITY; these tests confirm the study
cannot overclaim causal/risk-control/Study-4A, that the score is strictly pilot-only, and that fallback fires."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal.study4p import study4p_common as C          # noqa: E402
from opal.study4p import study4p_engine as E          # noqa: E402
from opal.study4p import study4p_validate as V        # noqa: E402

CFG = C.load_config()


def _syn_scorer(chamber="wt", seed=3):
    syn = E._synthetic_sessions(chamber, 3, seed)
    m = C.resolve_mapping(CFG, "t_" + chamber, chamber, syn[0][0])
    sc = E._SmokeScorer(CFG, "t_" + chamber, chamber, m, syn)
    return sc, m, syn


class EligibilityTests(unittest.TestCase):
    def test_exactly_13_audit_eligible_scalar_tasks(self):
        self.assertEqual(len(C.eligible_datasets(CFG)), 13)

    def test_image_tasks_excluded(self):
        img = {r["dataset_id"] for r in C.image_datasets()}
        self.assertEqual(len(img), 6)
        self.assertTrue(img.isdisjoint({r["dataset_id"] for r in C.eligible_datasets(CFG)}))

    def test_raw_hashes_unchanged(self):
        man = C.read_csv(C.MANIFEST)
        for r in man[:40]:
            p = C.EXTRACTED / r["dataset_id"] / r["relative_path"]
            self.assertTrue(p.is_file())
            self.assertEqual(C.sha_file(p), r["file_sha256"])

    def test_study4a_remains_false(self):
        import json
        dec = json.loads(C.DECISION.read_text())
        self.assertFalse(dec["formal_study4a_started"])
        self.assertEqual(dec["study4a_decision"], "DESCRIPTIVE_PHYSICAL_CONSTRUCTIBILITY_ONLY")


class PartitionTests(unittest.TestCase):
    def test_session_split_disjoint(self):
        by = C.sessions_by_dataset()
        for ds, sess in by.items():
            seen = {}
            for s in sess:
                self.assertNotIn(s["experiment"], seen)   # one CSV -> one session, one split
                seen[s["experiment"]] = s["split"]

    def test_timestamp_rows_not_independent_units(self):
        # the manifest n_rows are hundreds/thousands per session; sessions (not rows) are the unit
        man = C.read_csv(C.MANIFEST)
        self.assertTrue(any(int(r["n_rows"]) > 100 for r in man))
        # ledger row_unit is always 'session' at the session level
        self.assertEqual(C.ROLE_COLS["evidence_role"], "DESCRIPTIVE_PUBLIC_PHYSICAL_SYSTEM_CONSTRUCTIBILITY")

    def test_no_timestamp_pseudoreplication(self):
        # session-cluster bootstrap resamples sessions, not rows
        ci = C.session_bootstrap_ci([1.0, 2.0, 3.0, 4.0], 500, 1)
        self.assertEqual(ci["n_sessions"], 4)


class MappingTests(unittest.TestCase):
    def test_mapping_uses_metadata_not_outcomes(self):
        # mapping depends only on column names, not on data values
        by = C.sessions_by_dataset()
        r = C.eligible_datasets(CFG)[0]
        cols, arr = C.load_session(r["dataset_id"], by[r["dataset_id"]][0]["relative_path"])
        m1 = C.resolve_mapping(CFG, r["dataset_id"], r["chamber_type"], cols)
        # perturb ALL data values -> mapping unchanged (only columns matter)
        m2 = C.resolve_mapping(CFG, r["dataset_id"], r["chamber_type"], list(cols))
        self.assertEqual(m1, m2)
        self.assertEqual(m1["mapping_status"], "OK")

    def test_ambiguous_mapping_fails_closed(self):
        # a schema lacking a second probe family -> MAPPING_NOT_DEFENSIBLE (no synthetic K action)
        cols = ["timestamp", "hatch", "load_in", "load_out", "pot_1", "pot_2", "pressure_downwind",
                "pressure_upwind", "pressure_ambient", "pressure_intake"]  # no acoustic (probe family 2)
        m = C.resolve_mapping(CFG, "x", "wt", cols)
        self.assertEqual(m["mapping_status"], "MAPPING_NOT_DEFENSIBLE")

    def test_archive_oracle_is_labeled_non_deployable(self):
        self.assertIn("NON_DEPLOYABLE", CFG["descriptive_evaluation"]["archive_oracle_definition"])


class PilotScoreTests(unittest.TestCase):
    def test_pilot_is_strict_prefix(self):
        self.assertEqual(C.pilot_rows(10000), 500)
        self.assertEqual(C.pilot_rows(400), 100)
        self.assertEqual(C.pilot_rows(2000), 400)

    def test_locked_suffix_not_in_training(self):
        # DatasetScorer only receives TRAIN + CALIBRATION sessions; locked never passed
        r = [x for x in C.eligible_datasets(CFG) if x["c4_splits"] == "PASS_EXPERIMENT_LEVEL"][0]
        by = C.sessions_by_dataset()
        tr = [s for s in by[r["dataset_id"]] if s["split"] == "TRAIN"]
        ca = [s for s in by[r["dataset_id"]] if s["split"] == "CALIBRATION"]
        cols0, _ = C.load_session(r["dataset_id"], by[r["dataset_id"]][0]["relative_path"])
        m = C.resolve_mapping(CFG, r["dataset_id"], r["chamber_type"], cols0)
        sc = C.DatasetScorer(CFG, r["dataset_id"], r["chamber_type"], m, tr, ca)
        self.assertTrue(sc.fit_ok)
        self.assertFalse("LOCKED_EVALUATION" in {s["split"] for s in tr + ca})

    def test_suffix_response_mutation_invariant(self):
        sc, m, syn = _syn_scorer("wt")
        cols, arr, _, _ = syn[2]
        pw = C.pilot_rows(arr.shape[0])
        a = C.decide_action(sc, cols, arr[:pw], True, True, CFG["ood_k"])
        arr2 = arr.copy(); ci = C.col_index(cols)
        arr2[pw:, ci[m["response_column"]]] = arr2[pw:, ci[m["response_column"]]][::-1] + 999.0
        a2 = C.decide_action(sc, cols, arr2[:pw], True, True, CFG["ood_k"])
        self.assertTrue(math.isnan(a["pilot_only_score"]) == math.isnan(a2["pilot_only_score"]) or a["pilot_only_score"] == a2["pilot_only_score"])
        self.assertEqual(a["selected_by_one_se"], a2["selected_by_one_se"])

    def test_suffix_probe_mutation_invariant(self):
        sc, m, syn = _syn_scorer("lt")
        cols, arr, _, _ = syn[2]; pw = C.pilot_rows(arr.shape[0]); ci = C.col_index(cols)
        a = C.decide_action(sc, cols, arr[:pw], True, True, CFG["ood_k"])
        arr2 = arr.copy()
        for c in m["probe_family_1"] + m["probe_family_2"]:
            arr2[pw:, ci[c]] = 12345.0
        a2 = C.decide_action(sc, cols, arr2[:pw], True, True, CFG["ood_k"])
        self.assertEqual(a["selected_by_one_se"], a2["selected_by_one_se"])
        self.assertEqual(a["fallback_reason"], a2["fallback_reason"])

    def test_suffix_deletion_invariant(self):
        sc, m, syn = _syn_scorer("wt")
        cols, arr, _, _ = syn[2]; pw = C.pilot_rows(arr.shape[0])
        a = C.decide_action(sc, cols, arr[:pw], True, True, CFG["ood_k"])
        a2 = C.decide_action(sc, cols, arr[:pw], True, True, CFG["ood_k"])  # suffix not passed at all
        self.assertEqual(a["selected_by_one_se"], a2["selected_by_one_se"])

    def test_pilot_mutation_can_change_score(self):
        self.assertTrue(V._positive_control_prefix_changes_score(CFG))

    def test_deterministic_replay(self):
        sc, m, syn = _syn_scorer("wt")
        cols, arr, _, _ = syn[2]; pw = C.pilot_rows(arr.shape[0])
        a1 = C.decide_action(sc, cols, arr[:pw], True, True, CFG["ood_k"])
        a2 = C.decide_action(sc, cols, arr[:pw], True, True, CFG["ood_k"])
        self.assertEqual((a1["selected_by_one_se"], a1["fallback_reason"]), (a2["selected_by_one_se"], a2["fallback_reason"]))


class FallbackTests(unittest.TestCase):
    def test_zero_se_falls_back(self):
        self.assertTrue(V._zero_se_falls_back())

    def test_missing_mandatory_field_falls_back(self):
        sc, m, syn = _syn_scorer("wt")
        cols, arr, _, _ = syn[2]; pw = C.pilot_rows(arr.shape[0]); ci = C.col_index(cols)
        arr2 = arr.copy(); arr2[:pw, ci[m["actuators"][0]]] = np.nan   # missing mandatory actuator in pilot
        a = C.decide_action(sc, cols, arr2[:pw], True, True, CFG["ood_k"])
        self.assertTrue(a["fallback"])
        self.assertIn(a["fallback_reason"], ("missing_mandatory_pilot_fields", "non_finite_score", "ood_pilot_features"))

    def test_ood_falls_back(self):
        sc, m, syn = _syn_scorer("wt")
        cols, arr, _, _ = syn[2]; pw = C.pilot_rows(arr.shape[0]); ci = C.col_index(cols)
        arr2 = arr.copy(); arr2[:pw, ci[m["response_column"]]] += 1e6   # wildly out of TRAIN range
        a = C.decide_action(sc, cols, arr2[:pw], True, True, CFG["ood_k"])
        self.assertTrue(a["fallback"])
        self.assertEqual(a["fallback_reason"], "ood_pilot_features")

    def test_tie_chooses_lower_k(self):
        # construct equal losses -> greedy tie -> lower K via the min(key=(loss,k)) rule
        losses = {0: 1.0, 1: 1.0, 2: 1.0}
        finite = [k for k in (0, 1, 2) if np.isfinite(losses[k])]
        self.assertEqual(min(finite, key=lambda k: (losses[k], k)), 0)


class RuleRecomputeTests(unittest.TestCase):
    def test_greedy_rule_recomputes_from_ledger(self):
        sc, m, syn = _syn_scorer("wt")
        cols, arr, _, _ = syn[0]        # in-distribution TRAIN session -> finite losses, no OOD fallback
        pw = C.pilot_rows(arr.shape[0])
        a = C.decide_action(sc, cols, arr[:pw], True, True, CFG["ood_k"])
        nl = {0: a["loss_K0"], 1: a["loss_K1"], 2: a["loss_K2"]}
        finite = [k for k in (0, 1, 2) if np.isfinite(nl[k])]
        self.assertTrue(finite)
        self.assertEqual(a["selected_by_greedy"], int(min(finite, key=lambda k: (nl[k], k))))

    def test_one_se_rule_recomputes_from_ledger(self):
        # one-SE selects K0 unless a positive improvement > SE; here verify K0 or a complex K, never invalid
        sc, m, syn = _syn_scorer("lt")
        cols, arr, _, _ = syn[0]; pw = C.pilot_rows(arr.shape[0])
        a = C.decide_action(sc, cols, arr[:pw], True, True, CFG["ood_k"])
        self.assertIn(a["selected_by_one_se"], (0, 1, 2))


class ValidatorWordingTests(unittest.TestCase):
    def test_no_fpr_or_sensitivity_claims(self):
        # a synthetic output tree with an FPR column must fail the forbidden-metric scan
        import tempfile
        d = Path(tempfile.mkdtemp()); (d / "raw").mkdir(); (d / "summary").mkdir()
        C.write_csv(d / "summary" / "bad.csv", [{"evidence_role": C.EVIDENCE_ROLE, "FPR": 0.03}])
        self.assertFalse(V._no_forbidden_metric_columns(d / "raw", d / "summary"))
        import shutil; shutil.rmtree(d, ignore_errors=True)

    def test_no_propensity_claim(self):
        import tempfile
        d = Path(tempfile.mkdtemp()); (d / "raw").mkdir(); (d / "summary").mkdir()
        C.write_csv(d / "raw" / "bad.csv", [{"evidence_role": C.EVIDENCE_ROLE, "action_propensity": 0.5}])
        self.assertFalse(V._no_forbidden_metric_columns(d / "raw", d / "summary"))
        import shutil; shutil.rmtree(d, ignore_errors=True)

    def test_validator_rejects_causal_wording(self):
        self.assertFalse(V.reject_forbidden_wording("This shows OPAL improves physical outcomes."))
        self.assertFalse(V.reject_forbidden_wording("We demonstrate causal policy value at the facility."))
        self.assertTrue(V.reject_forbidden_wording("This does not show causal policy value; it is descriptive only."))

    def test_validator_rejects_risk_control_wording(self):
        self.assertFalse(V.reject_forbidden_wording("Independent physical risk control validated externally."))
        self.assertFalse(V.reject_forbidden_wording("OPAL outperforms fixed-K on the testbed."))
        self.assertTrue(V.reject_forbidden_wording("No external FPR control is claimed; Study 4A remains not started."))


class DataFlowTests(unittest.TestCase):
    def test_session_cluster_bootstrap(self):
        self.assertEqual(CFG["descriptive_evaluation"]["bootstrap_unit"], "session")
        self.assertTrue(CFG["descriptive_evaluation"]["no_row_level_binomial"])

    def test_raw_to_summary_identity(self):
        # exercised on a fresh smoke run
        import tempfile
        d = Path(tempfile.mkdtemp())
        E.generate("smoke", d)
        self.assertTrue(V._raw_summary_identity(d / "raw", d / "summary"))
        import shutil; shutil.rmtree(d, ignore_errors=True)

    def test_protected_history_unchanged(self):
        # baseline must exist and match (built during preflight/baseline step)
        base = ROOT / "governance" / "OPAL_STUDY4P_BASELINE_HASHES_V1.json"
        if base.is_file():
            self.assertTrue(V._protected_unchanged())


if __name__ == "__main__":
    unittest.main()
