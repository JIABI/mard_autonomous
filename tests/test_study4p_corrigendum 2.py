"""Behavioural tests for the OPAL Study 4P Governance Corrigendum.

These exercise real file content and the validator's real decision logic (including a
mutation test that the validator FAILS when frozen_before_locked_evaluation is claimed true).
No test inspects source code as a string.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "design" / "study4p_corrigendum"))

import corrigendum as CO                      # noqa: E402
import validate_study4p_corrigendum as V      # noqa: E402


def _ensure_built():
    if not (CO.OUT / "reports" / "study4p_corrigendum_manifest.json").is_file():
        CO.build_all()


_ensure_built()


def _audit_rows():
    return CO.read_csv_dicts(CO.PROV_AUDIT_CSV)


# 1
def test_execution_transcript_hash():
    a = CO.read_json(CO.EXEC_ORDER_AUDIT)
    assert a["transcript_source_sha256"] == CO.sha_bytes(CO.TRANSCRIPT_SRC.read_bytes())
    assert CO.sha_file(CO.TRANSCRIPT_DST) == a["transcript_copied_sha256"]


# 2
def test_transcript_acknowledges_prefreeze_full_run():
    a = CO.read_json(CO.EXEC_ORDER_AUDIT)
    assert a["pre_freeze_real_data_run_acknowledged"] is True
    assert a["locked_outcome_seen_before_freeze"] is True
    assert a["audit_conclusion"] == "DESCRIPTIVE_POST_SELECTION_CONTAMINATION"
    assert all(f["found"] for f in a["transcript_evidence"])


# 3
def test_old_freeze_preserved_but_superseded():
    sup = CO.read_json(CO.SUPERSESSION)
    assert CO.OLD_FREEZE.is_file()
    assert sup["supersedes"]["OPAL_STUDY4P_DESIGN_FREEZE_V1.json"]["sha256"] == CO.sha_file(CO.OLD_FREEZE)
    assert sup["original_files_modified"] is False
    assert sup["original_freeze_claim_superseded"] is True


# 4
def test_current_status_false_for_prefreeze_lock():
    s = CO.read_json(CO.CURRENT_STATUS_V2)
    assert s["frozen_before_locked_evaluation"] is False
    assert s["specification_locked"] is False


# 5
def test_post_selection_contamination_true():
    s = CO.read_json(CO.CURRENT_STATUS_V2)
    assert s["post_selection_contamination"] is True


# 6
def test_old_numeric_outputs_unchanged():
    carry = CO.hash_carryforward_rows()
    assert len(carry) == 24
    assert all(r["byte_identical"] for r in carry)


# 7
def test_no_scientific_rerun_created():
    assert not (CO.OUT / "raw").exists()
    man = CO.read_json(CO.OUT / "reports" / "study4p_corrigendum_manifest.json")
    assert man["no_scientific_rerun_performed"] is True


# 8
def test_all_13_mappings_audited():
    rows = _audit_rows()
    assert len({r["dataset_id"] for r in rows}) == 13
    assert len(rows) == 13 * 7


# 9
def test_provenance_source_files_exist():
    rows = _audit_rows()
    for s in {r["source_file"] for r in rows}:
        assert (CO.ROOT / s).is_file(), s


# 10
def test_provenance_commits_match():
    rows = _audit_rows()
    assert V._git_head(CO.META) == CO.META_COMMIT
    assert V._git_head(CO.PKG) == CO.PKG_COMMIT
    assert all(r["source_commit"] == CO.META_COMMIT for r in rows)


# 11
def test_undocumented_grouping_not_called_documented():
    rows = _audit_rows()
    grp = [r for r in rows if r["mapping_field"] in
           ("optional_probe_group_1", "optional_probe_group_2", "K0_definition", "K1_definition", "K2_definition")]
    assert grp
    for r in grp:
        assert r["corrected_provenance_label"] != "PINNED_DOCUMENTED_PHYSICAL_ROLE"
        assert str(r["explicitly_documented"]).lower() == "false"
    # no field anywhere is over-labelled as fully documented physical role
    assert not any(r["corrected_provenance_label"] == "PINNED_DOCUMENTED_PHYSICAL_ROLE" for r in rows)


# 12
def test_author_constructed_proxy_label():
    rows = _audit_rows()
    grp = [r for r in rows if r["mapping_field"] in
           ("optional_probe_group_1", "optional_probe_group_2", "K0_definition", "K1_definition", "K2_definition")]
    assert all(r["corrected_provenance_label"] == "AUTHOR_CONSTRUCTED_ARCHIVAL_PROXY" for r in grp)
    # LT actuator sets (measured angles) are proxies; WT actuator sets are schema-verified
    act = [r for r in rows if r["mapping_field"] == "documented_actuator_columns"]
    lt = [r for r in act if r["chamber_type"] == "lt"]
    wt = [r for r in act if r["chamber_type"] == "wt"]
    assert all(r["corrected_provenance_label"] == "AUTHOR_CONSTRUCTED_ARCHIVAL_PROXY" for r in lt)
    assert all(r["corrected_provenance_label"] == "PINNED_SCHEMA_VERIFIED_ROLE" for r in wt)


def _memo():
    return (CO.OUT / "reports" / "STUDY4P_CORRECTED_MANUSCRIPT_INTEGRATION_MEMO.md").read_text()


# 13
def test_corrected_memo_rejects_specification_locked_claim():
    assert not V._line_has_positive_claim(_memo(), "specification-locked")
    assert "not specification-locked" in _memo().lower()


# 14
def test_corrected_memo_rejects_prospective_claim():
    assert not V._line_has_positive_claim(_memo(), "prospective")
    assert not V._line_has_positive_claim(_memo(), "pre-frozen")


# 15
def test_corrected_memo_rejects_causal_claim():
    assert not V._line_has_positive_claim(_memo(), "causal policy value")


# 16
def test_corrected_memo_rejects_external_risk_control():
    m = _memo()
    assert not V._line_has_positive_claim(m, "external fpr control")
    assert not V._line_has_positive_claim(m, "risk-controlled physical validation")
    assert not V._line_has_positive_claim(m, "independent external validation")


# 17
def test_study4a_remains_false():
    assert CO.read_json(CO.CURRENT_STATUS_V2)["formal_study4a_started"] is False
    assert CO.read_json(CO.SUPERSESSION)["formal_study4a_started"] is False


# 18
def test_manuscript_v3_unchanged():
    man = CO.read_json(CO.OUT / "reports" / "study4p_corrigendum_manifest.json")
    d = CO.ROOT.parent / "manuscript_v3"
    assert man["protected_dirs_post_sig"][str(d)] == CO.dir_signature(d)


# 19
def test_manuscript_v4_unchanged():
    man = CO.read_json(CO.OUT / "reports" / "study4p_corrigendum_manifest.json")
    d = CO.ROOT.parent / "manuscript_v4"
    assert man["protected_dirs_post_sig"][str(d)] == CO.dir_signature(d)


# 20
def test_d6_unchanged():
    man = CO.read_json(CO.OUT / "reports" / "study4p_corrigendum_manifest.json")
    for name in ("opal_frontier_g3_d6_calibration_v1",
                 "opal_frontier_g3_d6_independent_validation_v1",
                 "opal_frontier_g3_d6_comparator_reanalysis_v1"):
        d = CO.ROOT / "outputs" / name
        assert man["protected_dirs_post_sig"][str(d)] == CO.dir_signature(d)


# 21
def test_ds03_raw_unchanged():
    man = CO.read_json(CO.OUT / "reports" / "study4p_corrigendum_manifest.json")
    for d in (CO.ROOT / "external_data" / "ds03" / "raw",
              CO.ROOT / "external_data" / "ds03" / "derived" / "c4_c6_audit_v1"):
        assert man["protected_dirs_post_sig"][str(d)] == CO.dir_signature(d)


# 22
def test_supersession_hashes_old_files():
    sup = CO.read_json(CO.SUPERSESSION)["supersedes"]
    for p in CO.SUPERSEDED_FILES:
        assert p.name in sup
        assert sup[p.name]["sha256"] == CO.sha_file(p)


# 23
def test_current_status_points_to_supersession():
    s = CO.read_json(CO.CURRENT_STATUS_V2)
    assert (CO.ROOT / s["supersession_file"]).is_file()
    assert s["supersession_file"] == str(CO.SUPERSESSION.relative_to(CO.ROOT))
    assert s["read_this_before_old_results_seal"] is True


# 24
def test_corrected_claim_boundary_consistent():
    rows = CO.read_csv_dicts(CO.OUT / "summary" / "03_corrected_claim_boundary.csv")
    by_status = {}
    for r in rows:
        by_status.setdefault(r["status"], []).append(r["claim"])
    assert "Public physical archives were downloaded and checksum verified." in by_status["PERMITTED"]
    assert "causal policy value" in by_status["PROHIBITED"]
    assert "OPAL outperformed fixed K" in by_status["PROHIBITED"]
    # the metadata-backed blanket claim must NOT be permitted
    assert any("documented in pinned physical-system metadata" in c
               for c in by_status.get("NOT_PERMITTED_AS_STATED", []))


# 25 — mutation: validator must FAIL if a status claims frozen_before_locked_evaluation=true
def test_validator_fails_if_freeze_true(tmp_path):
    original = CO.CURRENT_STATUS_V2
    mutated = tmp_path / "MUTATED_STATUS.json"
    doc = CO.read_json(original)
    doc["frozen_before_locked_evaluation"] = True
    doc["post_selection_contamination"] = False
    mutated.write_text(json.dumps(doc))
    try:
        CO.CURRENT_STATUS_V2 = mutated          # repoint module attribute (real file untouched)
        res = V.validate()
        assert res["checks"]["04_frozen_before_locked_false"] is False
        assert res["status"] == "STUDY4P_CORRIGENDUM_VALIDATION_FAILED"
    finally:
        CO.CURRENT_STATUS_V2 = original
    # sanity: the real status is still correct and untouched
    assert CO.read_json(CO.CURRENT_STATUS_V2)["frozen_before_locked_evaluation"] is False
