"""Validator for the OPAL Study 4P Governance Corrigendum (30 checks).

PASS confirms only that the corrigendum is internally correct and the protected history is
intact. It does NOT restore specification-lock, prospective status, or independence.
All checks are behavioural (recompute hashes / re-verify provenance / scan actual file
content); none rely on inspecting source code as strings.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import corrigendum as CO  # same directory; run with cwd on design/study4p_corrigendum or via -m

ROOT = CO.ROOT
OUT = CO.OUT

NEGATION_MARKERS = [
    "not ", " not", "n't", "cannot", "no ", "does not", "must not", "do not",
    "prohibited", "superseded", "retained only", "is not", "are not",
]

MANDATORY_AUDIT_FIELDS = [
    "dataset_id", "chamber_type", "mapping_field", "claimed_role", "source_repository",
    "source_commit", "source_file", "source_file_sha256", "corrected_provenance_label",
    "audit_status", "reason",
]


# ------------------------------------------------------------------ small helpers
def _line_has_positive_claim(text: str, phrase: str) -> bool:
    """True if `phrase` appears on any physical line that lacks a negation marker."""
    phrase = phrase.lower()
    for line in text.lower().splitlines():
        if phrase in line and not any(n in line for n in NEGATION_MARKERS):
            return True
    return False


def _git_head(repo: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return ""


def _documented_cols(dataset_id: str, chamber: str) -> set:
    cols, _latex, _src, _sha, _kind = CO._documented_columns(dataset_id)
    return cols


# ------------------------------------------------------------------ the validator
def validate(out_dir=None) -> dict:
    out = Path(out_dir) if out_dir else OUT
    ch: dict[str, bool] = {}

    exec_audit = CO.read_json(CO.EXEC_ORDER_AUDIT) if CO.EXEC_ORDER_AUDIT.is_file() else {}
    status_v2 = CO.read_json(CO.CURRENT_STATUS_V2) if CO.CURRENT_STATUS_V2.is_file() else {}
    supersession = CO.read_json(CO.SUPERSESSION) if CO.SUPERSESSION.is_file() else {}
    manifest = CO.read_json(out / "reports" / "study4p_corrigendum_manifest.json") if (out / "reports" / "study4p_corrigendum_manifest.json").is_file() else {}
    adjudication = CO.read_json(out / "reports" / "study4p_corrigendum_adjudication.json") if (out / "reports" / "study4p_corrigendum_adjudication.json").is_file() else {}
    old_manifest = CO.read_json(CO.OLD_MANIFEST)
    audit_rows = CO.read_csv_dicts(CO.PROV_AUDIT_CSV) if CO.PROV_AUDIT_CSV.is_file() else []
    memo_path = out / "reports" / "STUDY4P_CORRECTED_MANUSCRIPT_INTEGRATION_MEMO.md"
    memo = memo_path.read_text() if memo_path.is_file() else ""

    # 1) transcript exists and its recorded source hash is correct (recompute source)
    ch["01_transcript_exists_hash_correct"] = (
        CO.TRANSCRIPT_DST.is_file()
        and exec_audit.get("transcript_source_sha256") == CO.sha_bytes(CO.TRANSCRIPT_SRC.read_bytes())
    )
    # 2) transcript copy byte-identical to source
    ch["02_transcript_copy_byte_identical"] = (
        CO.TRANSCRIPT_DST.is_file()
        and CO.sha_file(CO.TRANSCRIPT_DST) == exec_audit.get("transcript_source_sha256")
        and bool(exec_audit.get("transcript_copy_byte_identical"))
    )
    # 3) pre-freeze real-data temp run acknowledged
    ch["03_prefreeze_run_acknowledged"] = (
        exec_audit.get("pre_freeze_real_data_run_acknowledged") is True
        and exec_audit.get("locked_outcome_seen_before_freeze") is True
        and all(f["found"] for f in exec_audit.get("transcript_evidence", [{"found": False}]))
    )
    # 4) frozen_before_locked_evaluation = false (current authoritative status)
    ch["04_frozen_before_locked_false"] = (
        status_v2.get("frozen_before_locked_evaluation") is False
        and exec_audit.get("frozen_before_locked_evaluation_claim_valid") is False
    )
    # 5) post_selection_contamination = true
    ch["05_post_selection_contamination_true"] = (
        status_v2.get("post_selection_contamination") is True
        and exec_audit.get("audit_conclusion") == CO.AUDIT_CONCLUSION
    )
    # 6) old freeze/ledger/seal unmodified (match supersession-recorded shas; freeze cross-checks seal manifest)
    sup = supersession.get("supersedes", {})
    freeze_ok = CO.sha_file(CO.OLD_FREEZE) == sup.get("OPAL_STUDY4P_DESIGN_FREEZE_V1.json", {}).get("sha256")
    ledger_ok = CO.sha_file(CO.OLD_LEDGER) == sup.get("OPAL_STUDY4P_COMPLETION_LEDGER_V1.json", {}).get("sha256")
    seal_ok = CO.sha_file(CO.OLD_SEAL) == sup.get("OPAL_STUDY4P_RESULTS_SEAL_V1.json", {}).get("sha256")
    freeze_vs_manifest = CO.sha_file(CO.OLD_FREEZE) == old_manifest.get("design_freeze_sha256")
    ch["06_old_freeze_ledger_seal_unmodified"] = freeze_ok and ledger_ok and seal_ok and freeze_vs_manifest
    # 7) old scientific outputs unmodified (24 hashes vs sealed manifest) & 8) all byte-identical
    carry = CO.hash_carryforward_rows()
    ch["07_old_scientific_outputs_unmodified"] = len(carry) == 24 and all(r["byte_identical"] for r in carry)
    ch["08_24_outputs_hash_identical"] = ch["07_old_scientific_outputs_unmodified"]
    # 9) no scientific rerun / no new raw scientific ledgers created by the corrigendum
    ch["09_no_scientific_rerun"] = (
        not (out / "raw").exists()
        and manifest.get("no_scientific_rerun_performed") is True
        and adjudication.get("scientific_rerun_performed") is False
        and status_v2.get("scientific_rerun_performed") is False
    )
    # 10) all 13 mappings audited
    audited_datasets = {r["dataset_id"] for r in audit_rows}
    ch["10_all_13_mappings_audited"] = len(audited_datasets) == 13 and len(audit_rows) == 13 * 7
    # 11) every provenance source_file truly exists
    src_files = {r["source_file"] for r in audit_rows}
    ch["11_provenance_source_files_exist"] = bool(src_files) and all((ROOT / s).is_file() for s in src_files)
    # 12) source commit correct (pinned repo HEAD matches recorded commit)
    ch["12_source_commit_matches"] = (
        _git_head(CO.META) == CO.META_COMMIT
        and _git_head(CO.PKG) == CO.PKG_COMMIT
        and all(r["source_commit"] == CO.META_COMMIT for r in audit_rows)
    )
    # 13) source hash correct (recompute each unique source file)
    ch["13_source_hash_correct"] = all(
        CO.sha_file(ROOT / s) == next(r["source_file_sha256"] for r in audit_rows if r["source_file"] == s)
        for s in src_files
    )
    # 14) no fabricated source path/section (relpath resolves under ROOT and inside pinned repos or checksum archive)
    def _legit(s: str) -> bool:
        p = (ROOT / s)
        return p.is_file() and ("causal-chamber-metadata" in s or "raw/extracted" in s)
    ch["14_no_fabricated_source"] = all(_legit(s) for s in src_files)
    # 15) undocumented groupings labelled author-constructed
    grp_rows = [r for r in audit_rows if r["mapping_field"] in
                ("optional_probe_group_1", "optional_probe_group_2", "K0_definition", "K1_definition", "K2_definition")]
    ch["15_groupings_author_constructed"] = bool(grp_rows) and all(
        r["corrected_provenance_label"] == "AUTHOR_CONSTRUCTED_ARCHIVAL_PROXY" for r in grp_rows)
    # 16) mapping failure not hidden: schema_verified flag must match actual column presence
    hidden = []
    for r in audit_rows:
        cols = [c for c in r["column_names"].split("|") if c]
        if not cols:
            continue
        present = _documented_cols(r["dataset_id"], r["chamber_type"])
        actually_present = all(c in present for c in cols)
        claims_verified = (str(r["schema_verified"]).lower() == "true")
        if claims_verified != actually_present:
            hidden.append(f"{r['dataset_id']}/{r['mapping_field']}")
    ch["16_mapping_failure_not_hidden"] = (len(hidden) == 0)
    # 17) memo: no positive 'specification-locked' claim
    ch["17_memo_no_specification_locked_positive"] = (memo != "" and not _line_has_positive_claim(memo, "specification-locked"))
    # 18) memo: no positive 'pre-frozen'/'prospective' claim
    ch["18_memo_no_prefrozen_prospective_positive"] = (
        memo != "" and not _line_has_positive_claim(memo, "pre-frozen")
        and not _line_has_positive_claim(memo, "prospective")
    )
    # 19) memo: no causal/risk-control overclaim
    ch["19_memo_no_causal_riskcontrol_overclaim"] = (
        memo != ""
        and not _line_has_positive_claim(memo, "causal policy value")
        and not _line_has_positive_claim(memo, "external fpr control")
        and not _line_has_positive_claim(memo, "risk-controlled physical validation")
        and not _line_has_positive_claim(memo, "independent external validation")
        and CO.REQUIRED_MEMO_OPENING in memo
    )
    # 20) Study 4A remains false everywhere
    ch["20_study4a_remains_false"] = (
        status_v2.get("formal_study4a_started") is False
        and supersession.get("formal_study4a_started") is False
        and adjudication.get("formal_study4a_started") is False
    )
    # 21/22/23) manuscript v3/v4, D6, DS03 unchanged since build (dir signatures)
    post = manifest.get("protected_dirs_post_sig", {})

    def _sig_ok(d: Path) -> bool:
        return post.get(str(d)) == CO.dir_signature(d)

    mv3 = ROOT.parent / "manuscript_v3"
    mv4 = ROOT.parent / "manuscript_v4"
    ch["21_manuscript_v3_v4_unchanged"] = _sig_ok(mv3) and _sig_ok(mv4)
    d6 = [ROOT / "outputs" / "opal_frontier_g3_d6_calibration_v1",
          ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation_v1",
          ROOT / "outputs" / "opal_frontier_g3_d6_comparator_reanalysis_v1"]
    ch["22_d6_outputs_unchanged"] = all(_sig_ok(x) for x in d6)
    ds03 = [ROOT / "external_data" / "ds03" / "raw",
            ROOT / "external_data" / "ds03" / "derived" / "c4_c6_audit_v1"]
    ch["23_ds03_raw_audit_unchanged"] = all(_sig_ok(x) for x in ds03)
    # 24) old runner/output not overwritten by the corrigendum
    old_runner = ROOT / "run_opal_study4p.sh"
    no_corrig_in_old_out = not any(
        ("corrigendum" in p.name.lower() or "corrected" in p.name.lower() or "supersession" in p.name.lower())
        for p in CO.OLD_OUT.rglob("*") if p.is_file()
    )
    ch["24_old_runner_output_not_overwritten"] = (
        old_runner.is_file() and CO.OLD_MANIFEST.is_file() and OUT != CO.OLD_OUT and no_corrig_in_old_out
    )
    # 25) V2 pointer takes precedence over old seal
    ch["25_v2_pointer_authoritative"] = (
        status_v2.get("authoritative") is True
        and status_v2.get("read_this_before_old_results_seal") is True
        and status_v2.get("current_status_marker") == "STUDY4P_GOVERNANCE_CORRIGENDUM_COMPLETE"
    )
    # 26) no AUTHOR_PENDING anywhere in the corrigendum artefacts
    author_pending = False
    scan_targets = list(out.rglob("*")) + [CO.SUPERSESSION, CO.CURRENT_STATUS_V2, CO.EXEC_ORDER_AUDIT,
                                           CO.PROV_AUDIT_CSV, CO.PROV_SUMMARY_CSV, CO.IMPL_CORRIGENDUM]
    for p in scan_targets:
        if p.is_file() and p.suffix in (".json", ".csv", ".md", ".txt"):
            if "AUTHOR_PENDING" in p.read_text(errors="ignore"):
                author_pending = True
                break
    ch["26_no_author_pending"] = not author_pending
    # 27) no NaN/empty in mandatory audit fields
    def _bad(v):
        return v is None or str(v).strip() == "" or str(v).strip().lower() == "nan"
    ch["27_no_nan_mandatory_fields"] = bool(audit_rows) and all(
        not _bad(r.get(k)) for r in audit_rows for k in MANDATORY_AUDIT_FIELDS)
    # 28) corrected adjudication matches supersession (evidence role + adjudication)
    ch["28_adjudication_matches_supersession"] = (
        adjudication.get("current_evidence_role") == supersession.get("current_evidence_role") == CO.CURRENT_EVIDENCE_ROLE
        and adjudication.get("current_adjudication") == supersession.get("current_adjudication") == CO.CURRENT_ADJUDICATION
    )
    # 29) targeted tests passed (marker written by the runner --full-check)
    marker = out / "tests" / "targeted_tests_result.json"
    if marker.is_file():
        m = CO.read_json(marker)
        ch["29_targeted_tests_pass"] = (m.get("passed") is True and m.get("returncode") == 0)
    else:
        ch["29_targeted_tests_pass"] = False
    # 30) all new reports mutually consistent on the corrected evidence role
    roles = {
        supersession.get("current_evidence_role"),
        status_v2.get("current_evidence_role"),
        adjudication.get("current_evidence_role"),
        manifest.get("current_evidence_role"),
    }
    ch["30_reports_mutually_consistent"] = (roles == {CO.CURRENT_EVIDENCE_ROLE}) and (CO.CURRENT_EVIDENCE_ROLE in memo)

    failed = [k for k, v in ch.items() if not v]
    return {
        "schema": "OPAL_STUDY4P_CORRIGENDUM_VALIDATION",
        "status": "STUDY4P_CORRIGENDUM_VALIDATION_PASS" if not failed else "STUDY4P_CORRIGENDUM_VALIDATION_FAILED",
        "n_checks": len(ch),
        "n_passed": len(ch) - len(failed),
        "n_failed": len(failed),
        "failed": failed,
        "checks": ch,
        "note": "PASS = corrigendum internally correct + protected history intact; does NOT restore lock/independence.",
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = validate(a.out)
    # persist the report alongside the corrigendum outputs
    rep = OUT / "reports" / "study4p_corrigendum_validation_report.json"
    if OUT.exists():
        CO.write_json(rep, r)
    print(json.dumps(r, indent=2, default=str))
    return 0 if r["status"] == "STUDY4P_CORRIGENDUM_VALIDATION_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
