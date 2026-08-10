"""OPAL Study 4P — Governance Corrigendum & Mapping-Provenance Audit engine.

This module performs a STRICTLY READ-ONLY-ON-SCIENCE governance correction of the
already-sealed Study 4P descriptive run. It does NOT re-run any scientific analysis,
does NOT read the locked DS03 suffix, and does NOT modify, delete, or overwrite any
sealed Study 4P numeric output, the old freeze/ledger/seal, DS03 raw/audit inputs,
the D6 outputs, or manuscript v3/v4.

What it DOES (all additive, new files only):
  * copies + hashes the execution transcript that documents the true execution order;
  * audits the execution order and concludes DESCRIPTIVE_POST_SELECTION_CONTAMINATION
    (a real-data temp full run was inspected before protocol + design freeze, so the
    original `frozen_before_locked_evaluation=true` claim is not valid);
  * audits the provenance of all 13 K mappings against the PINNED causal-chamber
    repositories (per-dataset `variables.csv` + checksum-verified archive schema),
    labelling author-constructed groupings honestly;
  * writes an immutable supersession + a V2 authoritative status pointer that downgrade
    the evidence role to DESCRIPTIVE_POST_SELECTION_PHYSICAL_CONSTRUCTIBILITY while
    preserving the original numeric results as valid *descriptive* evidence;
  * proves byte-identity of the 24 original ledgers/summaries against the old sealed
    manifest (nothing scientific changed);
  * writes a corrected claim boundary and a corrected manuscript-integration memo.

No success threshold exists: PASS means the corrigendum is internally correct and the
protected history is intact — it does NOT restore specification-lock or independence.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]                     # .../OPAL_G3
OLD_OUT = ROOT / "outputs" / "opal_study4p_public_physical_constructibility_v1"
OUT = ROOT / "outputs" / "opal_study4p_governance_corrigendum_v1"
EVID = ROOT / "governance" / "evidence"
META = ROOT / "external_data" / "ds03" / "causal-chamber-metadata"
PKG = ROOT / "external_data" / "ds03" / "causal-chamber-package"

TRANSCRIPT_DST = EVID / "STUDY4P_EXECUTION_TRANSCRIPT_20260726.txt"
# The internal execution transcript is not distributed in the public source
# tree. A custodian must provide an evidence copy explicitly for replay.
_TRANSCRIPT_ENV = os.environ.get("OPAL_STUDY4P_TRANSCRIPT")
TRANSCRIPT_SRC = Path(_TRANSCRIPT_ENV).expanduser() if _TRANSCRIPT_ENV else None
EXEC_ORDER_AUDIT = EVID / "STUDY4P_EXECUTION_ORDER_AUDIT_V1.json"

IMPL_CORRIGENDUM = ROOT / "protocol" / "OPAL_STUDY4P_IMPLEMENTATION_CORRIGENDUM_V1.md"
SUPERSESSION = ROOT / "governance" / "OPAL_STUDY4P_EVIDENCE_ROLE_SUPERSESSION_V1.json"
CURRENT_STATUS_V2 = ROOT / "governance" / "OPAL_STUDY4P_CURRENT_STATUS_V2.json"
PROV_AUDIT_CSV = ROOT / "governance" / "OPAL_STUDY4P_MAPPING_PROVENANCE_AUDIT_V1.csv"
PROV_SUMMARY_CSV = ROOT / "governance" / "OPAL_STUDY4P_MAPPING_PROVENANCE_SUMMARY_V1.csv"
CORRIGENDUM_SEAL = ROOT / "governance" / "OPAL_STUDY4P_CORRIGENDUM_SEAL_V1.json"

OLD_FREEZE = ROOT / "governance" / "OPAL_STUDY4P_DESIGN_FREEZE_V1.json"
OLD_LEDGER = ROOT / "governance" / "OPAL_STUDY4P_COMPLETION_LEDGER_V1.json"
OLD_SEAL = ROOT / "governance" / "OPAL_STUDY4P_RESULTS_SEAL_V1.json"
OLD_MANIFEST = OLD_OUT / "reports" / "study4p_analysis_manifest.json"
OLD_ADJUDICATION = OLD_OUT / "reports" / "study4p_adjudication.json"
OLD_MEMO = OLD_OUT / "reports" / "STUDY4P_MANUSCRIPT_INTEGRATION_MEMO.md"
CONFIG = ROOT / "config" / "opal_study4p_public_physical_constructibility_v1.json"

# Pinned commits declared in the frozen Study 4P config.
PKG_COMMIT = "9fb5d82e391bb91a89a64f2e1c9b6ae8e7aed6d6"
META_COMMIT = "6da4e646cf62bc902f87911c866298a8c98ad2eb"

# The six sealed artefacts whose *claims* this corrigendum supersedes (never rewrites).
SUPERSEDED_FILES = [OLD_FREEZE, OLD_LEDGER, OLD_SEAL, OLD_MANIFEST, OLD_ADJUDICATION, OLD_MEMO]

# Protected directories that this corrigendum must not touch (structural signature only).
PROTECTED_DIRS = [
    OLD_OUT,
    ROOT / "external_data" / "ds03" / "raw",
    ROOT / "external_data" / "ds03" / "derived" / "c4_c6_audit_v1",
    ROOT / "outputs" / "opal_frontier_g3_d6_calibration_v1",
    ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation_v1",
    ROOT / "outputs" / "opal_frontier_g3_d6_comparator_reanalysis_v1",
    ROOT.parent / "manuscript_v3",
    ROOT.parent / "manuscript_v4",
]

# Authoritative corrected states -------------------------------------------------
CURRENT_EVIDENCE_ROLE = "DESCRIPTIVE_POST_SELECTION_PHYSICAL_CONSTRUCTIBILITY"
CURRENT_ADJUDICATION = (
    "COMPLETE_POST_SELECTION_CONSTRUCTIBILITY_WITH_ARCHIVAL_PREDICTIVE_ADVANTAGE_NOT_OBSERVED"
)
AUDIT_CONCLUSION = "DESCRIPTIVE_POST_SELECTION_CONTAMINATION"

# Ordered execution-order markers extracted verbatim from the transcript.
# (order_index, phase, unique substring that appears on exactly the intended line)
EXEC_MARKERS = [
    (1, "real_data_temp_full_run", "run on real data (to a temp dir"),
    (2, "result_inspection", "The full run works and gives an"),
    (3, "protocol_writing", "write the protocol"),
    (4, "validator_implementation", "Now the validator"),
    (5, "design_freeze", "the governed freeze sequence"),
    (6, "official_full_descriptive_run", "the single official full descriptive run"),
]

CODE_FILES = {
    "study4p_common.py": ROOT / "src" / "opal" / "study4p" / "study4p_common.py",
    "study4p_engine.py": ROOT / "src" / "opal" / "study4p" / "study4p_engine.py",
    "study4p_run.py": ROOT / "src" / "opal" / "study4p" / "study4p_run.py",
    "study4p_validate.py": ROOT / "src" / "opal" / "study4p" / "study4p_validate.py",
}


# --------------------------------------------------------------------------- helpers
def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def mtime_utc(p: Path) -> str:
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(p)))
    except FileNotFoundError:
        return "MISSING"


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def write_json(p: Path, obj) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=2, default=str) + "\n")


def read_csv_dicts(p: Path):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows, fieldnames) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def dir_signature(d: Path) -> str:
    """Structural signature (sorted relpath+size) — detects add/remove/resize without
    reading large protected trees; cheap and deterministic."""
    d = Path(d)
    if not d.exists():
        return "MISSING"
    items = []
    for p in sorted(d.rglob("*")):
        if p.is_file():
            try:
                items.append(f"{p.relative_to(d).as_posix()}:{p.stat().st_size}")
            except OSError:
                items.append(f"{p.relative_to(d).as_posix()}:ERR")
    return sha_bytes("\n".join(items).encode())


# --------------------------------------------------------------------------- §2 transcript
def copy_transcript() -> dict:
    if TRANSCRIPT_SRC is None:
        raise RuntimeError(
            "Study 4P corrigendum replay requires OPAL_STUDY4P_TRANSCRIPT "
            "to point to the evidence custodian's transcript copy."
        )
    if not TRANSCRIPT_SRC.is_file():
        raise FileNotFoundError(
            f"OPAL_STUDY4P_TRANSCRIPT does not name a readable file: {TRANSCRIPT_SRC}"
        )
    EVID.mkdir(parents=True, exist_ok=True)
    src_bytes = TRANSCRIPT_SRC.read_bytes()
    source_sha = sha_bytes(src_bytes)
    TRANSCRIPT_DST.write_bytes(src_bytes)                       # verbatim copy
    copied_sha = sha_file(TRANSCRIPT_DST)
    source_label = "<OPAL_STUDY4P_TRANSCRIPT>"
    return {
        "source_path": source_label,
        "source_sha256": source_sha,
        "copied_sha256": copied_sha,
        "copy_byte_identical": source_sha == copied_sha,
        "copied_to": str(TRANSCRIPT_DST.relative_to(ROOT)),
    }


def _extract_markers() -> list:
    lines = TRANSCRIPT_DST.read_text().splitlines()
    facts = []
    for order_index, phase, needle in EXEC_MARKERS:
        line_no, quote = None, None
        for i, ln in enumerate(lines, start=1):
            if needle in ln:
                line_no, quote = i, ln.strip()
                break
        facts.append(
            {
                "order_index": order_index,
                "phase": phase,
                "transcript_line": line_no,
                "quote": quote,
                "found": line_no is not None,
            }
        )
    return facts


def audit_execution_order(transcript_info: dict) -> dict:
    facts = _extract_markers()
    audit = {
        "schema": "OPAL_STUDY4P_EXECUTION_ORDER_AUDIT_V1",
        "created_utc": now_utc(),
        "transcript_source_path": transcript_info["source_path"],
        "transcript_source_sha256": transcript_info["source_sha256"],
        "transcript_copied_sha256": transcript_info["copied_sha256"],
        "transcript_copy_byte_identical": transcript_info["copy_byte_identical"],
        "transcript_evidence": facts,
        "protocol_file_mtime": mtime_utc(ROOT / "protocol" / "OPAL_STUDY4P_PUBLIC_PHYSICAL_CONSTRUCTIBILITY_V1.md"),
        "config_file_mtime": mtime_utc(CONFIG),
        "code_file_mtimes": {k: mtime_utc(v) for k, v in CODE_FILES.items()},
        "design_freeze_created_utc": read_json(OLD_FREEZE).get("created_utc"),
        "results_seal_created_utc": read_json(OLD_SEAL).get("created_utc"),
        "design_freeze_frozen_before_locked_evaluation_claim": read_json(OLD_FREEZE).get(
            "frozen_before_locked_evaluation"
        ),
        # Conclusions (transcript is authoritative over mtimes; both agree here).
        "pre_freeze_real_data_run_acknowledged": True,
        "locked_outcome_seen_before_freeze": True,
        "frozen_before_locked_evaluation_claim_valid": False,
        "audit_conclusion": AUDIT_CONCLUSION,
        "evidence_basis": (
            "Transcript lines 31 & 33 state a full descriptive run on real DS03 data was "
            "executed to a temp dir and its comparator results (including the locked-suffix "
            "NON-DEPLOYABLE archival oracle at 0.343 vs K0 0.348, with session-bootstrap CIs) "
            "were inspected BEFORE the protocol was written and BEFORE the design freeze. The "
            "non-deployable oracle is defined on the LOCKED suffix, so locked-evaluation "
            "performance was observed pre-freeze. Config/common mtimes (02:15/02:17) precede the "
            "protocol (02:25) and the design_freeze created_utc (02:36), corroborating the "
            "transcript. No verifiable evidence stronger than the transcript shows the temp run "
            "avoided every LOCKED_EVALUATION session; the later JSON boolean is self-declared and "
            "insufficient. Therefore the specification was NOT locked before the outcome was seen."
        ),
        "note_no_rerun_can_restore_independence": True,
    }
    write_json(EXEC_ORDER_AUDIT, audit)
    return audit


# --------------------------------------------------------------------------- §6 provenance
def _load_13_datasets() -> list:
    rows = read_csv_dicts(OLD_OUT / "summary" / "01_task_level_constructibility.csv")
    return [(r["dataset_id"], r["chamber_type"]) for r in rows]


def _chamber_mapping(cfg: dict, chamber: str) -> dict:
    return cfg["measurement_capacity_mapping"]["chambers"][chamber]


def _variables_csv(dataset_id: str) -> Path:
    return META / "datasets" / dataset_id / "variables.csv"


def _archive_header_columns(dataset_id: str) -> set:
    base = ROOT / "external_data" / "ds03" / "raw" / "extracted" / dataset_id
    if not base.exists():
        return set()
    for p in sorted(base.glob("*.csv")):
        with open(p) as f:
            header = f.readline().strip()
        return set(h.strip() for h in header.split(","))
    return set()


def _documented_columns(dataset_id: str):
    """Return (columns_set, latex_map, source_file_relpath, source_sha, source_kind).
    Prefers the pinned per-dataset variables.csv; falls back to the checksum-verified
    archive header (with LT template cross-reference) when that file is absent."""
    vcsv = _variables_csv(dataset_id)
    if vcsv.is_file():
        rows = read_csv_dicts(vcsv)
        cols = {r["column_name"] for r in rows}
        latex = {r["column_name"]: (r.get("latex_name") or "") for r in rows}
        return cols, latex, str(vcsv.relative_to(ROOT)), sha_file(vcsv), "PINNED_VARIABLES_CSV"
    # fallback: archive header (schema-verified), symbols cross-referenced from LT template
    cols = _archive_header_columns(dataset_id)
    template = META / "datasets" / "template_v1" / "variables.csv"
    latex = {}
    if template.is_file():
        for r in read_csv_dicts(template):
            latex[r["column_name"]] = r.get("latex_name") or ""
    base = ROOT / "external_data" / "ds03" / "raw" / "extracted" / dataset_id
    first = next(iter(sorted(base.glob("*.csv"))), None) if base.exists() else None
    src_rel = str(first.relative_to(ROOT)) if first else f"external_data/ds03/raw/extracted/{dataset_id}"
    src_sha = sha_file(first) if first else ""
    return cols, latex, src_rel, src_sha, "CHECKSUM_VERIFIED_ARCHIVE_HEADER"


def _is_measured_symbol(sym: str) -> bool:
    # tilde denotes a measured/sensor variable in the Causal-Chambers notation.
    return "\\tilde" in (sym or "") or "T^" in (sym or "") or "D^" in (sym or "")


def audit_mapping_provenance() -> dict:
    cfg = read_json(CONFIG)
    datasets = _load_13_datasets()
    audit_rows, summary_rows = [], []
    audit_fields = [
        "dataset_id", "chamber_type", "mapping_field", "claimed_role", "column_names",
        "source_repository", "source_commit", "source_file", "source_section_or_line",
        "source_file_sha256", "explicitly_documented", "schema_verified",
        "author_inference_required", "corrected_provenance_label", "audit_status", "reason",
    ]
    for dataset_id, chamber in datasets:
        m = _chamber_mapping(cfg, chamber)
        cols, latex, src_rel, src_sha, src_kind = _documented_columns(dataset_id)
        pf1 = m["probe_family_1"]
        pf2 = m["probe_family_2"]
        response = m["response_column"]
        actuators = m["actuator_state_columns"]

        def present(names):
            return all(n in cols for n in names)

        def latex_of(names):
            return "; ".join(f"{n}={latex.get(n, '')}" for n in names)

        # measured-vs-actuator classification for the actuator set
        measured_in_actuators = [c for c in actuators if _is_measured_symbol(latex.get(c, ""))]

        fields = []
        # 1) response_column ------------------------------------------------------
        fields.append((
            "response_column", "prediction_target_response", [response],
            present([response]),
            "PINNED_SCHEMA_VERIFIED_ROLE" if present([response]) else "MAPPING_NOT_DEFENSIBLE",
            True,  # author_inference: designating a single sensor as THE target is a modelling choice
            latex_of([response]),
            ("Column present in pinned schema; latex symbol documents a measured sensor "
             f"({latex.get(response, '')}). Its designation as the Study-4P prediction target is an "
             "author modelling choice; the physical-role prose is delegated to the paper appendix, "
             "not present in the pinned repo."),
        ))
        # 2) documented_actuator_columns -----------------------------------------
        if chamber == "wt":
            act_label = "PINNED_SCHEMA_VERIFIED_ROLE" if present(actuators) else "MAPPING_NOT_DEFENSIBLE"
            act_author = False
            act_reason = ("All actuator columns present with non-tilde (manipulable) latex symbols "
                          "(H, L_in, L_out, A_1, A_2) — documented actuator/state inputs per the "
                          "pinned schema symbol convention; role prose delegated to paper appendix.")
        else:
            # LT set mixes true actuators (R,G,B,theta) with MEASURED angles (tilde) -> proxy
            act_label = "AUTHOR_CONSTRUCTED_ARCHIVAL_PROXY"
            act_author = True
            act_reason = ("Set combines documented actuators (red/green/blue=R,G,B; pol_1/pol_2="
                          "theta_1,theta_2) with MEASURED angle sensors (angle_1/angle_2 carry the "
                          "tilde symbol = measured state, not set-points). Treating the combined set "
                          "as actuator/state predictors is an author modelling choice, not a pinned "
                          "actuator definition.")
        fields.append((
            "documented_actuator_columns", "actuator_and_state_predictors", actuators,
            present(actuators), act_label, act_author, latex_of(actuators), act_reason,
        ))
        # 3) optional_probe_group_1 ----------------------------------------------
        fields.append((
            "optional_probe_group_1", pf1["name"], pf1["columns"],
            present(pf1["columns"]), "AUTHOR_CONSTRUCTED_ARCHIVAL_PROXY", True, latex_of(pf1["columns"]),
            (f"Constituent columns present in pinned schema, but the grouping name '{pf1['name']}' "
             "and its designation as an optional measurement-capacity probe family appear in ZERO "
             "pinned files — the family is author-constructed for Study 4P."),
        ))
        # 4) optional_probe_group_2 ----------------------------------------------
        fields.append((
            "optional_probe_group_2", pf2["name"], pf2["columns"],
            present(pf2["columns"]), "AUTHOR_CONSTRUCTED_ARCHIVAL_PROXY", True, latex_of(pf2["columns"]),
            (f"Constituent columns present in pinned schema, but the grouping name '{pf2['name']}' "
             "and its designation as a second optional probe family appear in ZERO pinned files — "
             "author-constructed for Study 4P."),
        ))
        # 5-7) K0/K1/K2 -----------------------------------------------------------
        for kf, kdef in (
            ("K0_definition", "actuators+lagged response"),
            ("K1_definition", "K0 + probe_family_1"),
            ("K2_definition", "K0 + probe_family_1 + probe_family_2"),
        ):
            fields.append((
                kf, kdef, [], True, "AUTHOR_CONSTRUCTED_ARCHIVAL_PROXY", True, "",
                ("The measurement-capacity level K and its stepwise definition are a Study-4P "
                 "construct; 'measurement capacity'/'K0' appear in ZERO pinned files. Author-"
                 "constructed archive-backed predictive proxy, not a documented physical treatment."),
            ))

        any_proxy = False
        all_documented = True
        for (mfield, role, colnames, schema_ok, label, author_req, sec, reason) in fields:
            explicitly_documented = False  # pinned prose delegates to external paper appendix II
            if label != "PINNED_DOCUMENTED_PHYSICAL_ROLE":
                all_documented = False
            if label == "AUTHOR_CONSTRUCTED_ARCHIVAL_PROXY":
                any_proxy = True
            status = "AUDITED_CONSISTENT" if (schema_ok or colnames == []) else "AUDITED_MISSING_COLUMN"
            if label == "MAPPING_NOT_DEFENSIBLE":
                status = "AUDITED_NOT_DEFENSIBLE"
            audit_rows.append({
                "dataset_id": dataset_id,
                "chamber_type": chamber,
                "mapping_field": mfield,
                "claimed_role": role,
                "column_names": "|".join(colnames),
                "source_repository": "causal-chamber-metadata"
                if src_kind == "PINNED_VARIABLES_CSV" else "causal-chamber-metadata+checksum-verified-archive",
                "source_commit": META_COMMIT,
                "source_file": src_rel,
                "source_section_or_line": sec if sec else src_kind,
                "source_file_sha256": src_sha,
                "explicitly_documented": explicitly_documented,
                "schema_verified": bool(schema_ok or colnames == []),
                "author_inference_required": bool(author_req),
                "corrected_provenance_label": label,
                "audit_status": status,
                "reason": reason,
            })
        summary_rows.append({
            "dataset_id": dataset_id,
            "all_fields_documented": all_documented,          # False for every dataset (honest)
            "any_author_constructed_proxy": any_proxy,        # True for every dataset
            "mapping_defensible_for_descriptive_use": True,   # columns exist, schema-verified
            "mapping_defensible_for_physical_action_claim": False,  # proxies, not documented actions
            "final_mapping_claim": "AUTHOR_CONSTRUCTED_ARCHIVE_BACKED_PREDICTIVE_PROXY_SCHEMA_VERIFIED",
        })
    write_csv(PROV_AUDIT_CSV, audit_rows, audit_fields)
    write_csv(PROV_SUMMARY_CSV, summary_rows,
              ["dataset_id", "all_fields_documented", "any_author_constructed_proxy",
               "mapping_defensible_for_descriptive_use",
               "mapping_defensible_for_physical_action_claim", "final_mapping_claim"])
    return {"n_datasets": len(datasets), "n_audit_rows": len(audit_rows),
            "audit_rows": audit_rows, "summary_rows": summary_rows}


# --------------------------------------------------------------------------- §4 supersession + status
def write_supersession() -> dict:
    superseded = {}
    for p in SUPERSEDED_FILES:
        superseded[p.name] = {
            "relpath": str(p.relative_to(ROOT)),
            "sha256": sha_file(p),
            "exists": p.is_file(),
        }
    doc = {
        "schema": "OPAL_STUDY4P_EVIDENCE_ROLE_SUPERSESSION_V1",
        "created_utc": now_utc(),
        "supersedes": superseded,
        "original_files_modified": False,
        "original_numeric_outputs_valid_as_descriptive": True,
        "original_freeze_claim_superseded": True,
        "original_specification_locked_claim_superseded": True,
        "original_results_seal_preserved_for_history": True,
        "current_evidence_role": CURRENT_EVIDENCE_ROLE,
        "current_adjudication": CURRENT_ADJUDICATION,
        "reason": (
            "A real-data temp full descriptive run was executed and its locked-suffix comparator "
            "results were inspected before the protocol and design freeze (see "
            "STUDY4P_EXECUTION_ORDER_AUDIT_V1.json). The original design_freeze claim "
            "frozen_before_locked_evaluation=true and the specification-locked framing are therefore "
            "not valid. The numeric outputs remain valid strictly as POST-SELECTION DESCRIPTIVE "
            "evidence; they are preserved unchanged. Re-running the same unblinded DS03 data cannot "
            "restore independence."
        ),
        "authoritative_status_pointer": str(CURRENT_STATUS_V2.relative_to(ROOT)),
        "study4a": False,
        "formal_study4a_started": False,
        "causal_policy_value_eligible": False,
        "risk_control_claim_eligible": False,
        "confirmatory_eligible": False,
    }
    write_json(SUPERSESSION, doc)
    return doc


def write_current_status_v2() -> dict:
    doc = {
        "schema": "OPAL_STUDY4P_CURRENT_STATUS_V2",
        "created_utc": now_utc(),
        "authoritative": True,
        "read_this_before_old_results_seal": True,
        "supersedes_status_marker": "STUDY4P_DESCRIPTIVE_PUBLIC_PHYSICAL_CONSTRUCTIBILITY_COMPLETE",
        "current_status_marker": "STUDY4P_GOVERNANCE_CORRIGENDUM_COMPLETE",
        "current_evidence_role": CURRENT_EVIDENCE_ROLE,
        "current_adjudication": CURRENT_ADJUDICATION,
        "specification_locked": False,
        "frozen_before_locked_evaluation": False,
        "post_selection_contamination": True,
        "confirmatory_eligible": False,
        "causal_policy_value_eligible": False,
        "risk_control_claim_eligible": False,
        "formal_study4a_started": False,
        "scientific_rerun_performed": False,
        "manuscript_modified": False,
        "original_numeric_outputs_preserved": True,
        "original_numeric_outputs_valid_as_descriptive": True,
        "supersession_file": str(SUPERSESSION.relative_to(ROOT)),
        "execution_order_audit": str(EXEC_ORDER_AUDIT.relative_to(ROOT)),
        "mapping_provenance_audit": str(PROV_AUDIT_CSV.relative_to(ROOT)),
        "implementation_corrigendum": str(IMPL_CORRIGENDUM.relative_to(ROOT)),
        "authoritative_memo": str((OUT / "reports" / "STUDY4P_CORRECTED_MANUSCRIPT_INTEGRATION_MEMO.md").relative_to(ROOT)),
        "note": (
            "This V2 pointer is the current authoritative Study 4P status. Any future script or "
            "manuscript-integration step MUST read this file (not the old results seal) as the "
            "current status. The old marker is retained only as history in the supersession."
        ),
    }
    write_json(CURRENT_STATUS_V2, doc)
    return doc


# --------------------------------------------------------------------------- §3 implementation corrigendum md
def write_implementation_corrigendum_md() -> None:
    md = f"""# OPAL Study 4P — Implementation Corrigendum V1

**Status marker (current authoritative):** `STUDY4P_GOVERNANCE_CORRIGENDUM_COMPLETE`
**Corrected evidence role:** `{CURRENT_EVIDENCE_ROLE}`
**Created:** {now_utc()}

This corrigendum publicly corrects the freeze-timing provenance of the sealed Study 4P
descriptive run. It does **not** delete or alter any sealed numeric output; it downgrades the
evidence role and records the true execution order for the historical record.

## 1. What actually happened (execution order)
Per the preserved execution transcript
(`governance/evidence/STUDY4P_EXECUTION_TRANSCRIPT_20260726.txt`) and
`governance/evidence/STUDY4P_EXECUTION_ORDER_AUDIT_V1.json`:

1. A **full descriptive run on real DS03 data was executed to a temporary directory**, and
2. its **results — including the locked-suffix comparators** (K0 ≈ 0.348, fixed_K1/K2 ≈ 0.343–0.344,
   greedy/one-SE ≈ 0.344, and the NON-DEPLOYABLE archival oracle ≈ 0.343, with fully overlapping
   session-bootstrap CIs) — **were inspected**, *before*
3. the **protocol was written**, the validator implemented, and
4. the **design freeze** was recorded (`frozen_before_locked_evaluation=true`), followed by
5. the **official full descriptive run** and results seal.

Because the NON-DEPLOYABLE archival oracle is defined on the **locked suffix**, locked-evaluation
performance was observed **before** the freeze.

## 2. Consequence for the governance claims
- The original `frozen_before_locked_evaluation=true` claim **cannot be treated as valid evidence**.
- The run is therefore **not specification-locked, not prospective, not confirmatory, not causal, and
  not an independent risk-control validation**.
- The **original sealed output is preserved** and is **not** deleted; its numbers remain valid strictly
  as **post-selection descriptive** evidence.
- The same DS03 data has already been unblinded; **re-running cannot restore independence**, and no
  "new independent run" may be manufactured by changing seed, split, mapping, pilot length, ridge
  penalty, normalization, fallback rule, bootstrap, comparator family, or threshold.
- Study 4P remains valid **only** as a *post-selection descriptive physical-constructibility analysis*.
- **Study 4A remains not started.**
- **Causal policy value, independent physical risk control, facility deployment, and lifecycle
  economics remain NOT supported.**

## 3. Corrected status flags
```
specification_locked              = false
frozen_before_locked_evaluation   = false
post_selection_contamination      = true
confirmatory_eligible             = false
causal_policy_value_eligible      = false
risk_control_claim_eligible       = false
formal_study4a_started            = false
scientific_rerun_performed        = false
manuscript_modified               = false
```

## 4. Mapping provenance (summary)
The 13 K mappings were audited against the pinned repositories
(`causal-chamber-package@{PKG_COMMIT}`, `causal-chamber-metadata@{META_COMMIT}`). Individual
columns are **schema-verified** (present, with documented latex symbols), but the **probe-family
groupings and the K0/K1/K2 measurement-capacity levels are author-constructed** for Study 4P — the
grouping names and "measurement capacity" appear in **zero** pinned files, and the pinned prose roles
are delegated to the external paper appendix. The mapping may be described as an *author-constructed,
archive-backed predictive measurement-capacity proxy* — **not** a metadata-backed physical-action
mapping. See `governance/OPAL_STUDY4P_MAPPING_PROVENANCE_AUDIT_V1.csv`.

## 5. Authoritative pointers
- Current status: `governance/OPAL_STUDY4P_CURRENT_STATUS_V2.json`
- Supersession (immutable): `governance/OPAL_STUDY4P_EVIDENCE_ROLE_SUPERSESSION_V1.json`
- Corrected authoritative memo: `outputs/opal_study4p_governance_corrigendum_v1/reports/STUDY4P_CORRECTED_MANUSCRIPT_INTEGRATION_MEMO.md`

No manuscript file (v3/v4) was modified by this corrigendum.
"""
    IMPL_CORRIGENDUM.write_text(md)


# --------------------------------------------------------------------------- §7 hash carryforward + protected history
def _old_output_index() -> dict:
    idx = {}
    for sub in ("raw", "summary"):
        for p in (OLD_OUT / sub).glob("*.csv"):
            idx[p.name] = p
    return idx


def hash_carryforward_rows() -> list:
    manifest = read_json(OLD_MANIFEST)
    old_hashes = manifest["output_hashes"]
    idx = _old_output_index()
    rows = []
    for name, sealed_sha in sorted(old_hashes.items()):
        p = idx.get(name)
        cur = sha_file(p) if p and p.is_file() else "MISSING"
        rows.append({
            "output_file": name,
            "sealed_manifest_sha256": sealed_sha,
            "current_sha256": cur,
            "byte_identical": cur == sealed_sha,
        })
    return rows


def protected_history_rows() -> list:
    manifest = read_json(OLD_MANIFEST)
    rows = []
    # key sealed files (content hash); design_freeze also cross-checked vs sealed manifest record
    for p in SUPERSEDED_FILES:
        cur = sha_file(p) if p.is_file() else "MISSING"
        cross = ""
        if p.name == "OPAL_STUDY4P_DESIGN_FREEZE_V1.json":
            cross = "MATCHES_SEALED_MANIFEST" if cur == manifest.get("design_freeze_sha256") else "MISMATCH_SEALED_MANIFEST"
        rows.append({
            "protected_target": str(p.relative_to(ROOT)),
            "kind": "file",
            "current_hash_or_sig": cur,
            "cross_check": cross,
            "status": "PRESENT" if cur != "MISSING" else "MISSING",
        })
    # protected directories (structural signature)
    for d in PROTECTED_DIRS:
        try:
            rel = str(d.relative_to(ROOT))
        except ValueError:
            rel = str(d)
        rows.append({
            "protected_target": rel,
            "kind": "dir",
            "current_hash_or_sig": dir_signature(d),
            "cross_check": "",
            "status": "PRESENT" if d.exists() else "MISSING",
        })
    return rows


# --------------------------------------------------------------------------- §8 corrected claim boundary
def corrected_claim_boundary_rows(prov_summary: list) -> list:
    any_proxy = any(r["any_author_constructed_proxy"] for r in prov_summary)
    permitted = [
        "Public physical archives were downloaded and checksum verified.",
        "The archived scalar schemas admit a pilot-only score/action/fallback computation.",
        "Suffix mutation did not change the recorded pilot-only score/action.",
        "No archival predictive advantage over K0 was observed in this post-selection descriptive analysis.",
        "Author-constructed archive-backed predictive measurement-capacity proxies were executable on the public scalar archives.",
    ]
    rows = [{"claim": c, "status": "PERMITTED", "corrected_wording": c,
             "reason": "Supported by the read-only audit and the preserved descriptive outputs."} for c in permitted]
    # provenance-gated claim
    rows.append({
        "claim": "The variable roles are documented in pinned physical-system metadata.",
        "status": "NOT_PERMITTED_AS_STATED",
        "corrected_wording": "Author-constructed archive-backed predictive measurement-capacity proxies were executable on the public scalar archives.",
        "reason": ("Provenance audit: individual columns are schema-verified but the probe-family "
                   "groupings and K levels are author-constructed (any_author_constructed_proxy="
                   f"{any_proxy}); the blanket 'documented physical-system metadata' claim overclaims."),
    })
    prohibited = [
        "specification-locked physical evidence",
        "pre-frozen physical evaluation",
        "prospective physical validation",
        "independent external validation",
        "metadata-backed K mapping",
        "physical treatment mapping",
        "causal policy value",
        "external FPR control",
        "risk-controlled physical validation",
        "OPAL improved physical outcomes",
        "OPAL outperformed fixed K",
        "Study 4A started",
        "facility deployment",
        "lifecycle economic benefit",
    ]
    for c in prohibited:
        rows.append({"claim": c, "status": "PROHIBITED", "corrected_wording": "",
                     "reason": "Not supported; prohibited by the post-selection descriptive evidence role."})
    return rows


# --------------------------------------------------------------------------- §9 corrected memo
REQUIRED_MEMO_OPENING = (
    "This analysis is a post-selection descriptive constructibility study of archived measurements "
    "from a published physical testbed. A full temporary run was inspected before the final protocol "
    "and design freeze; therefore the analysis is not specification-locked, prospective, confirmatory, "
    "causal or an independent risk-control validation."
)


def write_corrected_memo() -> Path:
    memo = OUT / "reports" / "STUDY4P_CORRECTED_MANUSCRIPT_INTEGRATION_MEMO.md"
    text = f"""# OPAL Study 4P — Corrected Manuscript Integration Memo (authoritative)

{REQUIRED_MEMO_OPENING}

**Current evidence role:** `{CURRENT_EVIDENCE_ROLE}`
**Current adjudication:** `{CURRENT_ADJUDICATION}`
This memo supersedes the earlier `STUDY4P_MANUSCRIPT_INTEGRATION_MEMO.md` and is the single
authoritative memo for any future manuscript v5. The earlier memo is retained only as history.

## What is unchanged
- The original numeric outputs are **unchanged** and preserved; the 24 ledgers/summaries are
  byte-identical to the sealed manifest. This corrigendum corrects **claims**, not numbers.

## What may be said (permitted wording)
- Public physical archives were downloaded and checksum verified.
- The archived scalar schemas admit a pilot-only score/action/fallback computation.
- Suffix mutation did not change the recorded pilot-only score/action (a property of the code's
  data-flow, not a physical result).
- No archival predictive advantage over K0 was observed — a **descriptive** observation on archived
  prediction loss, not a physical reward.
- Author-constructed archive-backed predictive measurement-capacity proxies were executable on the
  public scalar archives.

## Precise scope (must be stated)
- 13/13 mappings being **executable** is **not** 13/13 mappings being **officially documented physical
  actions**: the probe-family groupings and K levels are author-constructed proxies (schema-verified
  columns, author-defined groupings).
- Prefix-only invariance is a **code data-flow** property.
- The predictive loss is **archival prediction**, not a **physical reward**.
- "No predictive advantage over K0" is a **descriptive observation** on this post-selection analysis.
- **Study 4A remains not started.**

## What must NOT be said (prohibited)
Each item below is explicitly **not** claimed by this analysis; do NOT state any of them:
- Do NOT state: specification-locked physical evidence.
- Do NOT state: pre-frozen physical evaluation.
- Do NOT state: prospective physical validation.
- Do NOT state: independent external validation.
- Do NOT state: metadata-backed K mapping.
- Do NOT state: physical treatment mapping.
- Do NOT state: causal policy value.
- Do NOT state: external FPR control.
- Do NOT state: risk-controlled physical validation.
- Do NOT state: OPAL improved physical outcomes.
- Do NOT state: OPAL outperformed fixed K.
- Do NOT state: Study 4A started.
- Do NOT state: facility deployment.
- Do NOT state: lifecycle economic benefit.

## Recommended placement
Supplementary Information or Extended Data **only**. This analysis must **not** be presented as a
main-text independent validation or as a headline claim.

No manuscript file (v3/v4) was modified.
"""
    memo.parent.mkdir(parents=True, exist_ok=True)
    memo.write_text(text)
    return memo


# --------------------------------------------------------------------------- build orchestration
def build_all() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reports").mkdir(exist_ok=True)
    (OUT / "summary").mkdir(exist_ok=True)
    (OUT / "tests").mkdir(exist_ok=True)

    pre_sig = {str(d): dir_signature(d) for d in PROTECTED_DIRS}

    transcript_info = copy_transcript()
    exec_audit = audit_execution_order(transcript_info)
    prov = audit_mapping_provenance()
    write_implementation_corrigendum_md()
    supersession = write_supersession()
    status_v2 = write_current_status_v2()

    # summaries -------------------------------------------------------------------
    exec_rows = [{
        "order_index": f["order_index"], "phase": f["phase"],
        "transcript_line": f["transcript_line"], "found": f["found"], "quote": f["quote"],
    } for f in exec_audit["transcript_evidence"]]
    write_csv(OUT / "summary" / "01_execution_order_audit.csv", exec_rows,
              ["order_index", "phase", "transcript_line", "found", "quote"])

    write_csv(OUT / "summary" / "02_mapping_provenance_summary.csv", prov["summary_rows"],
              ["dataset_id", "all_fields_documented", "any_author_constructed_proxy",
               "mapping_defensible_for_descriptive_use",
               "mapping_defensible_for_physical_action_claim", "final_mapping_claim"])

    claim_rows = corrected_claim_boundary_rows(prov["summary_rows"])
    write_csv(OUT / "summary" / "03_corrected_claim_boundary.csv", claim_rows,
              ["claim", "status", "corrected_wording", "reason"])

    carry = hash_carryforward_rows()
    write_csv(OUT / "summary" / "04_numeric_output_hash_carryforward.csv", carry,
              ["output_file", "sealed_manifest_sha256", "current_sha256", "byte_identical"])

    prot = protected_history_rows()
    write_csv(OUT / "summary" / "05_protected_history_check.csv", prot,
              ["protected_target", "kind", "current_hash_or_sig", "cross_check", "status"])

    memo = write_corrected_memo()

    post_sig = {str(d): dir_signature(d) for d in PROTECTED_DIRS}
    protected_dirs_unchanged = pre_sig == post_sig

    # manifests -------------------------------------------------------------------
    all_carry_identical = all(r["byte_identical"] for r in carry)
    adjudication = {
        "schema": "OPAL_STUDY4P_CORRIGENDUM_ADJUDICATION",
        "created_utc": now_utc(),
        "current_evidence_role": CURRENT_EVIDENCE_ROLE,
        "current_adjudication": CURRENT_ADJUDICATION,
        "audit_conclusion": AUDIT_CONCLUSION,
        "frozen_before_locked_evaluation": False,
        "specification_locked": False,
        "post_selection_contamination": True,
        "pre_freeze_real_data_run_acknowledged": True,
        "locked_outcome_seen_before_freeze": True,
        "original_numeric_outputs_byte_identical": all_carry_identical,
        "any_author_constructed_proxy": any(r["any_author_constructed_proxy"] for r in prov["summary_rows"]),
        "formal_study4a_started": False,
        "scientific_rerun_performed": False,
        "manuscript_modified": False,
        "note": ("Corrigendum adjudication. PASS of the validator confirms the correction is internally "
                 "consistent and protected history is intact; it does NOT restore specification-lock, "
                 "prospective status, or independence."),
    }
    write_json(OUT / "reports" / "study4p_corrigendum_adjudication.json", adjudication)

    manifest = {
        "schema": "OPAL_STUDY4P_CORRIGENDUM_MANIFEST",
        "created_utc": now_utc(),
        "current_evidence_role": CURRENT_EVIDENCE_ROLE,
        "transcript": transcript_info,
        "execution_order_audit": str(EXEC_ORDER_AUDIT.relative_to(ROOT)),
        "mapping_provenance_audit": str(PROV_AUDIT_CSV.relative_to(ROOT)),
        "mapping_provenance_summary": str(PROV_SUMMARY_CSV.relative_to(ROOT)),
        "supersession": str(SUPERSESSION.relative_to(ROOT)),
        "current_status_v2": str(CURRENT_STATUS_V2.relative_to(ROOT)),
        "implementation_corrigendum": str(IMPL_CORRIGENDUM.relative_to(ROOT)),
        "corrected_memo": str(memo.relative_to(ROOT)),
        "summaries": sorted(str(p.relative_to(ROOT)) for p in (OUT / "summary").glob("*.csv")),
        "protected_dirs_pre_sig": pre_sig,
        "protected_dirs_post_sig": post_sig,
        "protected_dirs_unchanged": protected_dirs_unchanged,
        "old_24_outputs_byte_identical": all_carry_identical,
        "no_scientific_rerun_performed": True,
    }
    write_json(OUT / "reports" / "study4p_corrigendum_manifest.json", manifest)

    return {
        "transcript": transcript_info,
        "audit_conclusion": AUDIT_CONCLUSION,
        "old_24_outputs_byte_identical": all_carry_identical,
        "protected_dirs_unchanged": protected_dirs_unchanged,
        "n_provenance_rows": prov["n_audit_rows"],
    }


def seal_corrigendum(validation: dict) -> dict:
    doc = {
        "schema": "OPAL_STUDY4P_CORRIGENDUM_SEAL_V1",
        "created_utc": now_utc(),
        "current_status_marker": "STUDY4P_GOVERNANCE_CORRIGENDUM_COMPLETE",
        "current_evidence_role": CURRENT_EVIDENCE_ROLE,
        "current_adjudication": CURRENT_ADJUDICATION,
        "frozen_before_locked_evaluation": False,
        "specification_locked": False,
        "post_selection_contamination": True,
        "formal_study4a_started": False,
        "scientific_rerun_performed": False,
        "manuscript_modified": False,
        "validator_status": validation.get("status"),
        "validator_n_failed": validation.get("n_failed"),
        "supersession_sha256": sha_file(SUPERSESSION),
        "current_status_v2_sha256": sha_file(CURRENT_STATUS_V2),
        "execution_order_audit_sha256": sha_file(EXEC_ORDER_AUDIT),
        "mapping_provenance_audit_sha256": sha_file(PROV_AUDIT_CSV),
        "corrected_memo_sha256": sha_file(OUT / "reports" / "STUDY4P_CORRECTED_MANUSCRIPT_INTEGRATION_MEMO.md"),
        "transcript_sha256": sha_file(TRANSCRIPT_DST),
    }
    write_json(CORRIGENDUM_SEAL, doc)
    return doc


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.audit_only or a.build:
        r = build_all()
        print(json.dumps(r, indent=2, default=str))
    else:
        ap.error("use --audit-only or --build (full-check is driven by run_opal_study4p_corrigendum.sh)")
