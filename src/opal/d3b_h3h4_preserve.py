"""OPAL-S / G3-D3B: preserve + hash the H3-calibration-omitted full development run.

The completed run at outputs/opal_s_g3_d3b_development generated, reduced and validated, but its
diagnostic threshold was selected with only H1 and H2 in the eligibility rule — the frozen primary
endpoint H3 (nonactionable safe abstention) never entered calibration. Its F1 result is therefore an
implementation-contract artefact, not a compliant algorithmic result. It is preserved byte-for-byte
(never deleted or overwritten) and hashed into an append-only manifest.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs" / "opal_s_g3_d3b_development"
MANIFEST = ROOT / "governance" / "D3B_INVALID_IMPLEMENTATION_H3_CALIBRATION_OMITTED_MANIFEST.json"

INVALIDITY_REASONS = [
    "H3 (nonactionable safe abstention >= 0.95) is a FROZEN primary endpoint but was NOT part of the "
    "diagnostic threshold eligibility rule in d3b_diagnostic.calibrate (signature took only S_min and "
    "Sp_min); generate_d3b never passed abstention_min",
    "the selected threshold therefore guarantees only H1 sensitivity and H2 specificity",
    "consequently the observed H3 false-activation rate on LATENT_POSITIVE_NONACTIONABLE cells cannot "
    "be interpreted as a compliant algorithmic result — it is an implementation-contract artefact",
    "the H3 failure mechanically shrank the actually-K0-routed cohort (cells wrongly activated were not "
    "routed to K0), collapsing the H4 analysis population",
    "achieved K0-routed n = 5898 is below the frozen H4 requirement of 10208 (validator "
    "45_dev_power_met = FAIL)",
    "the original F1 table must NOT be used for any paper claim",
]


def _hash_tree(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[str(p.relative_to(root))] = {
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "size": st.st_size,
                "schema": p.suffix.lstrip("."),
                "created_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
            }
    return out


def _key_artifacts():
    keys = {
        "development_frozen": "reports/development_frozen.json",
        "diagnostic_candidate_ledger": "raw/diagnostic_candidate_ledger.csv",
        "diagnostic_decision_ledger": "raw/diagnostic_decision_ledger.csv",
        "primary_holm_family": "summaries/08_primary_holm_family.csv",
        "validation_report": "reports/d3b_validation.json",
        "diagnostic_oc": "summaries/03_diagnostic_oc.csv",
    }
    out = {}
    for k, rel in keys.items():
        p = RUN / rel
        out[k] = {"path": rel, "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None}
    return out


def _observed_results():
    oc = {r["endpoint"]: r for r in csv.DictReader(open(RUN / "summaries" / "03_diagnostic_oc.csv"))}
    fam = list(csv.DictReader(open(RUN / "summaries" / "08_primary_holm_family.csv")))
    val = json.loads((RUN / "reports" / "d3b_validation.json").read_text())
    ev = list(csv.DictReader(open(RUN / "raw" / "evaluation_cell_ledger.csv")))
    k0n = sum(1 for r in ev if str(r.get("routed_to_K0")) == "1")
    return {"H1": f'{oc["H1_actionable_sensitivity"]["count"]}/{oc["H1_actionable_sensitivity"]["n"]}',
            "H2": f'{oc["H2_latent_null_specificity"]["count"]}/{oc["H2_latent_null_specificity"]["n"]}',
            "H3": f'{oc["H3_nonactionable_abstention"]["count"]}/{oc["H3_nonactionable_abstention"]["n"]}',
            "actual_K0_routed_n": k0n, "required_H4_n": 10208,
            "F1": {r["member"]: r["status"] for r in fam},
            "validation_status": val["status"], "validation_failed": val["failed"]}


def build_manifest() -> dict:
    if not RUN.is_dir():
        raise SystemExit(f"REFUSED: original run not found at {RUN}")
    files = _hash_tree(RUN)
    return {
        "schema": "D3B_INVALID_IMPLEMENTATION_H3_CALIBRATION_OMITTED_MANIFEST_V1",
        "append_only": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "D3B_H3_H4_IMPLEMENTATION_AND_POWER_CORRIGENDUM_V1",
        "author_approval_status": "AUTHOR_APPROVED_NOT_SIGNED",
        "preserved_directory": str(RUN.relative_to(ROOT)),
        "preserved_file_count": len(files),
        "status": "D3B_INVALID_IMPLEMENTATION_H3_CALIBRATION_OMITTED",
        "scientific_evidence_eligible": False,
        "development_result_interpretation": "PROHIBITED",
        "generation_complete": True,
        "reduction_complete": True,
        "validation_status": "FAIL",
        "evaluation_outcomes_seen": True,
        "invalidity_reasons": INVALIDITY_REASONS,
        "observed_results_for_the_record": _observed_results(),
        "key_artifact_hashes": _key_artifacts(),
        "must_not_be_deleted_overwritten_or_rerun": True,
        "permitted_uses": ["preservation manifest", "evidence that the prior implementation failed",
                           "canonical seed provenance for the corrective replay",
                           "confirming evaluation files did NOT participate in corrected calibration"],
        "superseded_by": "outputs/opal_s_g3_d3b_development_corrective_h3h4_v1 (not yet run)",
        "per_file_sha256": files,
    }


def preserve() -> dict:
    new = build_manifest()
    if MANIFEST.is_file():
        prev = json.loads(MANIFEST.read_text())
        if prev.get("per_file_sha256") != new["per_file_sha256"]:
            raise SystemExit("REFUSED: original run bytes changed since the append-only manifest was written")
        return prev
    MANIFEST.write_text(json.dumps(new, indent=2))
    return new


def verify():
    if not MANIFEST.is_file():
        return False, ["manifest missing"]
    rec = json.loads(MANIFEST.read_text()).get("per_file_sha256", {})
    cur = _hash_tree(RUN) if RUN.is_dir() else {}
    drift = [r for r, m in rec.items() if cur.get(r, {}).get("sha256") != m["sha256"]]
    return (not drift), drift


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["preserve", "verify"])
    a = ap.parse_args()
    if a.mode == "preserve":
        m = preserve()
        print(json.dumps({"manifest": str(MANIFEST.relative_to(ROOT)), "files": m["preserved_file_count"],
                          "status": m["status"], "observed": m["observed_results_for_the_record"]}, indent=2))
        return 0
    ok, drift = verify(); print(json.dumps({"original_run_intact": ok, "drift": drift[:10]}, indent=2))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
