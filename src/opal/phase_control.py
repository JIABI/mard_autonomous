"""OPAL-G3 D2 phase control: power proposal, claim-survival, evidence-package validation.

All commands are fail-closed: they refuse when the required prior-phase output is absent, and
they NEVER edit or freeze a downstream config. A development lock never authorizes IV or
confirmatory; each phase carries its own independent freeze manifest.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .governance import load_config, sha256_file


def _require_dir(p, what):
    p = Path(p)
    if not (p / "reports" / "d2_reduction_summary.json").is_file():
        raise SystemExit(f"REFUSED — {what} output not found at {p} (run the phase first). No files written.")
    return p


def build_power_proposal(config, dev_output):
    """Read the frozen development outputs and PROPOSE (not freeze) IV/confirmatory sizes."""
    cfg = load_config(config); dev = _require_dir(dev_output, "development")
    red = json.loads((dev / "reports" / "d2_reduction_summary.json").read_text())
    inf = cfg["d2_inference"]
    nb = int(red.get("n_in_support_banks", 0))
    # REALIZED between-bank paired-contrast SD from the development run (item G)
    pw = _read_one(dev / "summaries" / "20_power_and_precision_summary.csv")
    realized_sd = {"equal_resource": pw.get("realized_between_bank_sd_equal_resource"),
                   "friction": pw.get("realized_between_bank_sd_friction"),
                   "oracle_regret": pw.get("realized_between_bank_sd_oracle_regret")}
    worst_sd = 0.5
    from statistics import NormalDist
    z_a = NormalDist().inv_cdf(1 - float(inf["familywise_alpha"]) / 2)
    z_b = NormalDist().inv_cdf(float(inf["target_power"]))
    def _n(margin, sd):
        if sd is None or sd != sd or margin <= 0:
            return None
        return math.ceil(((z_a + z_b) * float(sd) / margin) ** 2)
    proposal = {}
    for name, margin, sdkey in (("min_success_difference", float(inf["minimum_success_difference"]), "equal_resource"),
                                ("min_cell_balanced_regret", float(inf["minimum_cell_balanced_regret"]), "oracle_regret")):
        rsd = realized_sd.get(sdkey)
        try:
            rsd = float(rsd)
        except (TypeError, ValueError):
            rsd = None
        proposal[name] = {"margin": margin, "worst_case_pooled_banks": _n(margin, worst_sd),
                          "realized_between_bank_sd": rsd, "realized_variance_pooled_banks": _n(margin, rsd),
                          "finite_sample_note": "t/normal approx with familywise alpha; add attrition allowance before freeze"}
    # SIMULATION-based max-t, cell-balanced power (power_d2) using realized dev SD (never smoke)
    from . import power_d2 as PW
    n_cells = int(inf.get("minimum_registered_cells", 45)); alpha = float(inf["familywise_alpha"])
    fam = inf.get("primary_multiplicity_family_members", []); family_size = max(len(fam), 1)
    margins = {"C2_flexible_vs_hard": (float(inf["minimum_success_difference"]), "greater"),
               "C5_regret_noninferior": (float(inf["minimum_cell_balanced_regret"]), "non_inferior")}
    rsd = {"C2_flexible_vs_hard": realized_sd.get("equal_resource"), "C5_regret_noninferior": realized_sd.get("oracle_regret")}
    try:
        sim = PW.propose({k: float(v) for k, v in rsd.items() if v not in (None, "", "nan")}, margins, n_cells=n_cells,
                         family_size=family_size, alpha=alpha, target_power=float(inf["target_power"]),
                         attrition=0.1, reps=400, seed=int(cfg["seeds"]["development"]))
    except Exception as e:
        sim = {"error": str(e)}
    out = {"status": "PROPOSAL_ONLY", "source_development_output": str(dev),
           "development_config_sha256": sha256_file(config), "development_n_in_support": nb,
           "worst_case_between_bank_sd": worst_sd, "realized_between_bank_sd": realized_sd, "proposed_sizes": proposal,
           "max_t_simulation": {"n_cells": n_cells, "family_size": family_size, "family_id": inf.get("max_t_family_id"),
                                "attrition_allowance": 0.1, "target_power": float(inf["target_power"]), "per_contrast": sim,
                                "method": "simulation_under_registered_cell_structure_and_maxt_decision"},
           "note": "PROPOSAL ONLY. Simulation-based max-t power; attrition included; OOD sized separately at freeze; "
                   "does not edit or freeze IV/confirmatory config; author freezes size + margins BEFORE outcomes.",
           "development_integrity": red.get("integrity_status")}
    (dev / "reports" / "OPAL_D2_IV_CONFIRMATORY_POWER_PROPOSAL.json").write_text(json.dumps(out, indent=2))
    (dev / "reports" / "OPAL_D2_IV_CONFIRMATORY_POWER_REPORT.md").write_text(
        "# OPAL-G3 D2 IV/Confirmatory Power Proposal (PROPOSAL ONLY)\n\n"
        f"- Independent unit: bank; cells: {n_cells} (equal weight); max-t family: {inf.get('max_t_family_id')} "
        f"(size {family_size}); target power {inf['target_power']}; alpha {alpha}; attrition 0.1.\n"
        f"- Worst-case SD proposal + realized-variance proposal reported side by side.\n"
        f"- Simulation (max-t decision procedure, registered cell structure): {json.dumps(sim, indent=2)}\n\n"
        "Smoke variance is NOT used. Margins are author-registered. This report does not edit or freeze any config.\n")
    return out


def build_claim_survival(dev_output, iv_output):
    """Compare development vs IV claim tables keyed by claim_id, preserving the four/five-valued
    status. Refuses if a claim's DEFINITION changed (estimand/comparator/margin/direction/family/
    wording). Survival is governed by registered rules, never by string->bool coercion."""
    dev = _require_dir(dev_output, "development"); iv = _require_dir(iv_output, "internal_validation")
    di = {r["claim_id"]: r for r in _read_all(dev / "summaries" / "21_registered_claim_checks.csv")}
    ii = {r["claim_id"]: r for r in _read_all(iv / "summaries" / "21_registered_claim_checks.csv")}
    DEFN = ("wording", "estimand", "comparator", "margin", "margin_direction", "multiplicity_family")
    definition_changes = []
    rows = []
    for cid in sorted(set(di) | set(ii)):
        d = di.get(cid, {}); i = ii.get(cid, {})
        changed = [k for k in DEFN if cid in di and cid in ii and str(d.get(k)) != str(i.get(k))]
        if changed:
            definition_changes.append({"claim_id": cid, "changed_fields": changed})
        d_status = d.get("status"); i_status = i.get("status")
        # survival: a PRIMARY claim survives iff SUPPORT in both dev and IV (registered rule); other
        # roles carry their status forward without coercing strings to booleans.
        survived = (d_status == "SUPPORT" and i_status == "SUPPORT") if (cid in di and cid in ii) else None
        rows.append({"claim_id": cid, "role": (d.get("role") or i.get("role")),
                     "development_status": d_status, "iv_status": i_status,
                     "definition_unchanged": (cid in di and cid in ii and not changed), "survived": survived})
    status = "DEFINITION_MISMATCH_REFUSED" if definition_changes else "CLAIM_SURVIVAL_REPORT"
    out = {"status": status, "claims": rows, "definition_changes": definition_changes,
           "note": "keyed by claim_id; four/five-valued statuses preserved; IV cannot change thresholds/models/definitions."}
    (iv / "reports" / "OPAL_D2_CLAIM_SURVIVAL_REPORT.json").write_text(json.dumps(out, indent=2))
    if definition_changes:
        raise SystemExit(f"REFUSED: claim definitions changed between development and IV: {definition_changes[:4]}")
    return out


def validate_evidence_package(output):
    p = Path(output)
    need_raw = 20; need_summ = 25
    raw = list((p / "raw").glob("*.csv")); summ = list((p / "summaries").glob("*.csv"))
    figs = list((p / "figures").glob("*.pdf"))
    red = p / "reports" / "d2_reduction_summary.json"; val = p / "reports" / "d2_validation.json"
    problems = []
    if len(raw) < need_raw: problems.append(f"only {len(raw)} raw tables (<{need_raw})")
    if len(summ) < need_summ: problems.append(f"only {len(summ)} summaries (<{need_summ})")
    if not figs: problems.append("no PDF figures")
    if not red.is_file(): problems.append("no reduction summary")
    if not val.is_file(): problems.append("no validation report")
    if red.is_file():
        r = json.loads(red.read_text())
        if r.get("integrity_status") != "PASS": problems.append(f"integrity {r.get('integrity_status')}")
    if val.is_file():
        vv = json.loads(val.read_text())
        if vv.get("status") != "PASS": problems.append(f"validation {vv.get('status')}")
    return {"status": "PASS" if not problems else "FAIL", "raw_tables": len(raw), "summaries": len(summ),
            "pdf_figures": len(figs), "problems": problems}


EXPECTED_ACK = "I_HAVE_REVIEWED_AND_AUTHORIZE_THIS_PHASE_FREEZE"


def phase_freeze(phase, config, manifest, author, date, ack, root):
    """Guarded, independent per-phase freeze. Never invents approval; writes an independent
    manifest and flips the phase config status. A development lock never authorizes IV/confirmatory."""
    import hashlib, datetime
    if not author or not date or ack != EXPECTED_ACK:
        return {"status": "REFUSED", "reason": f"explicit author acknowledgement required (--ack '{EXPECTED_ACK}')"}
    cfg = json.loads(Path(config).read_text())
    if cfg.get("d2_inference", {}).get("margin_status") != "AUTHOR_CONFIRMED":
        return {"status": "REFUSED", "reason": "d2_inference.margin_status must be exactly AUTHOR_CONFIRMED (no inheritance placeholder)"}
    # reject any unresolved inherited/pending placeholder anywhere in the scientific/governance surface
    from .phase_dependency import scan_placeholders
    ph = scan_placeholders(cfg)
    if ph:
        return {"status": "REFUSED", "reason": f"unresolved placeholder fields: {[p for p, _ in ph][:8]}"}
    # phase-specific prerequisite chain (IV requires dev-complete; confirmatory requires IV-complete)
    from .phase_dependency import check_iv_prereqs, check_confirmatory_prereqs
    if phase == "internal_validation":
        ok, bl = check_iv_prereqs(root, iv_cfg=config)
        if not ok:
            return {"status": "REFUSED", "reason": f"IV prerequisites unmet: {bl[:8]}"}
    elif phase == "confirmatory":
        ok, bl = check_confirmatory_prereqs(root, conf_cfg=config)
        if not ok:
            return {"status": "REFUSED", "reason": f"confirmatory prerequisites unmet: {bl[:8]}"}
    state = f"AUTHOR_FROZEN_{phase.upper()}"
    from .freeze_bundle import build_bundle
    # build the bundle BEFORE mutating anything; refuse (no changes) if any protected file is missing
    cfg["protocol_status"] = state
    cfg.setdefault("freeze_record", {}).update({"author": author, "date": date, "phase": phase, "acknowledged": True})
    bundle = build_bundle(phase, config, root)     # config on disk still original here
    if bundle["missing_protected"]:
        return {"status": "REFUSED", "reason": f"missing protected files (no changes made): {bundle['missing_protected']}"}
    Path(config).write_text(json.dumps(cfg, indent=2))
    bundle = build_bundle(phase, config, root)     # rebuild with the frozen config bytes
    man = {"state": state, "phase": phase, "author": author, "date": date,
           "frozen_utc": datetime.datetime.utcnow().isoformat() + "Z", "bundle": bundle,
           "independent": True, "does_not_authorize": "any other phase"}
    Path(manifest).write_text(json.dumps(man, indent=2))
    return {"status": state, "manifest": str(manifest), "missing_protected": bundle["missing_protected"]}


def phase_gate(config, manifest, expected_state, output, root):
    """Fail-closed runner gate: config + manifest must be at expected_state, D1 immutable,
    output absent. Returns blockers list."""
    import hashlib
    blockers = []
    cfg = json.loads(Path(config).read_text())
    if cfg.get("protocol_status") != expected_state:
        blockers.append(f"config protocol_status={cfg.get('protocol_status')} (need {expected_state})")
    mp = Path(manifest)
    if not mp.is_file():
        blockers.append(f"missing freeze manifest {manifest}")
    else:
        man = json.loads(mp.read_text())
        if man.get("state") != expected_state:
            blockers.append(f"manifest state != {expected_state}")
        # recompute EVERY protected hash: refuse if any protected byte changed since freeze
        if "bundle" in man:
            from .freeze_bundle import verify_bundle
            vb = verify_bundle(man["bundle"], root)
            if vb["status"] != "PASS":
                blockers.append(f"freeze bundle integrity FAIL: changed={vb['changed_protected']} "
                                f"missing={vb['missing_protected']} added={vb['added_protected']} agg_ok={vb['aggregate_matches']}")
    d1 = Path(root) / "governance" / "d1_immutability" / "d1_manifest.sha256"
    if d1.is_file():
        for line in d1.read_text().splitlines():
            if not line.strip():
                continue
            h, pth = line.split(None, 1); f = Path(pth)
            if f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest() != h:
                blockers.append(f"D1 changed: {f.name}")
    if Path(output).exists():
        blockers.append(f"output already exists: {output}")
    return {"status": "PASS" if not blockers else "REFUSED", "blockers": blockers}


def _read_all(p):
    import csv
    if not Path(p).is_file():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def _read_one(p):
    r = _read_all(p); return r[0] if r else {}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("power-proposal"); pp.add_argument("--config", required=True); pp.add_argument("--dev-output", required=True)
    cs = sub.add_parser("claim-survival"); cs.add_argument("--dev-output", required=True); cs.add_argument("--iv-output", required=True)
    ev = sub.add_parser("validate-package"); ev.add_argument("--output", required=True)
    fz = sub.add_parser("freeze")
    for x in ("phase", "config", "manifest", "root"): fz.add_argument("--" + x, required=True)
    for x in ("author", "date", "ack"): fz.add_argument("--" + x, default="")
    gt = sub.add_parser("gate")
    for x in ("config", "manifest", "expected-state", "output", "root"): gt.add_argument("--" + x, required=True)
    a = ap.parse_args()
    if a.cmd == "power-proposal":
        print(json.dumps(build_power_proposal(a.config, a.dev_output), indent=2))
    elif a.cmd == "claim-survival":
        print(json.dumps(build_claim_survival(a.dev_output, a.iv_output), indent=2))
    elif a.cmd == "freeze":
        res = phase_freeze(a.phase, a.config, a.manifest, a.author, a.date, a.ack, a.root)
        print(json.dumps(res, indent=2)); raise SystemExit(0 if res["status"].startswith("AUTHOR_FROZEN") else 3)
    elif a.cmd == "gate":
        res = phase_gate(a.config, a.manifest, getattr(a, "expected_state"), a.output, a.root)
        print(json.dumps(res, indent=2)); raise SystemExit(0 if res["status"] == "PASS" else 3)
    else:
        res = validate_evidence_package(a.output); print(json.dumps(res, indent=2))
        raise SystemExit(0 if res["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
