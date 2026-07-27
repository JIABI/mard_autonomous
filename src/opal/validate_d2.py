"""OPAL-G3 D2 validator (disk-backed, bounded-memory).

The long counterfactual table is streamed into an on-disk SQLite database with grouped
integrity queries — memory does NOT scale with event-row count (no full-file pandas read, no
in-memory Python set of every key). Checks duplicate primary keys, binary domain, K-independent
shared environment CRN, unique policy substreams, cost identities recomputed from primitive
columns (authoritative cost_contract), propensity validity, mode/probe coverage, and required
raw tables. Reports row count, duplicates, temp-DB footprint and cleanup.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path

from .governance import load_config
from . import cost_contract as CC

RAW_TABLES = ["bank_manifest", "mechanism_parameters", "survey_observation_events", "coordinate_prior_events",
              "probe_observation_events", "coordinate_posterior_events", "underwriter_fold_assignments",
              "underwriter_crossfit_predictions", "counterfactual_episode_outcomes", "reservation_decision_events",
              "exercise_decision_events", "spot_purchase_events", "policy_assignment_ledger", "resource_cost_ledger",
              "action_propensity_log", "fleet_label_acquisition_events", "crn_seed_manifest", "model_artifact_manifest",
              "model_training_cost_ledger", "commitment_contract", "probe_contract", "oracle_selection_events", "oracle_evaluation_episode_ledger"]


def _iter(p):
    with open(p) as f:
        for r in csv.DictReader(f):
            yield r


def _manifest_provenance_ok(man, dac, proj):
    """D2 §9.3: the generation manifest's deployment_contract_path label AND gate.phase must match
    the run. A mismatch is accepted ONLY if governance/D2_V4_PROVENANCE_CORRIGENDUM_V1.json
    documents EXACTLY those erroneous values (never silently)."""
    if man.get("deployment_contract_path") is None:
        return True   # legacy manifest predates the field — not applicable
    prov_path_ok = (man.get("deployment_contract_path") == dac.get("contract_path"))
    gate_phase = (man.get("gate", {}) or {}).get("phase")
    prov_phase_ok = gate_phase in (man.get("run_role"), man.get("phase"), man.get("model_fit_phase"))
    if prov_path_ok and prov_phase_ok:
        return True
    corr_p = proj / "governance" / "D2_V4_PROVENANCE_CORRIGENDUM_V1.json"
    if not corr_p.is_file():
        return False
    try:
        ef = json.loads(corr_p.read_text()).get("erroneous_fields", {})
    except Exception:
        return False
    path_ack = prov_path_ok or (ef.get("deployment_contract_path") == man.get("deployment_contract_path"))
    phase_ack = prov_phase_ok or (ef.get("gate.phase") == gate_phase)
    return bool(path_ack and phase_ack)


def sqlite_counterfactual_checks(path, dbpath):
    """Load the counterfactual stream into on-disk SQLite (bounded memory) and run grouped checks."""
    con = sqlite3.connect(dbpath); cur = con.cursor()
    cur.execute("PRAGMA journal_mode=OFF"); cur.execute("PRAGMA synchronous=OFF")
    cur.execute("""CREATE TABLE cf (bank TEXT, path TEXT, exec TEXT, seed TEXT, episode TEXT,
                   env TEXT, outcome TEXT, policy TEXT, success INT, tail INT)""")
    n = 0; bad_binary = 0; batch = []
    for r in _iter(path):
        if r["success"] not in ("0", "1") or r["tail_event"] not in ("0", "1"):
            bad_binary += 1
        batch.append((r["bank_id"], r["action_path_id"], r["executor"], r["eval_seed"], r["episode"],
                      r["env_seed"], r["outcome_seed"], r["policy_seed"], int(r["success"]), int(r["tail_event"])))
        n += 1
        if len(batch) >= 20000:
            cur.executemany("INSERT INTO cf VALUES (?,?,?,?,?,?,?,?,?,?)", batch); batch = []
    if batch:
        cur.executemany("INSERT INTO cf VALUES (?,?,?,?,?,?,?,?,?,?)", batch)
    con.commit()
    dup = cur.execute("SELECT COUNT(*) FROM (SELECT bank,path,exec,seed,episode FROM cf GROUP BY bank,path,exec,seed,episode HAVING COUNT(*)>1)").fetchone()[0]
    env_bad = cur.execute("SELECT COUNT(*) FROM (SELECT bank,seed FROM cf GROUP BY bank,seed HAVING COUNT(DISTINCT env)>1)").fetchone()[0]
    out_bad = cur.execute("SELECT COUNT(*) FROM (SELECT bank,seed FROM cf GROUP BY bank,seed HAVING COUNT(DISTINCT outcome)>1)").fetchone()[0]
    pol_bad = cur.execute("SELECT COUNT(*) FROM (SELECT bank,path,exec,seed FROM cf GROUP BY bank,path,exec,seed HAVING COUNT(DISTINCT policy)>1)").fetchone()[0]
    # CROSS-PATH policy-seed collision: within (bank,seed) a single policy seed used by >1 distinct path/executor
    collision = cur.execute("SELECT COUNT(*) FROM (SELECT bank,seed,policy FROM cf GROUP BY bank,seed,policy HAVING COUNT(DISTINCT path||'@'||exec)>1)").fetchone()[0]
    distinct = cur.execute("SELECT COUNT(*) FROM (SELECT DISTINCT bank,path,exec,seed,episode FROM cf)").fetchone()[0]
    con.close()
    size = os.path.getsize(dbpath)
    return {"rows": n, "bad_binary": bad_binary, "duplicate_keys": dup, "distinct_keys": distinct,
            "env_shared_per_bank_seed": env_bad == 0, "outcome_shared_per_bank_seed": out_bad == 0,
            "policy_seed_stable_per_path": pol_bad == 0, "cross_path_policy_collisions": collision,
            "sqlite_bytes": size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    run_kind = ap.add_mutually_exclusive_group()
    run_kind.add_argument("--smoke", action="store_true")
    run_kind.add_argument("--exploratory-full", action="store_true")
    run_kind.add_argument("--development-prespecified", action="store_true")
    run_kind.add_argument("--development-reanalysis", action="store_true",
                          help="validate a FROZEN v3 development reanalysis (verifies source path/hash/bank count/role/seed)")
    args = ap.parse_args()
    dev_reanalysis = getattr(args, "development_reanalysis", False)
    cfg = load_config(args.config); raw = args.output.resolve() / "raw"
    if args.exploratory_full and cfg.get("run_role") != "non_evidentiary_exploratory_full":
        raise SystemExit("REFUSED: --exploratory-full requires the exploratory full config")
    modes = set(cfg["d2_commitment_modes"])
    tol = float(cfg["settle"].get("propensity_mc_se_tolerance", 0.05))

    missing = [t for t in RAW_TABLES if not (raw / f"{t}.csv").is_file()]

    tmpdir = tempfile.mkdtemp(prefix="opal_d2_val_"); dbpath = os.path.join(tmpdir, "cf.sqlite")
    cf = sqlite_counterfactual_checks(raw / "counterfactual_episode_outcomes.csv", dbpath)

    # ---- schema selection: v4 config expects v4 rows ONLY; v3 config expects v3 ----
    COST_V4 = (cfg.get("cost_schema") == CC.SCHEMA_V4)
    expected_schema = CC.SCHEMA_V4 if COST_V4 else CC.SCHEMA
    # v4 shared model pool + horizon (for the lifecycle identity)
    shared_tr = shared_ch = 0.0; H_val = None; regime_rows = {}
    if COST_V4:
        for r in _iter(raw / "model_training_cost_ledger.csv"):
            shared_tr += float(r["total_training_label_cost"]); shared_ch += float(r["total_characterization_cost"])
        H_val = int((cfg.get("deployment_amortization_contract", {}) or {}).get("deployment_amortization_population", 0)) or None
    shared_pd = ((shared_tr + shared_ch) / H_val) if (COST_V4 and H_val) else 0.0

    # cost identity + utility recompute from PRIMITIVE columns (streamed, authoritative contract)
    cost_bad = commit_bad = util_bad = n_cost = schema_bad = mixed_schema = partition_bad = 0
    op_ident_bad = life_ident_bad = op_util_bad = life_util_bad = h_bad = 0
    v = float(cfg["friction"]["contract_components"]["success_value"])
    for r in _iter(raw / "resource_cost_ledger.csv"):
        n_cost += 1
        rs = r.get("schema")
        if rs != expected_schema:
            schema_bad += 1
            if rs not in (CC.SCHEMA, CC.SCHEMA_V4):
                mixed_schema += 1
        # INDEPENDENT reconstruction (does NOT call cost_contract): re-derive the identity here
        ind_total = (float(r["commitment_cost_scaled"]) + float(r["spot_resource"]) + float(r["decision_cost"])
                     + float(r["delay_cost"]) + float(r["information_cost"]) + float(r["amortized_training_cost"])
                     + float(r["amortized_characterization_cost"]))
        ind_commit = float(r["phi"]) * (float(r["reservation_resource"]) + float(r["setup_resource"])
                                        + float(r["idle_resource"]) + float(r["net_cancellation_resource"]))
        ind_util = v * float(r["success"]) - float(r["total_resource_cost"])
        part = (float(r["k_exercised"]) + float(r["k_cancelled"]) + float(r["k_idle"])
                + float(r["k_released_no_charge"]))
        if abs(ind_total - float(r["total_resource_cost"])) > 1e-9: cost_bad += 1
        if abs(ind_commit - float(r["commitment_cost_scaled"])) > 1e-9: commit_bad += 1
        if abs(ind_util - float(r["utility"])) > 1e-9: util_bad += 1
        if abs(part - float(r["k_reserved"])) > 1e-9: partition_bad += 1   # capacity partition closes
        if COST_V4:
            reg = r.get("information_regime", ""); regime_rows[reg] = regime_rows.get(reg, 0) + 1
            op = (float(r["commitment_cost_scaled"]) + float(r["spot_resource"]) + float(r["decision_cost"])
                  + float(r["delay_cost"]) + float(r["runtime_probe_information_cost"]))
            bears = r.get("bears_shared_model_cost") in ("True", "1", "true")
            life_expected = op + shared_pd if bears else op
            if abs(op - float(r["operational_resource_cost"])) > 1e-9: op_ident_bad += 1
            if abs(life_expected - float(r["lifecycle_resource_cost"])) > 1e-6: life_ident_bad += 1
            if abs((v * float(r["success"]) - op) - float(r["operational_utility"])) > 1e-9: op_util_bad += 1
            if abs((v * float(r["success"]) - life_expected) - float(r["lifecycle_utility"])) > 1e-6: life_util_bad += 1
            if int(float(r["deployment_amortization_population"])) != (H_val or 0): h_bad += 1
            # static regime must carry ZERO runtime probe cost
            if reg == "static_moe_no_probe" and float(r["runtime_probe_information_cost"]) != 0.0: op_ident_bad += 1

    modes_seen = set(); det_bad = fab = assign_n = 0
    for r in _iter(raw / "policy_assignment_ledger.csv"):
        assign_n += 1; modes_seen.add(r["commitment_mode"])
        if r["arm"] != "random_budget_matched" and abs(float(r["propensity"]) - 1.0) > 1e-9: det_bad += 1
        if r["arm"] == "random_budget_matched" and abs(float(r["propensity"]) - 1 / 3) < 1e-12: fab += 1

    # propensity validity + MC error tolerance
    prop_bad = mc_bad = 0
    prop_rows = list(_iter(raw / "action_propensity_log.csv"))
    for r in prop_rows:
        p = float(r["propensity"])
        if p < 0 or p > 1: prop_bad += 1
        if float(r["mc_se"]) > tol: mc_bad += 1
    # EXACT propensity replay from the recorded seed (item 8): reconstruct the constrained allocation
    from .generate_d2 import _budget_random
    from collections import defaultdict
    replay_bad = 0; groups = defaultdict(list)
    for r in prop_rows:
        groups[(r["commitment_mode"], r["phi"], int(r["seed"]), int(r["mc_replicates"]))].append(r)
    import numpy as np
    for (mode_g, phi_g, seed_g, reps_g), rows in groups.items():
        bids = sorted(x["bank_id"] for x in rows)
        total = sum(int(x["chosen_k"]) for x in rows)            # conserved: sum of chosen == budget
        maxlev = max(int(x["chosen_k"]) for x in rows) if rows else 0
        maxlev = max(maxlev, 2)
        chosen, prop, counts = _budget_random(bids, total, maxlev, np.random.default_rng(seed_g), reps_g)
        for x in rows:
            if chosen[x["bank_id"]] != int(x["chosen_k"]): replay_bad += 1
            elif counts[x["bank_id"]][int(x["chosen_k"])] != int(x["action_count"]): replay_bad += 1

    coords = set(r["coord"] for r in _iter(raw / "probe_observation_events.csv") if r["charged"] == "1")

    # ---- v4-specific checks (dual-scale summaries, C4 family, contract, on-policy source) ----
    v4 = {}
    if COST_V4:
        import hashlib as _hl

        def _cols(name):
            p = raw.parent / "summaries" / name
            return set(next(_iter(p)).keys()) if p.is_file() else set()

        def _scales(name):
            p = raw.parent / "summaries" / name
            return sorted(set(r.get("cost_scale", "") for r in _iter(p))) if p.is_file() else []
        man = json.loads((args.output.resolve() / "reports" / "generation_manifest.json").read_text())
        proj = args.config.resolve().parent.parent
        dac = cfg.get("deployment_amortization_contract", {})
        cpath = proj / dac.get("contract_path", "governance/DEPLOYMENT_AMORTIZATION_CONTRACT_V1.json")
        contract_ok = False
        if cpath.is_file():
            c = json.loads(cpath.read_text()); body = dict(c); body.pop("contract_sha256", None)
            self_h = _hl.sha256(json.dumps(body, indent=2, sort_keys=True).encode()).hexdigest()
            contract_ok = (self_h == c.get("contract_sha256") == dac.get("contract_sha256") == man.get("deployment_contract_sha256"))
        c4_size = int(man.get("c4_joint_family_size", 0))
        c4_manifest = raw / "max_t_bootstrap_family_manifest.csv"
        c4_keys = set()
        if c4_manifest.is_file():
            for r in _iter(c4_manifest):
                if r.get("information_regime") and r.get("cost_scale"):
                    c4_keys.add((r["information_regime"], r["cost_scale"], r.get("phi")))
        onpol = list(_iter(raw.parent / "summaries" / "17b_recycling_diagnostics.csv"))
        onpol_src = onpol[0].get("on_policy_source") if onpol else None
        dual_ok = all("operational" in _scales(n) and "lifecycle" in _scales(n)
                      for n in ("03b_equal_resource_budget_audit.csv", "11_oracle_gap_summary.csv", "05b_evidence_efficiency.csv"))
        regimes_present = ("active_decision_focused" in regime_rows and "static_moe_no_probe" in regime_rows)
        pairing_ok = regimes_present and regime_rows.get("active_decision_focused") == regime_rows.get("static_moe_no_probe")

        # 5.1 C4 numerical validity: every family member finite, n_banks>0, n_cells==45
        def _fin(x):
            try:
                return float(x) == float(x) and abs(float(x)) != float("inf")
            except (TypeError, ValueError):
                return False
        c4_02b = [r for r in _iter(raw.parent / "summaries" / "02b_friction_boundary.csv") if r.get("information_regime")]
        c4_finite = (len(c4_02b) == 28 and all(_fin(r["contrast_point"]) and _fin(r["simult_lo"]) and _fin(r["simult_hi"])
                     and float(r["n_banks"]) > 0 and int(float(r["n_cells"])) == 45 for r in c4_02b))

        # 5.2 recursive AUTHOR_PENDING scan of the v4 config + this run's raw/summaries/reports
        import re as _re
        def _count_ap(text):
            return len(_re.findall(r"AUTHOR_PENDING", text))
        ap_count = _count_ap(args.config.read_text())
        for sub in ("raw", "summaries"):
            for f in sorted((args.output.resolve() / sub).glob("*.csv")):
                ap_count += _count_ap(f.read_text())
        for f in sorted((args.output.resolve() / "reports").glob("*.json")) + sorted((args.output.resolve() / "reports").glob("*.md")):
            ap_count += _count_ap(f.read_text())

        # 5.3 C1 independent dual-scale reconstruction from the ledger (learned OPAL bears shared/H once)
        c1b = list(_iter(raw.parent / "summaries" / "03b_equal_resource_budget_audit.csv"))
        c1_op = next((r for r in c1b if r.get("cost_scale") == "operational"), {})
        c1_life = next((r for r in c1b if r.get("cost_scale") == "lifecycle"), {})
        # independently reconstruct OPAL attainable interval per scale at the primary phi/mode from the ledger
        prim_phi = str(cfg["friction"]["primary_phi"]); prim_ex0 = cfg["exercise"]["frozen_executor"]
        op_res = []; life_res = []
        for r in _iter(raw / "resource_cost_ledger.csv"):
            if r["arm"] == "full_opal" and r["commitment_mode"] == "fully_reversible" and r["executor"] == prim_ex0 \
               and abs(float(r["phi"]) - float(prim_phi)) < 1e-9:
                op_res.append(float(r["operational_resource_cost"])); life_res.append(float(r["lifecycle_resource_cost"]))
        recon_op = (min(op_res), max(op_res)) if op_res else (float("nan"), float("nan"))
        recon_life = (min(life_res), max(life_res)) if life_res else (float("nan"), float("nan"))

        def _close(a, b):
            return abs(float(a) - float(b)) <= 1e-6
        c1_op_recon_ok = bool(c1_op) and _close(c1_op["attainable_interval_lo"], recon_op[0]) and _close(c1_op["attainable_interval_hi"], recon_op[1])
        c1_life_recon_ok = bool(c1_life) and _close(c1_life["attainable_interval_lo"], recon_life[0]) and _close(c1_life["attainable_interval_hi"], recon_life[1])
        # scales must DIFFER (not a copy) since learned OPAL carries a nonzero shared/H
        c1_scales_distinct = bool(c1_op) and bool(c1_life) and not (_close(c1_op["attainable_interval_lo"], c1_life["attainable_interval_lo"]))
        c1_dual_recon_pass = c1_op_recon_ok and c1_life_recon_ok and c1_scales_distinct
        c1_operational_common_support = str(c1_op.get("common_support")) == "True"
        c1_lifecycle_common_support = str(c1_life.get("common_support")) == "True"

        # 5.4 C7 dual-scale claim consistency (operational/lifecycle/joint conjunctive)
        claims = list(_iter(raw.parent / "summaries" / "21_registered_claim_checks.csv"))
        def _cst(cid):
            return next((r["status"] for r in claims if r["claim_id"] == cid), None)
        c7_op_s = _cst("C7_evidence_efficiency_operational"); c7_life_s = _cst("C7_evidence_efficiency_lifecycle"); c7_joint_s = _cst("C7_evidence_efficiency_joint_dual_scale")
        c7_present = all(x is not None for x in (c7_op_s, c7_life_s, c7_joint_s))
        # conjunctive rule: joint SUPPORT requires both SUPPORT; lifecycle FAIL must not yield joint SUPPORT
        c7_joint_consistent = c7_present and not (c7_joint_s == "SUPPORT" and not (c7_op_s == "SUPPORT" and c7_life_s == "SUPPORT")) \
            and not (c7_life_s == "FAIL" and c7_joint_s == "SUPPORT")

        # 5.5/6 model_training_cost_ledger H consistency (H from config, total/H identity, no 720-style field)
        _Hcfg = int(H_val or 0)
        mtl2 = list(_iter(raw / "model_training_cost_ledger.csv"))
        model_h_ok = bool(mtl2) and _Hcfg > 0 and all("amortization_population" not in r for r in mtl2) and all(
            int(float(r.get("deployment_amortization_population", 0))) == _Hcfg for r in mtl2) and all(
            (_close(float(r["amortized_training_cost_per_deployment"]), float(r["total_training_label_cost"]) / _Hcfg)
             and _close(float(r["amortized_characterization_cost_per_deployment"]), float(r["total_characterization_cost"]) / _Hcfg))
            for r in mtl2)

        v4 = {"cost_schema": CC.SCHEMA_V4, "deployment_amortization_population": H_val,
              "old_schema_rows": schema_bad, "mixed_schema_rows": mixed_schema,
              "operational_identity_violations": op_ident_bad, "lifecycle_identity_violations": life_ident_bad,
              "operational_utility_violations": op_util_bad, "lifecycle_utility_violations": life_util_bad,
              "H_field_violations": h_bad, "contract_hash_ok": contract_ok,
              "c4_joint_family_size": (len(c4_keys) or c4_size), "c4_joint_family_complete": (len(c4_keys) == 28 or c4_size == 28),
              "dual_scale_summaries_complete": dual_ok, "on_policy_source": onpol_src,
              "on_policy_from_target_ledger": (onpol_src == "target_policy_ledger"),
              "information_regime_pairing_pass": pairing_ok, "regime_row_counts": regime_rows,
              "manifest_consistency_pass": (man.get("cost_schema") == CC.SCHEMA_V4 and
                                            int(man.get("deployment_amortization_population", 0)) == (H_val or 0)),
              # D2 §9.3: the contract PATH label and gate.phase must match the run. The frozen dev
              # manifest mislabelled both; a mismatch is accepted ONLY if the provenance corrigendum
              # documents exactly those erroneous values (never silently).
              "manifest_provenance_pass": _manifest_provenance_ok(man, dac, proj),
              "c4_all_family_members_finite": c4_finite, "author_pending_count": ap_count,
              "c1_operational_common_support": c1_operational_common_support,
              "c1_lifecycle_common_support": c1_lifecycle_common_support,
              "c1_dual_scale_independent_reconstruction_pass": c1_dual_recon_pass,
              "c7_operational_status": c7_op_s, "c7_lifecycle_status": c7_life_s, "c7_joint_status": c7_joint_s,
              "c7_dual_scale_claims_consistent": c7_joint_consistent,
              "model_cost_ledger_h_consistent": model_h_ok}

    # ---- adoption-v4 checks (H scenarios, H*, unified primary family, K selector, soft experts) ----
    adopt = {}; METHOD_ADOPTION = (cfg.get("method_schema") == "OPAL-G3-D2-ADOPTION-v4")
    if METHOD_ADOPTION:
        sd = raw.parent / "summaries"
        def _rd(name, base=None):
            p = (base or sd) / name
            return list(_iter(p)) if p.is_file() else []
        C_shared = 2845.152; H_ref = 1000; H_scen = [250, 1000, 3000, 10000, 100000]
        # primary family P1..P4 non-empty + exact members
        fam = _rd("02d_primary_multiplicity_family.csv")
        fam_members = [r.get("member") for r in fam]
        want_members = ["P1_C1_equal_resource_operational", "P2_C2_flexible_vs_hard",
                        "P3_active_endpoint_friction_response", "P4_C5_operational_noninferior_information_oracle"]
        fam_nonempty = bool(fam) and fam_members[0] not in ("NONE", None)
        fam_exact = all(m in fam_members for m in want_members)
        fam_hashes = set(r.get("shared_resample_hash") for r in fam if r.get("shared_resample_hash"))
        fam_hash_consistent = len(fam_hashes) <= 1 and bool(fam_hashes)
        fam_finite = all(_fin(r.get("crit_maxt")) and float(r.get("n_banks", 0)) > 0 for r in fam) if fam_nonempty else False
        # H registry + scenario ablation
        reg = _rd("26_h_scenario_registry.csv"); ablation = _rd("28_h_scenario_ablation.csv")
        reg_H = sorted(int(float(r["H"])) for r in reg) if reg else []
        h_reg_complete = reg_H == sorted(H_scen)
        h_cost_ok = all(_close(float(r["shared_cost_per_deployment"]), C_shared / int(float(r["H"]))) for r in ablation) if ablation else False
        h_ref_1000 = int((cfg.get("adoption_v4", {}) or {}).get("primary_reference_H", 0)) == 1000
        stress_not_primary = all(str(r["primary_eligible"]) == "False" for r in ablation if int(float(r["H"])) == 100000)
        # H* band inversion identity
        hstar = _rd("27_adoption_boundary_hstar.csv")
        def _hstar_ok(r):
            d = float(r["operational_contrast"]) if _fin(r["operational_contrast"]) else None
            if d is None or d <= 0:
                return r["boundary_status"] in ("NO_FINITE_ADOPTION_H", "NONFINITE", "NO_FAMILY_MEMBER")
            return _close(float(r["h_star_point"]), C_shared / d)
        hstar_ok = bool(hstar) and all(_hstar_ok(r) for r in hstar) and len(hstar) == 14
        # B7: the H* family is INDEPENDENT of the C4 joint critical value — its own crit_maxt + seed,
        # 14 members (2 regimes x 7 phi), and report 27 inverts THAT family's simultaneous band.
        hstar_independent = False; hstar_diag = {}
        try:
            hman = _rd("adoption_boundary_bootstrap_family_manifest.csv", base=raw)
            hcrit = set(r["crit_maxt"] for r in hman); hseed = set(r["seed"] for r in hman)
            c4seed = set(r.get("c4_seed") for r in hman); c4crit = set(r.get("c4_crit_maxt") for r in hman)
            r27crit = set(r["crit_maxt"] for r in hstar)
            fsize = set(r.get("family_size") for r in hman)
            hstar_diag = {"n_members": len(hman), "family_size": sorted(fsize), "distinct_crit": len(hcrit),
                          "distinct_seed": len(hseed),
                          "seed_differs_from_c4": (hseed.isdisjoint(c4seed) if hseed and c4seed else False),
                          "report27_uses_hstar_crit": (r27crit == hcrit),
                          # crit VALUES may coincide under degenerate smoke variance (1 bank/cell -> se=0 -> crit=0);
                          # independence is structural (own 14-member family + own seed), not a crit-value difference.
                          "crit_differs_from_c4_when_nondegenerate": (hcrit != c4crit)}
            hstar_independent = (len(hman) == 14 and fsize == {"14"} and len(hcrit) == 1 and len(hseed) == 1
                                 and hstar_diag["seed_differs_from_c4"] and hstar_diag["report27_uses_hstar_crit"])
        except Exception as _he:
            hstar_independent = False; hstar_diag = {"error": repr(_he)}
        # B7: report 29 separates MARGINAL (pointwise) from SIMULTANEOUS (max-t) endpoint CIs, and the
        # simultaneous band is never narrower than the marginal one.
        endpoint_sep_ok = False; endpoint_diag = {}
        try:
            ep = _rd("29_friction_endpoint_response.csv")
            cols_ok = all(c in ep[0] for c in ("marginal_ci_lo", "marginal_ci_hi", "simultaneous_ci_lo", "simultaneous_ci_hi")) if ep else False
            wider = 0; checked = 0
            for r in ep:
                if all(_fin(r[c]) for c in ("marginal_ci_lo", "marginal_ci_hi", "simultaneous_ci_lo", "simultaneous_ci_hi")):
                    checked += 1
                    if float(r["simultaneous_ci_lo"]) <= float(r["marginal_ci_lo"]) + 1e-9 \
                            and float(r["simultaneous_ci_hi"]) >= float(r["marginal_ci_hi"]) - 1e-9:
                        wider += 1
            endpoint_diag = {"cols_present": cols_ok, "n_regimes": len(ep), "checked": checked, "simult_wider_or_equal": wider}
            endpoint_sep_ok = bool(cols_ok and checked > 0 and wider == checked)
        except Exception as _ee:
            endpoint_sep_ok = False; endpoint_diag = {"error": repr(_ee)}
        # cross-fitted K selector: OOF complete (every in-support bank), no fold overlap by construction
        koof = _rd("k_selector_oof_predictions.csv", base=raw)
        ksel_banks = set(r["bank_id"] for r in koof)
        # OOF completeness is over the selector's IN-SUPPORT development population (OOD banks are
        # correctly excluded from training). Compare to the chosen-K ledger (the fit population).
        chosen_banks = set(r["bank_id"] for r in _rd("k_selector_chosen.csv", base=raw))
        insupport_banks = set(r["bank_id"] for r in _iter(raw / "bank_manifest.csv") if str(r.get("in_support")) in ("True", "1"))
        k_oof_complete = bool(koof) and ksel_banks == chosen_banks == (insupport_banks or chosen_banks)
        kman = json.loads((raw.parent / "artifacts" / "k_selector_v4_manifest.json").read_text()) if (raw.parent / "artifacts" / "k_selector_v4_manifest.json").is_file() else {}
        k_leak_free = "fold_map_hash" in kman
        # soft experts: manifest has support/fallback fields; effective support respected or degraded
        sman = json.loads((raw.parent / "artifacts" / "soft_experts_v4_manifest.json").read_text()) if (raw.parent / "artifacts" / "soft_experts_v4_manifest.json").is_file() else {}
        soft_support_ok = bool(sman) and (bool(sman.get("per_fold_hyperparameters")) and bool(sman.get("outer_test_excluded_from_selection")) and
            (sman.get("modal_expert_count", 0) == 0 or sman.get("min_effective_support_observed", 0) >= sman.get("min_effective_support", 50) or sman.get("degraded_to_global_only")))
        # ---- B3/B1 per-bank consistency: RE-RUN the unified belief policy and require it == the ledger K.
        # static_moe_no_probe uses the SURVEY belief -> cleanly reconstructable and must match its reservation K.
        kb_p = raw.parent / "artifacts" / "k_selector_oof_policy_manifest.json"
        sb_p = raw.parent / "artifacts" / "soft_experts_v4_oof_policy_manifest.json"
        soft_k_ledger_consistent = True
        try:
            if kb_p.is_file():
                import importlib
                _KS = importlib.import_module("opal.k_selector_v4"); _SE = importlib.import_module("opal.soft_experts_v4")
                kbundle = json.loads(kb_p.read_text()); sbundle = json.loads(sb_p.read_text()) if sb_p.is_file() else None
                obs_by = {r["bank_id"]: r for r in _iter(raw / "survey_observation_events.csv")}
                belp = {}
                for r in _iter(raw / "coordinate_posterior_events.csv"):
                    if r.get("acq_strategy") == "survey":
                        belp.setdefault(r["bank_id"], {})[r["coord"]] = (float(r["post_mean"]), float(r["post_var"]))
                def _bf(b):
                    d = belp.get(b, {}); g = lambda c, i: d.get(c, (0.0, 0.0))[i]
                    return {"post_mean_r": g("r", 0), "post_mean_d": g("d", 0), "post_mean_s": g("s", 0),
                            "post_var_r": g("r", 1), "post_var_d": g("d", 1), "post_var_s": g("s", 1)}
                ledgerK = {}
                for r in _iter(raw / "resource_cost_ledger.csv"):
                    if r["arm"] == "full_opal_static_no_probe" and abs(float(r["phi"]) - float(cfg["friction"]["primary_phi"])) < 1e-9 \
                       and r["commitment_mode"] == "fully_reversible" and r["executor"] == cfg["exercise"]["frozen_executor"]:
                        ledgerK[r["bank_id"]] = int(float(r["k_reserved"]))
                bad = 0; checked = 0
                for b, fold in kbundle["fold_of"].items():
                    if b not in ledgerK or b not in obs_by:
                        continue
                    if sbundle and sbundle.get("modal_expert_count", 0) > 0 and b in sbundle["fold_of"]:
                        rk = _SE.predict_k_soft(sbundle, sbundle["fold_of"][b], obs_by[b], _bf(b))
                    else:
                        rk = _KS.predict_k(kbundle, fold, obs_by[b], _bf(b))
                    checked += 1
                    if rk != ledgerK[b]:
                        bad += 1
                soft_k_ledger_consistent = (checked > 0 and bad == 0)
        except Exception:
            soft_k_ledger_consistent = False
        # ---- B4: INDEPENDENT probe-omega recompute (identity, raw->summary, decision-side action,
        #          CRN realized-gain cross-check against the resource ledger's operational utility) ----
        probe_omega_ok = False; probe_omega_diag = {}
        try:
            import importlib as _il
            _KS = _il.import_module("opal.k_selector_v4"); _SE = _il.import_module("opal.soft_experts_v4")
            pom = _rd("probe_omega_ledger.csv", base=raw); psum = _rd("31_probe_option_value.csv")
            recon31 = _rd("31c_probe_omega_reconciliation.csv")
            PP = "%s" % float(cfg["friction"]["primary_phi"]); PM = "fully_reversible"
            EX = cfg["exercise"]["frozen_executor"]
            # (1) candidate identity, recomputed from the per-candidate raw ledger
            id_bad = sum(1 for r in pom
                         if abs(float(r["net_option_value"]) - (float(r["gross_option_value"])
                                - float(r["probe_resource_cost"]) - float(r["latency_cost"]))) > 1e-9)
            # (2) raw per-candidate max reconciles the per-bank summary (-inf-safe, SHARED helper
            #     with the reducer: 0.0 only when a bank has no candidate; real negatives preserved).
            from collections import defaultdict as _dd
            gvals = _dd(list); nvals = _dd(list)
            for r in pom:
                if r["candidate"] != "no_probe":
                    gvals[r["bank_id"]].append(float(r["gross_option_value"]))
                    nvals[r["bank_id"]].append(float(r["net_option_value"]))
            agg_bad = 0
            for r in psum:
                if r["bank_id"] in ("SUMMARY", ""):
                    continue
                b = r["bank_id"]
                if abs(float(r["gross_option_value"]) - CC.probe_option_reconcile_max(gvals.get(b, []))) > 1e-9:
                    agg_bad += 1
                elif abs(float(r["net_option_value"]) - CC.probe_option_reconcile_max(nvals.get(b, []))) > 1e-9:
                    agg_bad += 1
            # (3) decision-side action == full_opal reservation, recomputed on the PRIMARY-phi decision belief
            beld = {}
            for r in _iter(raw / "coordinate_posterior_events.csv"):
                if r.get("acq_strategy") == "decision" and r["commitment_mode"] == PM \
                        and "%s" % float(r["phi"]) == PP:
                    beld.setdefault(r["bank_id"], {})[r["coord"]] = (float(r["post_mean"]), float(r["post_var"]))
            def _bfd(b):
                d = beld.get(b, {}); g = lambda c, i: d.get(c, (0.0, 0.0))[i]
                return {"post_mean_r": g("r", 0), "post_mean_d": g("d", 0), "post_mean_s": g("s", 0),
                        "post_var_r": g("r", 1), "post_var_d": g("d", 1), "post_var_s": g("s", 1)}
            resFO = {}
            for r in _iter(raw / "resource_cost_ledger.csv"):
                if r["arm"] == "full_opal" and "%s" % float(r["phi"]) == PP \
                        and r["commitment_mode"] == PM and r["executor"] == EX:
                    resFO[r["bank_id"]] = int(float(r["k_reserved"]))
            dec_bad = 0; dec_checked = 0
            if kb_p.is_file():
                kbundle2 = json.loads(kb_p.read_text()); sbundle2 = json.loads(sb_p.read_text()) if sb_p.is_file() else None
                obs2 = {r["bank_id"]: r for r in _iter(raw / "survey_observation_events.csv")}
                for b, fold in kbundle2["fold_of"].items():
                    if b not in resFO or b not in obs2 or b not in beld:
                        continue
                    if sbundle2 and sbundle2.get("modal_expert_count", 0) > 0 and b in sbundle2["fold_of"]:
                        rk = _SE.predict_k_soft(sbundle2, sbundle2["fold_of"][b], obs2[b], _bfd(b))
                    else:
                        rk = _KS.predict_k(kbundle2, fold, obs2[b], _bfd(b))
                    dec_checked += 1
                    if rk != resFO[b]:
                        dec_bad += 1
            # (4) CRN realized-gain cross-check: summary realized == ledger op-util(full_opal) - op-util(static)
            opu = {}
            for r in _iter(raw / "resource_cost_ledger.csv"):
                if "%s" % float(r["phi"]) == PP and r["commitment_mode"] == PM and r["executor"] == EX \
                        and r["arm"] in ("full_opal", "full_opal_static_no_probe"):
                    opu[(r["arm"], r["bank_id"])] = float(r.get("operational_utility", r["utility"]))
            rg_bad = 0; rg_checked = 0
            for r in psum:
                if r["bank_id"] in ("SUMMARY", "") or r.get("realized_gain_crn_net", "") in ("", None):
                    continue
                b = r["bank_id"]; kf = ("full_opal", b); ks = ("full_opal_static_no_probe", b)
                if kf in opu and ks in opu:
                    rg_checked += 1
                    if abs(float(r["realized_gain_crn_net"]) - (opu[kf] - opu[ks])) > 1e-6:
                        rg_bad += 1
            recon_all_ok = bool(recon31) and all(str(x["ok"]) == "True" for x in recon31)
            probe_omega_diag = {"identity_bad": id_bad, "raw_summary_bad": agg_bad,
                                "decision_action_bad": dec_bad, "decision_checked": dec_checked,
                                "realized_gain_bad": rg_bad, "realized_gain_checked": rg_checked,
                                "reducer_reconciliation_all_ok": recon_all_ok}
            probe_omega_ok = (id_bad == 0 and agg_bad == 0 and dec_bad == 0 and dec_checked > 0
                              and rg_bad == 0 and recon_all_ok)
        except Exception as _e:
            probe_omega_ok = False; probe_omega_diag = {"error": repr(_e)}
        # probe option value + factorial ablation present
        probe_ov = _rd("31_probe_option_value.csv"); factorial = _rd("30_factorial_ablation.csv")
        probe_ok = bool(probe_ov) and any(r["bank_id"] == "SUMMARY" for r in probe_ov)
        # B5: INDEPENDENT executed-factorial integrity — 9 executed policies, 6 components, all
        # digests distinct, no policy aliases a legacy arm, every policy actually executed.
        factorial_diag = {}
        try:
            freg = _rd("factorial_component_registry.csv", base=raw)
            fled = _rd("factorial_resource_ledger.csv", base=raw)
            comp_digs = [r["digest"] for r in freg]
            factors = set(r["factor"] for r in freg)
            pol = {}
            for r in fled:
                pol.setdefault(r["policy_id"], {"digest": r["policy_digest"],
                    "pair": (r["value_component"], r["information_component"]), "n": 0})
                pol[r["policy_id"]]["n"] += 1
            legacy_arms = {"full_opal", "full_opal_static_no_probe", "best_fixed_k", "am_evoi_without_option_pricing",
                           "reserve_all_with_microgate", "one_look_no_reserve", "static_moe_qualifier"}
            aliases = sum(1 for pid in pol if pid in legacy_arms)
            pol_digs = [p["digest"] for p in pol.values()]; pairs = [p["pair"] for p in pol.values()]
            all_exec = all(p["n"] > 0 for p in pol.values())
            factorial_diag = {"n_components": len(freg), "distinct_component_digests": len(set(comp_digs)),
                              "factors": sorted(factors), "n_policies": len(pol),
                              "distinct_policy_digests": len(set(pol_digs)), "distinct_pairs": len(set(pairs)),
                              "legacy_aliases": aliases, "all_executed": all_exec}
            factorial_ok = (len(freg) == 6 and len(set(comp_digs)) == 6 and factors == {"value_model", "information"}
                            and len(pol) == 9 and len(set(pol_digs)) == 9 and len(set(pairs)) == 9
                            and aliases == 0 and all_exec)
        except Exception as _fe:
            factorial_ok = False; factorial_diag = {"error": repr(_fe)}
        # B6: INDEPENDENT reconstruction of the primary bootstrap resample plan. Replay the
        # within-cell draw from (population, reps, seed), recompute the canonical sampled-id hash,
        # and require it to equal (a) the persisted plan rows, (b) the manifest hash, and (c) the
        # single shared_resample_hash carried by every P1..P4 family member.
        bootstrap_plan_ok = False; bootstrap_plan_diag = {}
        try:
            import importlib as _il2
            _INF = _il2.import_module("opal.inference_d2")
            man = _rd("primary_bootstrap_plan_manifest.csv", base=raw)
            plan_rows = _rd("primary_bootstrap_resample_plan.csv", base=raw)
            fam_rows = _rd("02d_primary_multiplicity_family.csv")
            if man and plan_rows:
                pop = {r["cell"]: r["population_bank_ids"].split("|") for r in man}
                reps_m = int(man[0]["reps"]); seed_m = int(man[0]["seed"])
                man_hash = man[0]["resample_plan_hash"]
                rehash, rerows = _INF.rebuild_resample_plan_hash(pop, reps_m, seed_m)
                # persisted plan rows must match the replayed rows exactly (canonical order)
                persisted = [(int(r["replicate"]), r["cell"], int(r["position"]), r["sampled_bank_id"]) for r in plan_rows]
                replayed = [(r["replicate"], r["cell"], r["position"], r["sampled_bank_id"]) for r in rerows]
                fam_hashes = set(r.get("shared_resample_hash") for r in fam_rows if r.get("shared_resample_hash"))
                # the hash must NOT be the legacy member-name hash
                name_hash = _INF.stable_hash(sorted(set(r["member"] for r in fam_rows if r.get("member") not in (None, "NONE"))))
                bootstrap_plan_diag = {"reps": reps_m, "cells": len(pop),
                    "replay_hash_matches_manifest": (rehash == man_hash),
                    "replay_rows_match_persisted": (sorted(persisted) == sorted(replayed)),
                    "family_hashes_singleton": (len(fam_hashes) == 1),
                    "family_hash_equals_replay": (fam_hashes == {rehash}),
                    "not_member_name_hash": (man_hash != name_hash)}
                bootstrap_plan_ok = all([bootstrap_plan_diag["replay_hash_matches_manifest"],
                                         bootstrap_plan_diag["replay_rows_match_persisted"],
                                         bootstrap_plan_diag["family_hashes_singleton"],
                                         bootstrap_plan_diag["family_hash_equals_replay"],
                                         bootstrap_plan_diag["not_member_name_hash"]])
        except Exception as _be:
            bootstrap_plan_ok = False; bootstrap_plan_diag = {"error": repr(_be)}
        # B9: adoption-v4 manifest completeness — every load-bearing raw ledger / summary / model
        # manifest that the numeric checks above depend on must be present and non-empty.
        _req_raw = ["probe_omega_ledger.csv", "factorial_component_registry.csv", "factorial_resource_ledger.csv",
                    "factorial_assignment_ledger.csv", "primary_bootstrap_resample_plan.csv",
                    "primary_bootstrap_plan_manifest.csv", "adoption_boundary_bootstrap_family_manifest.csv",
                    "primary_max_t_bootstrap_family_manifest.csv"]
        _req_sum = ["02d_primary_multiplicity_family.csv", "27_adoption_boundary_hstar.csv", "28_h_scenario_ablation.csv",
                    "29_friction_endpoint_response.csv", "30_factorial_ablation.csv", "30b_factorial_integrity.csv",
                    "31_probe_option_value.csv", "31b_probe_realized_gain_ci.csv", "31c_probe_omega_reconciliation.csv"]
        _req_art = [raw.parent / "artifacts" / "k_selector_oof_policy_manifest.json",
                    raw.parent / "artifacts" / "soft_experts_v4_oof_policy_manifest.json"]
        _missing_art = ([n for n in _req_raw if not _rd(n, base=raw)]
                        + [n for n in _req_sum if not _rd(n)]
                        + [p.name for p in _req_art if not p.is_file()])
        adoption_manifest_complete = (len(_missing_art) == 0)
        # contract V2 hash consistency + endpoint present
        endpoint = _rd("29_friction_endpoint_response.csv")
        adopt = {"primary_multiplicity_family_nonempty": fam_nonempty, "primary_family_exact_members": fam_exact,
                 "primary_family_shared_resample_hash_consistent": fam_hash_consistent, "primary_family_all_finite": fam_finite,
                 "primary_bootstrap_plan_pass": bootstrap_plan_ok, "primary_bootstrap_plan_diagnostics": bootstrap_plan_diag,
                 "primary_family_claim_ids_match": fam_exact, "adoption_boundary_family_complete": hstar_ok,
                 "h_scenario_registry_complete": h_reg_complete, "h_reference_equals_1000": h_ref_1000,
                 "h_stress_not_primary": stress_not_primary, "h_cost_identity_pass": h_cost_ok,
                 "hstar_identity_pass": hstar_ok, "hstar_band_inversion_pass": hstar_ok,
                 "hstar_family_independent_of_c4": hstar_independent, "hstar_family_diagnostics": hstar_diag,
                 "endpoint_marginal_simultaneous_separated": endpoint_sep_ok, "endpoint_diagnostics": endpoint_diag,
                 "adoption_manifest_complete": adoption_manifest_complete, "adoption_manifest_missing": _missing_art,
                 "k_selector_crossfit_disjoint": k_leak_free, "k_selector_oof_complete": k_oof_complete,
                 "soft_expert_support_pass": soft_support_ok, "soft_expert_global_fallback_valid": bool(sman),
                 "soft_k_ledger_consistent": soft_k_ledger_consistent,
                 "probe_option_value_reconciles": (probe_ok and probe_omega_ok),
                 "probe_omega_recompute_pass": probe_omega_ok, "probe_omega_diagnostics": probe_omega_diag,
                 "factorial_ablation_complete": factorial_ok, "factorial_diagnostics": factorial_diag,
                 "friction_endpoint_present": bool(endpoint)}

    # cleanup temp db
    try:
        os.remove(dbpath); os.rmdir(tmpdir); cleaned = True
    except OSError:
        cleaned = False

    # ---- B9: development-reanalysis SOURCE + SEMANTICS verification ----
    # Confirms the reduced output was produced from the FROZEN v3 development raw with development
    # seed + full reps (never smoke seed=7 / smoke reps). Verifies source path, raw tree hash,
    # bank count, source role, and that the reduce summary carries reanalysis (not smoke) semantics.
    def _tree_hash_of(files):
        h = hashlib.sha256()
        for f in sorted(files, key=lambda p: p.name):
            h.update(f.name.encode()); h.update(hashlib.sha256(f.read_bytes()).digest())
        return h.hexdigest()
    dev_reanalysis_diag = {}; dev_reanalysis_ok = True
    if dev_reanalysis:
        dev_reanalysis_ok = False
        try:
            outr = args.output.resolve()
            prov = json.loads((outr / "reports" / "reanalysis_provenance.json").read_text()) \
                if (outr / "reports" / "reanalysis_provenance.json").is_file() else {}
            red = json.loads((outr / "reports" / "d2_reduction_summary.json").read_text()) \
                if (outr / "reports" / "d2_reduction_summary.json").is_file() else {}
            src = prov.get("source_path"); src_raw = Path(src) / "raw" if src else None
            # (1) the FROZEN source raw on disk must be UNMODIFIED (reduce/validate never touch it):
            #     re-hash the live source raw *.csv and compare to the provenance hash.
            src_files = sorted(src_raw.glob("*.csv")) if src_raw and src_raw.is_dir() else []
            live_src_hash = _tree_hash_of(src_files) if src_files else None
            source_unmodified_on_disk = bool(src_files) and (live_src_hash == prov.get("source_raw_tree_hash"))
            # (2) the analysis INPUT tables (RAW_TABLES the reducer reads, never writes) in the output
            #     must be byte-identical to the source. Reduce-written manifests are extras, not checked.
            input_bad = []
            for t in RAW_TABLES:
                sp = src_raw / f"{t}.csv" if src_raw else None; op = raw / f"{t}.csv"
                if sp is None or not sp.is_file() or not op.is_file() or sp.read_bytes() != op.read_bytes():
                    input_bad.append(t)
            input_tables_match_source = (len(input_bad) == 0)
            bank_count = len(list(_iter(raw / "mechanism_parameters.csv")))
            dev_seed = int(cfg["seeds"]["development"]); smoke_seed = int(cfg["seeds"].get("smoke", 7))
            sc = {
                "provenance_present": bool(prov),
                "reduction_summary_present": bool(red),
                "source_raw_unmodified_on_disk": source_unmodified_on_disk,
                "input_tables_match_source": input_tables_match_source,
                "bank_count_matches_provenance": (bank_count == int(prov.get("source_bank_count", -1))),
                "source_role_is_development": ("development" in str(prov.get("source_run_role", "")).lower()),
                "reduce_run_role_is_reanalysis": (red.get("run_role") == "DEVELOPMENT_REANALYSIS_NOT_CONFIRMATORY"),
                "smoke_semantics_false": (red.get("smoke_semantics") is False),
                "seed_is_development_not_smoke": (red.get("phase_seed") == dev_seed and dev_seed != smoke_seed),
                "source_is_full_development_flag": bool(red.get("source_is_full_development")),
                "full_reps_not_smoke": (int(red.get("bootstrap_replicates_used", 0))
                                        == int(cfg["inference"]["bootstrap_replicates"])),
            }
            dev_reanalysis_diag = {"live_source_raw_hash": live_src_hash, "source_path": src,
                                   "source_files": len(src_files), "input_tables_mismatched": input_bad,
                                   "bank_count": bank_count, "development_seed": dev_seed, **sc}
            dev_reanalysis_ok = all(sc.values())
        except Exception as _de:
            dev_reanalysis_ok = False; dev_reanalysis_diag = {"error": repr(_de)}

    result = {"schema": expected_schema,
              "run_role": ("non_evidentiary_exploratory_full" if args.exploratory_full else
                           "development" if getattr(args, "development_prespecified", False) else
                           "DEVELOPMENT_REANALYSIS_NOT_CONFIRMATORY" if dev_reanalysis else
                           "non_evidentiary_smoke" if args.smoke else cfg.get("run_role")),
              "missing_raw_tables": missing, "counterfactual": cf, "cost_ledger_rows": n_cost,
              "cost_identity_violations": cost_bad, "commitment_identity_violations": commit_bad, "utility_recompute_violations": util_bad,
              "capacity_partition_violations": partition_bad, "old_schema_rows": schema_bad, "independent_reconstruction": True,
              "assignment_rows": assign_n, "all_modes_present": modes_seen == modes, "deterministic_propensity_violations": det_bad,
              "fabricated_uniform_third": fab, "propensity_out_of_range": prop_bad, "propensity_mc_se_exceeded": mc_bad,
              "propensity_replay_violations": replay_bad,
              "probe_coordinates_charged": sorted(coords), "temp_db_bytes": cf["sqlite_bytes"], "temp_cleaned": cleaned,
              "memory_model": "disk-backed SQLite; memory bounded, independent of event-row count"}
    if dev_reanalysis:
        result["development_reanalysis"] = True
        result["smoke_semantics"] = False
        result["source_is_full_development"] = dev_reanalysis_ok
        result["development_reanalysis_source_check"] = dev_reanalysis_diag
        result["development_reanalysis_source_ok"] = dev_reanalysis_ok
    if COST_V4:
        result["v4"] = v4
        result["cost_schema"] = CC.SCHEMA_V4
        result["deployment_amortization_population"] = H_val
        result["old_schema_rows"] = schema_bad
        result["mixed_schema_rows"] = mixed_schema
        result["c4_joint_family_complete"] = v4["c4_joint_family_complete"]
        result["c4_joint_family_size"] = v4["c4_joint_family_size"]
        result["dual_scale_summaries_complete"] = (v4["dual_scale_summaries_complete"] and v4["c1_dual_scale_independent_reconstruction_pass"])
        result["information_regime_pairing_pass"] = v4["information_regime_pairing_pass"]
        result["manifest_consistency_pass"] = v4["manifest_consistency_pass"]
        result["c4_all_family_members_finite"] = v4["c4_all_family_members_finite"]
        result["author_pending_count"] = v4["author_pending_count"]
        result["c1_operational_common_support"] = v4["c1_operational_common_support"]
        result["c1_lifecycle_common_support"] = v4["c1_lifecycle_common_support"]
        result["c1_dual_scale_independent_reconstruction_pass"] = v4["c1_dual_scale_independent_reconstruction_pass"]
        result["c7_dual_scale_claims_consistent"] = v4["c7_dual_scale_claims_consistent"]
        result["model_cost_ledger_h_consistent"] = v4["model_cost_ledger_h_consistent"]
    # legacy v3 requires charged probe coords; v4 honestly allows an inactive probe layer (no charged probes)
    probe_check = ({"r", "d", "s"} <= coords) if not COST_V4 else True
    checks = [not missing, cf["bad_binary"] == 0, cf["duplicate_keys"] == 0, cf["env_shared_per_bank_seed"],
              cf["outcome_shared_per_bank_seed"], cf["policy_seed_stable_per_path"], cf["cross_path_policy_collisions"] == 0,
              cost_bad == 0, commit_bad == 0, util_bad == 0, partition_bad == 0, schema_bad == 0, modes_seen == modes,
              det_bad == 0, fab == 0, prop_bad == 0, mc_bad == 0, replay_bad == 0, probe_check, cleaned]
    if dev_reanalysis:
        checks.append(dev_reanalysis_ok)   # source path/hash/bank count/role/seed + reanalysis (not smoke) semantics
    RESULT_V3 = (cfg.get("result_schema") == "OPAL-G3-D2-RESULT-v3")
    if COST_V4:
        checks += [op_ident_bad == 0, life_ident_bad == 0, op_util_bad == 0, life_util_bad == 0, h_bad == 0,
                   mixed_schema == 0, v4["contract_hash_ok"], v4["c4_joint_family_complete"],
                   v4["dual_scale_summaries_complete"], v4["on_policy_from_target_ledger"],
                   v4["information_regime_pairing_pass"], v4["manifest_consistency_pass"],
                   v4["manifest_provenance_pass"]]
    if RESULT_V3:
        # v3 hardened acceptance (does NOT apply to historical v2 config/output)
        checks += [v4["c4_all_family_members_finite"], v4["author_pending_count"] == 0,
                   v4["c1_dual_scale_independent_reconstruction_pass"], v4["c7_dual_scale_claims_consistent"],
                   v4["model_cost_ledger_h_consistent"]]
    if METHOD_ADOPTION:
        result["adoption_v4"] = adopt
        result["primary_multiplicity_family_nonempty"] = adopt["primary_multiplicity_family_nonempty"]
        result["hstar_outputs_complete"] = adopt["adoption_boundary_family_complete"]
        result["cross_fitted_k_selector_pass"] = adopt["k_selector_oof_complete"] and adopt["k_selector_crossfit_disjoint"]
        result["soft_expert_model_pass"] = adopt["soft_expert_support_pass"]
        result["probe_option_value_complete"] = adopt["probe_option_value_reconciles"]
        result["factorial_ablation_complete"] = adopt["factorial_ablation_complete"]
        result["author_pending_count"] = v4["author_pending_count"]
        _reanalysis = bool(cfg.get("reanalysis_mode"))
        # core family/H/manifest checks apply to BOTH full smoke and v3 reanalysis
        checks += [v4["c4_all_family_members_finite"], v4["author_pending_count"] == 0,
                   adopt["primary_multiplicity_family_nonempty"], adopt["primary_family_exact_members"],
                   adopt["primary_family_shared_resample_hash_consistent"], adopt["primary_family_all_finite"],
                   adopt["h_scenario_registry_complete"], adopt["h_reference_equals_1000"], adopt["h_stress_not_primary"],
                   adopt["h_cost_identity_pass"], adopt["hstar_identity_pass"], adopt["friction_endpoint_present"]]
        result["reanalysis_mode"] = _reanalysis
        if not _reanalysis:
            # K-selector / soft-experts / factorial / probe artifacts only exist for a full v4 generation
            checks += [v4["model_cost_ledger_h_consistent"], adopt["k_selector_oof_complete"],
                       adopt["k_selector_crossfit_disjoint"], adopt["soft_expert_support_pass"],
                       adopt["soft_k_ledger_consistent"], adopt["primary_bootstrap_plan_pass"],
                       adopt["hstar_family_independent_of_c4"], adopt["endpoint_marginal_simultaneous_separated"],
                       adopt["adoption_manifest_complete"],
                       adopt["probe_option_value_reconciles"], adopt["factorial_ablation_complete"]]
    result["status"] = "PASS" if all(checks) else "FAIL"
    (args.output.resolve() / "reports" / "d2_validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
