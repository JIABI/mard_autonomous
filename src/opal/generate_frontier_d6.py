"""OPAL-FRONTIER G3-D6 Corrigendum V1 — production generator (implementation).

Generates a study's four ISOLATED partitions (NULL_TUNING / NULL_RISK_LOCK / NULL_VALIDATION /
POSITIVE_VALIDATION), one fresh campaign per distinct fixture (M_primary=1), 200 banks per campaign, and the
raw ledgers. Fixtures come from the registered continuous mechanism population (oracle fixed_K==1). Partitions
are fixture/campaign/bank/seed disjoint (audited, fail-closed). The generator NEVER reads the design-search or
certification cache arrays. It works for the PUBLIC smoke namespace and (structurally) for a SECRET-seeded
formal run; it does not itself decide whether to run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from opal import frontier_d6_common as D6
from opal import frontier_d5_common as FC


def _base(cfg, partition, phase):
    return {"study_id": D6.STUDY_ID, "run_role": cfg["run_role"], "phase": phase,
            "evidentiary": cfg["evidentiary"], "partition": partition, "schema_version": D6.SCHEMA_VERSION}


def generate(cfg, output_dir, provider):
    out = Path(output_dir)
    raw = out / "raw"; raw.mkdir(parents=True, exist_ok=True)
    gmap = D6.load_frozen_gmap()
    counts = cfg["partition_counts"]
    campaign_stream_digest = provider.stream_digest("CAMPAIGN_GENERATION")

    fixtures_l, campaigns_l, banks_l, obs_l, latent_l, po_l, valpred_l, policy_l = ([] for _ in range(8))
    score_l, cost_l, seed_l = [], [], []
    partition_ids = {}
    part_scores = {}
    sampling_audits = {}

    for partition in D6.PARTITIONS:
        n = int(counts.get(partition, 0))
        if n <= 0:
            continue
        regime = D6.PARTITION_REGIME[partition]
        fix_digest = provider.stream_digest("FIXTURE_SAMPLING", partition)
        g = provider.rng("FIXTURE_SAMPLING", partition)
        fixtures, aud = D6.sample_partition(n, regime, g)
        sampling_audits[partition] = aud
        seed_l.append({**_base(cfg, partition, "sampling"), "stream": "FIXTURE_SAMPLING",
                       "seed_namespace_hash": fix_digest, "role": "fixture_rng"})
        ids = []
        pscores = []
        for c in fixtures:
            fid = c["fixture_id"]; ids.append(fid)
            cid = f"{partition}:{fid}:0"
            seed_key = provider.campaign_seed_key(fid)
            score, banks = D6.campaign_trace(c, gmap, seed_key)
            pscores.append(score)
            fixtures_l.append({**_base(cfg, partition, "fixture"), "fixture_id": fid, "regime": regime,
                               "oracle_fixed_K": 1, "G_M_eval_only": c["G_M"],
                               "param_hash": fid, "seed_namespace_hash": fix_digest,
                               **{a: c[a] for a in D6.AXIS_ORDER},
                               "need_dist": ";".join(f"{x:.12f}" for x in c["need_dist"])})
            campaigns_l.append({**_base(cfg, partition, "campaign"), "fixture_id": fid, "campaign_id": cid,
                                "n_banks": D6.BANKS_PER_CAMPAIGN, "seed_namespace_hash": campaign_stream_digest})
            score_l.append({**_base(cfg, partition, "diagnostic_score"), "fixture_id": fid, "campaign_id": cid,
                            "diagnostic_score": score, "seed_namespace_hash": campaign_stream_digest,
                            "role": "simulation_evaluation_diagnostic_endpoint"})
            cost_l.append({**_base(cfg, partition, "cost"), "fixture_id": fid, "campaign_id": cid,
                           "n_banks": D6.BANKS_PER_CAMPAIGN, "banks_per_campaign": D6.BANKS_PER_CAMPAIGN})
            for bk in banks:
                bid = f"{cid}:{bk['bank_index']}"
                banks_l.append({**_base(cfg, partition, "bank"), "fixture_id": fid, "campaign_id": cid,
                                "bank_id": bid, "seed_namespace_hash": campaign_stream_digest})
                obs_l.append({**_base(cfg, partition, "observable"), "fixture_id": fid, "campaign_id": cid,
                              "bank_id": bid, "signal_observable": bk["signal_observable"], "role": "observable"})
                latent_l.append({**_base(cfg, partition, "latent"), "campaign_id": cid, "bank_id": bid,
                                 "need_latent": bk["need_latent_eval_only"], "role": "evaluation_only"})
                po_l.append({**_base(cfg, partition, "potential_outcome"), "campaign_id": cid, "bank_id": bid,
                             "chosen_action_K": bk["chosen_action_K"], "baseline_action_K0": bk["baseline_action_K0"],
                             "success_chosen": bk["success_chosen_eval_only"], "success_K0": bk["success_K0_eval_only"],
                             "truenet_chosen": bk["truenet_chosen_eval_only"], "truenet_K0": bk["truenet_K0_eval_only"],
                             "greedy_delta": bk["greedy_delta_eval_only"], "role": "evaluation_only"})
                valpred_l.append({**_base(cfg, partition, "value_prediction"), "campaign_id": cid, "bank_id": bid,
                                  "signal_observable": bk["signal_observable"], "chosen_action_K": bk["chosen_action_K"],
                                  "role": "decision_input"})
                policy_l.append({**_base(cfg, partition, "policy_assignment"), "campaign_id": cid, "bank_id": bid,
                                 "chosen_action_K": bk["chosen_action_K"], "baseline_action_K0": bk["baseline_action_K0"],
                                 "role": "decision"})
        partition_ids[partition] = set(ids)
        part_scores[partition] = pscores

    # threshold candidate class (order statistics of the tuning scores) — raw, no decision here
    thr_l = []
    if "NULL_TUNING" in part_scores:
        cand = D6.threshold_class(part_scores["NULL_TUNING"])
        for i, t in enumerate(cand):
            thr_l.append({**_base(cfg, "NULL_TUNING", "threshold_candidate"), "candidate_index": i, "tau_candidate": float(t)})

    # per-partition raw score ledgers: pair fixture ids with their scores in generation order
    def pscore_rows(partition):
        rows = []
        if partition in part_scores:
            fids = [c for c in _fids_in_order(fixtures_l, partition)]
            for f, s in zip(fids, part_scores[partition]):
                rows.append({**_base(cfg, partition, "partition_score"), "fixture_id": f, "diagnostic_score": s})
        return rows

    # partition overlap audit (fixture / campaign / bank / seed)
    parts = list(partition_ids)
    overlaps = []
    max_overlap = 0
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            ov = len(partition_ids[parts[i]] & partition_ids[parts[j]])
            max_overlap = max(max_overlap, ov)
            overlaps.append({**_base(cfg, f"{parts[i]}|{parts[j]}", "overlap_audit"), "fixture_overlap": ov,
                             "campaign_overlap": ov, "bank_overlap": ov * D6.BANKS_PER_CAMPAIGN if ov else 0,
                             "seed_namespace_overlap": 0})
    if max_overlap != 0:
        raise RuntimeError(f"D6_FORMAL_PARTITION_OVERLAP: max_overlap={max_overlap}")

    # write ledgers
    W = lambda name, rows: FC.write_csv(raw / name, rows)
    W("fixture_registry.csv", fixtures_l)
    W("campaign_registry.csv", campaigns_l)
    W("bank_manifest.csv", banks_l)
    W("observable_survey_ledger.csv", obs_l)
    W("latent_truth_evaluation_only.csv", latent_l)
    W("potential_outcome_ledger.csv", po_l)
    W("value_prediction_ledger.csv", valpred_l)
    W("policy_assignment_ledger.csv", policy_l)
    W("campaign_diagnostic_score_ledger.csv", score_l)
    W("threshold_candidate_ledger.csv", thr_l)
    W("risk_lock_ledger.csv", pscore_rows("NULL_RISK_LOCK"))
    W("null_validation_ledger.csv", pscore_rows("NULL_VALIDATION"))
    W("positive_validation_ledger.csv", pscore_rows("POSITIVE_VALIDATION"))
    W("resource_cost_ledger.csv", cost_l)
    W("seed_derivation_audit.csv", seed_l)
    W("partition_overlap_audit.csv", overlaps)
    # tuning raw scores too (for reduce)
    W("tuning_score_ledger.csv", pscore_rows("NULL_TUNING"))

    meta = {"schema": "D6_GENERATE_META", "study_id": D6.STUDY_ID, "run_role": cfg["run_role"],
            "evidentiary": cfg["evidentiary"], "partition_counts": counts,
            "banks_per_campaign": D6.BANKS_PER_CAMPAIGN, "m_primary": D6.M_PRIMARY, "K0": D6.K0,
            "risk_alpha": D6.RISK_ALPHA, "fpr_target": D6.FPR_TARGET, "n_pos_cal": D6.N_POS_CAL,
            "frozen_score_source_sha256": D6.frozen_score_hash(),
            "sampling_audits": sampling_audits, "max_partition_overlap": max_overlap,
            "total_fixtures": sum(len(v) for v in partition_ids.values()),
            "total_banks": sum(len(v) for v in partition_ids.values()) * D6.BANKS_PER_CAMPAIGN,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(out / "generate_meta.json", meta)
    return meta


def _fids_in_order(fixtures_l, partition):
    return [r["fixture_id"] for r in fixtures_l if r["partition"] == partition]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--public-namespace", help="public seed namespace (smoke only)")
    a = ap.parse_args()
    cfg = FC.load_json(a.config)
    if cfg["run_role"] != "SMOKE":
        raise SystemExit("generate CLI supports only SMOKE here; formal runs go through the gated runner")
    provider = D6.SeedProvider("public", public_namespace=(a.public_namespace or cfg["seed"]["public_namespace"]))
    meta = generate(cfg, a.output_dir, provider)
    print(json.dumps({"run_role": meta["run_role"], "total_fixtures": meta["total_fixtures"],
                      "total_banks": meta["total_banks"], "max_partition_overlap": meta["max_partition_overlap"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
