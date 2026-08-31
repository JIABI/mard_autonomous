#!/usr/bin/env python3
"""Build the deterministic post-hoc cpg0012 score-ranking diagnostic.

The registered OPAL assignment is reported separately because it is a
multicriterion rule, not a top-n cutoff on either frozen score.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"


def auc_and_hanley_mcneil_ci(score: np.ndarray, positive: np.ndarray):
    n1 = int(positive.sum())
    n0 = int((~positive).sum())
    ranks = rankdata(score, method="average")
    auc = (ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    variance = (
        auc * (1 - auc)
        + (n1 - 1) * (q1 - auc * auc)
        + (n0 - 1) * (q2 - auc * auc)
    ) / (n1 * n0)
    se = np.sqrt(variance)
    return auc, max(0.0, auc - 1.96 * se), min(1.0, auc + 1.96 * se)


outcomes = pd.read_csv(SOURCE / "cell_painting_final_outcomes.csv")
assignments = pd.read_csv(SOURCE / "cell_painting_final_preoutcome_assignments.csv")
data = outcomes.merge(
    assignments,
    on=["unit_id", "partition", "feature_complete"],
    how="inner",
    validate="one_to_one",
)
data = data.loc[
    (data["partition"] == "FINAL_LOCK")
    & data["feature_complete"].astype(bool)
    & (data["outcome_status"] == "MEASURED")
].copy()
data["is_positive"] = data["truth"].eq("POSITIVE")

if len(data) != 11002 or int(data["is_positive"].sum()) != 6280:
    raise RuntimeError("Unexpected measured-outcome population")

baseline = float(data["is_positive"].mean())
sweep_records = []
summary_records = []

for score_name in ("predicted_gain", "predicted_positive_probability"):
    ranked = data.sort_values(
        [score_name, "unit_id"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    cumulative_positive = ranked["is_positive"].astype(int).cumsum().to_numpy()
    ns = np.arange(50, 6001, dtype=int)
    positive_counts = cumulative_positive[ns - 1]
    enrichments = (positive_counts / ns) / baseline
    for n, positive_count, enrichment in zip(ns, positive_counts, enrichments):
        sweep_records.append(
            {
                "score": score_name,
                "n": int(n),
                "positive_count": int(positive_count),
                "positive_rate": float(positive_count / n),
                "baseline_positive_rate": baseline,
                "enrichment": float(enrichment),
            }
        )

    peak_index = int(np.argmax(enrichments))
    auc, auc_low, auc_high = auc_and_hanley_mcneil_ci(
        ranked[score_name].to_numpy(), ranked["is_positive"].to_numpy()
    )
    top595_positive = int(cumulative_positive[594])
    summary_records.append(
        {
            "analysis": score_name,
            "selection_definition": "top-n rank sweep, n=50..6000",
            "measured_n": len(data),
            "positive_n": int(data["is_positive"].sum()),
            "auc": auc,
            "auc_95_low": auc_low,
            "auc_95_high": auc_high,
            "peak_n": int(ns[peak_index]),
            "peak_positive_n": int(positive_counts[peak_index]),
            "peak_enrichment": float(enrichments[peak_index]),
            "size_matched_n": 595,
            "size_matched_positive_n": top595_positive,
            "size_matched_enrichment": float((top595_positive / 595) / baseline),
        }
    )

registered = data.loc[data["opal_v5_final_test_active"].astype(bool)]
summary_records.append(
    {
        "analysis": "registered_opal_measured_subset",
        "selection_definition": "registered multicriterion assignment; measured outcomes only",
        "measured_n": len(data),
        "positive_n": int(data["is_positive"].sum()),
        "auc": np.nan,
        "auc_95_low": np.nan,
        "auc_95_high": np.nan,
        "peak_n": np.nan,
        "peak_positive_n": np.nan,
        "peak_enrichment": np.nan,
        "size_matched_n": int(len(registered)),
        "size_matched_positive_n": int(registered["is_positive"].sum()),
        "size_matched_enrichment": float(registered["is_positive"].mean() / baseline),
    }
)

pd.DataFrame(sweep_records).to_csv(
    SOURCE / "cpg0012_posthoc_score_sweep.csv", index=False, float_format="%.12g"
)
pd.DataFrame(summary_records).to_csv(
    SOURCE / "cpg0012_posthoc_score_summary.csv", index=False, float_format="%.12g"
)

print("CPG0012_POSTHOC_SCORE_SWEEP_PASS")
