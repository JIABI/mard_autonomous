#!/usr/bin/env python3
"""Build the compact all-POSITIVE CTRP dose-response source for Main Fig. 7.

The seven locked POSITIVE families and four frozen compounds are taken from
the locked figure-source matrix.  Measured concentration--viability points
are then selected from the pinned CTRP v2 pre-QC archive by the corresponding
experiment and compound identifiers.  The locked normalized AUC values are
cross-checked against the independent-evaluation ledger before export.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figure_source_data"
G3 = ROOT.parents[1] / "CODE_AND_RESULTS" / "OPAL_G3"
CTRP = (
    G3
    / "external_data"
    / "hte"
    / "HTE03_CTRP"
    / "extracted"
    / "CTRPv2.0_2015_ctd2_ExpandedDataset"
)
LOCKED = (
    G3
    / "outputs"
    / "opal_hte04_ctrp_independent_evaluation_v1"
    / "raw"
)

PRE_QC = CTRP / "v20.data.per_cpd_pre_qc.txt"
EXPERIMENT_META = CTRP / "v20.meta.per_experiment.txt"
PRE_QC_SHA256 = "d3dd8af055aabd2c6bc649fe387616326f4f94b5f4213ea58965574bfc03b403"
EXPERIMENT_META_SHA256 = "6b4e60da8b75db8301c3448e0f2261be7295a5978da1bb17db3711a52ac0463f"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    assert sha256_file(PRE_QC) == PRE_QC_SHA256, "Pinned CTRP pre-QC source changed."
    assert sha256_file(EXPERIMENT_META) == EXPERIMENT_META_SHA256, (
        "Pinned CTRP experiment metadata changed."
    )

    structures = pd.read_csv(
        SOURCE / "extended_data_fig7a_frozen_compound_structures.csv"
    ).sort_values("display_order")
    matrix = pd.read_csv(
        SOURCE / "extended_data_fig7a_locked_positive_auc_matrix.csv"
    ).sort_values(["row_order", "display_order"])
    locked = pd.read_csv(LOCKED / "locked_response_outcomes.csv")

    family_ids = sorted(matrix["family_id"].astype(int).unique().tolist())
    compound_ids = structures["master_cpd_id"].astype(int).tolist()
    assert len(family_ids) == 7 and len(compound_ids) == 4
    assert len(matrix) == 28

    locked_positive = locked[
        locked["family_id"].astype(int).isin(family_ids)
        & locked["master_cpd_id"].astype(int).isin(compound_ids)
    ].copy()
    assert len(locked_positive) == 28
    check = matrix.merge(
        locked_positive[
            [
                "family_id",
                "master_cpd_id",
                "normalized_auc",
                "n_curve_repeats",
                "source_rows_sha256",
            ]
        ],
        on=["family_id", "master_cpd_id"],
        suffixes=("_compact", "_locked"),
        validate="one_to_one",
    )
    assert np.allclose(
        check["normalized_auc_compact"], check["normalized_auc_locked"], atol=1e-12
    )
    assert check["n_curve_repeats_compact"].eq(
        check["n_curve_repeats_locked"]
    ).all()
    assert check["source_rows_sha256_compact"].eq(
        check["source_rows_sha256_locked"]
    ).all()

    experiment_meta = pd.read_csv(EXPERIMENT_META, sep="\t")
    experiment_map = (
        experiment_meta[
            experiment_meta["master_ccl_id"].astype(int).isin(family_ids)
        ][["experiment_id", "master_ccl_id"]]
        .drop_duplicates()
        .rename(columns={"master_ccl_id": "family_id"})
    )
    assert experiment_map.groupby("family_id")["experiment_id"].nunique().eq(1).all()
    assert set(experiment_map["family_id"].astype(int)) == set(family_ids)
    experiment_ids = set(experiment_map["experiment_id"].astype(int))

    usecols = [
        "experiment_id",
        "qc_type",
        "num_conc_pts",
        "cpd_avg_pv",
        "cpd_conc_umol",
        "master_cpd_id",
    ]
    selected_chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(PRE_QC, sep="\t", usecols=usecols, chunksize=500_000):
        keep = chunk[
            chunk["experiment_id"].astype(int).isin(experiment_ids)
            & chunk["master_cpd_id"].astype(int).isin(compound_ids)
        ]
        if not keep.empty:
            selected_chunks.append(keep.copy())
    dose = pd.concat(selected_chunks, ignore_index=True)
    dose = dose.merge(
        experiment_map.assign(
            experiment_id=lambda frame: frame["experiment_id"].astype(int),
            family_id=lambda frame: frame["family_id"].astype(int),
        ),
        on="experiment_id",
        validate="many_to_one",
    )
    dose = dose.merge(
        structures[["master_cpd_id", "cpd_name", "display_order"]],
        on="master_cpd_id",
        validate="many_to_one",
    )
    dose = dose.merge(
        matrix[
            [
                "family_id",
                "master_cpd_id",
                "ccl_name",
                "row_order",
                "normalized_auc",
                "source_rows_sha256",
            ]
        ].rename(columns={"source_rows_sha256": "auc_source_rows_sha256"}),
        on=["family_id", "master_cpd_id"],
        validate="many_to_one",
    )
    dose["raw_pre_qc_source_sha256"] = PRE_QC_SHA256
    dose["experiment_metadata_sha256"] = EXPERIMENT_META_SHA256

    curve_keys = ["family_id", "master_cpd_id"]
    curve_counts = dose.groupby(curve_keys).size()
    curve_qc = dose.groupby(curve_keys)["qc_type"].nunique()
    declared_counts = dose.groupby(curve_keys)["num_conc_pts"].nunique()
    assert len(dose) == 433
    assert len(curve_counts) == 28
    assert curve_counts.value_counts().to_dict() == {16: 25, 15: 1, 10: 1, 8: 1}
    assert curve_qc.eq(1).all() and declared_counts.eq(1).all()
    assert (
        dose.groupby(curve_keys)["num_conc_pts"].first().astype(int)
        == curve_counts.astype(int)
    ).all()
    qc_by_curve = dose.groupby(curve_keys)["qc_type"].first().astype(int)
    assert qc_by_curve.value_counts().to_dict() == {0: 26, 3: 2}
    assert curve_counts[curve_counts.lt(16)].to_dict() == {
        (651, 411737): 8,
        (1285, 36599): 15,
        (1285, 411737): 10,
    }
    assert set(qc_by_curve[qc_by_curve.eq(3)].index.tolist()) == {
        (48, 36599),
        (651, 36599),
    }
    assert not dose.duplicated(["family_id", "master_cpd_id", "cpd_conc_umol"]).any()

    dose = dose.sort_values(
        ["display_order", "row_order", "cpd_conc_umol", "experiment_id"]
    )
    output_columns = [
        "family_id",
        "ccl_name",
        "row_order",
        "experiment_id",
        "master_cpd_id",
        "cpd_name",
        "display_order",
        "qc_type",
        "num_conc_pts",
        "cpd_conc_umol",
        "cpd_avg_pv",
        "normalized_auc",
        "auc_source_rows_sha256",
        "raw_pre_qc_source_sha256",
        "experiment_metadata_sha256",
    ]
    output = SOURCE / "main_fig6_ctrp_all_positive_dose_response.csv"
    dose[output_columns].to_csv(
        output, index=False, float_format="%.12g", lineterminator="\n"
    )
    print(
        f"Wrote {output}: {len(dose)} observations, "
        f"{len(curve_counts)} curves, {len(family_ids)} families."
    )


if __name__ == "__main__":
    main()
