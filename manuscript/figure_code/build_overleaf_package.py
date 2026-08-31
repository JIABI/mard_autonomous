#!/usr/bin/env python3
"""Build the deterministic 20260831 data-dense Science Advances Overleaf ZIP."""

from __future__ import annotations

import hashlib
import json
import zipfile
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DELIVERABLES = ROOT / "deliverables"
PACKAGE = "OPAL_SA_SUBMISSION_FINAL_OVERLEAF_20260831"
ZIP_PATH = DELIVERABLES / f"{PACKAGE}.zip"
SIDECAR_PATH = DELIVERABLES / f"{PACKAGE}.zip.sha256"
ARCHIVE_TIMESTAMP = (2026, 8, 31, 12, 0, 0)

ROOT_FILES = (
    "main.tex",
    "supplementary.tex",
    "cover_letter.tex",
    "references.bib",
    "sciencemag.bst",
    "unified_citation_order.tex",
    "ONE_SENTENCE_SUMMARY.txt",
    "LICENSE",
    "README_OVERLEAF.md",
    "DATA_DENSE_FIGURE_CONTRACTS.md",
    "DATA_DENSE_FIGURE_REDRAW_LEDGER_20260831.md",
    "NUMERIC_AND_FIGURE_CONSISTENCY_REPORT.md",
    "SA_SUBMISSION_READINESS.md",
    "AUTHOR_ACTIONS_BEFORE_SUBMISSION.md",
    "CLAUDE_FINAL_REVIEW_CLOSURE_20260831.md",
    "FINAL_QA_REPORT_20260831.md",
)

FIGURES = (
    # Current six-figure main-text sequence.
    "fig1_archive_decisions.pdf",
    "fig2_cell_painting.pdf",
    "fig3_evidence_boundary.pdf",
    "fig4_executed_value.pdf",
    "fig5_lincs_ljp.pdf",
    "fig6_ctrp.pdf",
    # Supplementary sequence. The former finite-campaign main figure is S5.
    "extended_data_fig1_estimand_audit.pdf",
    "extended_data_fig1_estimand_audit_qa.json",
    "extended_data_fig2_architecture_diagnostics.pdf",
    "extended_data_fig3_exact_coverage.pdf",
    "supp_fig_finite_campaign_diagnostics.pdf",
    "fig5_finite_campaign.pdf",
    "extended_data_fig4_finite_economics.pdf",
    "supp_fig_risk_validation.pdf",
    "extended_data_fig5_d6_calibration_heterogeneity.pdf",
    "extended_data_fig6_risk_comparators.pdf",
    "extended_data_fig8_study4p_constructibility.pdf",
    "extended_data_fig7_ctrp_diagnostics.pdf",
    "extended_data_fig7_ctrp_diagnostics.svg",
    "extended_data_fig7_ctrp_diagnostics.png",
    "extended_data_fig7_ctrp_diagnostics_grayscale.png",
    "supp_fig_s10_cell_painting_real_data_validation.pdf",
    "supp_fig_cpg0012_fixed_assignment_cost_sensitivity.pdf",
    "fig1_archive_decisions_qa.json",
    "fig2_cell_painting_qa.json",
    "fig3_evidence_boundary_qa.json",
    "fig4_executed_value_qa.json",
    "fig5_lincs_ljp_qa.json",
    "fig6_ctrp_qa.json",
    "fig5_finite_campaign_qa.json",
    "supp_fig_finite_campaign_diagnostics_qa.json",
    "supp_fig_risk_validation_qa.json",
    "data_dense_figures_1_2_5_6_build_record.json",
    "data_dense_figure4_build_record.json",
    "sa_figures_3_5_and_supp_build_record.json",
    "legacy_supplementary_font_rebind_qa.json",
)

ACTIVE_CODE = (
    "sa_figstyle.py",
    "select_cell_painting_sites.py",
    # The data-dense builder imports its locked input loader from this module.
    "build_sa_figures_1_2_6.py",
    "build_sa_figures_3_5_and_supp.py",
    "build_data_dense_figures_1_2_6.py",
    "build_data_dense_figure4.py",
    "build_cpg0012_posthoc_score_sweep.py",
    "build_supp_fig_s1_estimand_audit.py",
    "build_supp_fig_s10_cell_painting_real_data.py",
    "build_supp_fig_s11_ctrp_diagnostics.py",
    "rebind_legacy_supplementary_fonts.py",
    "validate_publication_values.py",
    "qa_data_dense_text_collisions.py",
    "qa_results_release.py",
    "qa_pdf_renderability.py",
    "build_overleaf_package.py",
    "LEGACY_BUILDERS.md",
)

QA_REPORTS = (
    "visual-composer/data-dense-text-collision-qa.json",
    "visual-composer/results-release-qa.json",
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def selected_files() -> list[Path]:
    files = [ROOT / name for name in ROOT_FILES]
    files.extend(ROOT / "figures" / name for name in FIGURES)
    files.extend(ROOT / "figure_code" / name for name in ACTIVE_CODE)
    files.extend(ROOT / name for name in QA_REPORTS)
    files.extend(path for path in (ROOT / "figure_source_data").rglob("*") if path.is_file())
    # The upload package carries exactly the 40 TIFFs bound to the formal Fig. 2
    # plate.  The additional candidate-site TIFFs used during the blinded site
    # choice remain in the local/Zenodo reproduction workspace; they are not
    # needed by Overleaf and would unnecessarily enlarge the submission source.
    with (ROOT / "figure_source_data" / "main_fig2_selected_raw_asset_manifest.csv").open(newline="", encoding="utf-8") as stream:
        bound_raw_paths = {ROOT / row["local_path"] for row in csv.DictReader(stream)}
    if len(bound_raw_paths) != 40:
        raise RuntimeError(f"Formal Fig. 2 manifest must bind 40 raw TIFFs, found {len(bound_raw_paths)}")
    files.extend(bound_raw_paths)
    for directory in (
        ROOT / "figure_assets" / "cell_painting_selected_reference",
        ROOT / "figure_assets" / "compound_structures_reference",
        ROOT / "reproducibility" / "lincs_ljp",
    ):
        if directory.is_dir():
            # TeX can leave zero-byte transient files (for example *.out) in
            # compiled/. They are not evidence and must not make packaging
            # fail or enter the deterministic archive.
            files.extend(path for path in directory.rglob("*") if path.is_file() and path.stat().st_size > 0)
    unique = sorted(set(files), key=lambda path: path.relative_to(ROOT).as_posix())
    for path in unique:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty package input: {path}")
    return unique


def main() -> None:
    DELIVERABLES.mkdir(exist_ok=True)
    files = selected_files()
    records = [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        }
        for path in files
    ]
    manifest = {
        "package": PACKAGE,
        "profile": "standalone Overleaf upload; 20260831 data-dense six-main-figure SA release",
        "main_figures": [
            "fig1_archive_decisions.pdf",
            "fig2_cell_painting.pdf",
            "fig3_evidence_boundary.pdf",
            "fig4_executed_value.pdf",
            "fig5_lincs_ljp.pdf",
            "fig6_ctrp.pdf",
        ],
        "supplementary_finite_campaign_figure": "fig5_finite_campaign.pdf",
        "build_record_precedence": {
            "fig1_fig2_fig5_fig6": "figures/data_dense_figures_1_2_5_6_build_record.json",
            "fig4": "figures/data_dense_figure4_build_record.json",
            "fig3_and_supplementary_finite_risk": "figures/sa_figures_3_5_and_supp_build_record.json",
        },
        "build_record_note": (
            "The legacy fig4 entry inside sa_figures_3_5_and_supp_build_record.json is superseded "
            "by data_dense_figure4_build_record.json."
        ),
        "files": records,
        "file_count": len(records),
        "total_uncompressed_bytes": sum(record["bytes"] for record in records),
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(f"{PACKAGE}/{relative}", date_time=ARCHIVE_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        info = zipfile.ZipInfo(f"{PACKAGE}/PACKAGE_MANIFEST.json", date_time=ARCHIVE_TIMESTAMP)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o100644 << 16
        archive.writestr(info, manifest_bytes, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

    zip_hash = digest(ZIP_PATH)
    SIDECAR_PATH.write_text(f"{zip_hash}  {ZIP_PATH.name}\n", encoding="ascii")
    with zipfile.ZipFile(ZIP_PATH) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC failure: {bad}")
    print(
        json.dumps(
            {
                "code": "SA_SUBMISSION_FINAL_OVERLEAF_PACKAGE_PASS",
                "zip": str(ZIP_PATH),
                "sha256": zip_hash,
                "bytes": ZIP_PATH.stat().st_size,
                "files": len(records) + 1,
                "sidecar": str(SIDECAR_PATH),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
