#!/usr/bin/env python3
"""Release QA for the six-figure Science Advances manuscript.

The checks are presentation and integrity checks only. They do not refit a
model, change an assignment, or create a scientific result.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Any

from PIL import Image
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
SOURCE = ROOT / "figure_source_data"
MAIN = ROOT / "main.tex"
SUPPLEMENT = ROOT / "supplementary.tex"
COMPILED = ROOT / "compiled"

MAIN_FIGURES = {
    1: "fig1_archive_decisions",
    2: "fig2_cell_painting",
    3: "fig3_evidence_boundary",
    4: "fig4_executed_value",
    5: "fig5_lincs_ljp",
    6: "fig6_ctrp",
}
SUPPLEMENT_DIAGNOSTICS = {
    "S4": "supp_fig_finite_campaign_diagnostics",
    "S5": "fig5_finite_campaign",
    "S7": "supp_fig_risk_validation",
}
MAIN_LABELS = {
    "fig:archive_decisions": "1",
    "fig:cpg_target_authorization": "2",
    "fig:n_alpha_boundary": "3",
    "fig:selector_frontier": "4",
    "fig:lincs_ljp": "5",
    "fig:ctrp": "6",
}
SUPPLEMENT_LABELS = {
    "fig:ed_estimand": "S1",
    "fig:ed_architecture": "S2",
    "fig:ed_coverage": "S3",
    "fig:finite_campaign_diagnostics": "S4",
    "fig:finite_campaign_values": "S5",
    "fig:ed_finite_economics": "S6",
    "fig:risk_validation": "S7",
    "fig:ed_d6_calibration_heterogeneity": "S8",
    "fig:ed_d6_comparators": "S9",
    "fig:ed_constructibility": "S10",
    "fig:ed_ctrp": "S11",
    "fig:cpg_real_data_validation": "S12",
    "fig:cpg_cost_sensitivity": "S13",
}
SUPPLEMENT_FIGURES = (
    "extended_data_fig1_estimand_audit.pdf",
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
    "supp_fig_s10_cell_painting_real_data_validation.pdf",
    "supp_fig_cpg0012_fixed_assignment_cost_sensitivity.pdf",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_publication_values() -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "figure_code" / "validate_publication_values.py")],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    require(
        completed.stdout.strip() == "PUBLICATION_VALUE_VALIDATION_PASS",
        "publication-value validator did not return its canonical PASS",
    )


def check_text_collisions() -> dict[str, object]:
    rebuilt_stems = ("fig1_archive_decisions", "fig2_cell_painting", "fig4_executed_value", "fig5_lincs_ljp", "fig6_ctrp")
    svg_presence = [(FIGURES / f"{stem}.svg").is_file() for stem in rebuilt_stems]
    require(all(svg_presence) or not any(svg_presence), "data-dense SVG export set is incomplete")
    if all(svg_presence):
        completed = subprocess.run(
            [sys.executable, str(ROOT / "figure_code" / "qa_data_dense_text_collisions.py")],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        require(
            completed.stdout.strip() == "DATA_DENSE_TEXT_COLLISION_QA_PASS",
            "data-dense text-collision QA did not return its canonical PASS",
        )
    report_path = ROOT / "visual-composer" / "data-dense-text-collision-qa.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    require(report.get("status") == "PASS", "data-dense text-collision report is not PASS")
    report["verification_mode"] = "recomputed from formal SVGs" if all(svg_presence) else "preserved report in PDF-only Overleaf profile"
    return report


def dereference(value: Any) -> Any:
    return value.get_object() if hasattr(value, "get_object") else value


def font_subtypes(reader: PdfReader) -> set[str]:
    subtypes: set[str] = set()
    visited: set[int] = set()

    def scan_resources(resources: Any) -> None:
        resources = dereference(resources)
        if not resources:
            return
        fonts = dereference(resources.get("/Font", {}))
        for font_reference in fonts.values():
            font = dereference(font_reference)
            subtype = str(font.get("/Subtype", ""))
            if subtype:
                subtypes.add(subtype)
        xobjects = dereference(resources.get("/XObject", {}))
        for xobject_reference in xobjects.values():
            key = int(getattr(xobject_reference, "idnum", id(xobject_reference)))
            if key in visited:
                continue
            visited.add(key)
            xobject = dereference(xobject_reference)
            if str(xobject.get("/Subtype", "")) == "/Form":
                scan_resources(xobject.get("/Resources", {}))

    for page in reader.pages:
        scan_resources(page.get("/Resources", {}))
    return subtypes


def render_pdf(pdf: Path) -> None:
    renderer = shutil.which("pdftoppm")
    require(renderer is not None, "pdftoppm is required for figure QA")
    with tempfile.TemporaryDirectory(prefix="opal_figure_qa_") as temp_dir:
        output = Path(temp_dir) / pdf.stem
        completed = subprocess.run(
            [renderer, "-f", "1", "-singlefile", "-png", "-r", "300", str(pdf), str(output)],
            capture_output=True,
            text=True,
            check=False,
        )
        require(completed.returncode == 0, f"render failed for {pdf.name}: {completed.stderr.strip()}")
        require(not completed.stderr.strip(), f"render warning for {pdf.name}: {completed.stderr.strip()}")
        require(output.with_suffix(".png").is_file(), f"renderer produced no page for {pdf.name}")


def check_figure(stem: str, display_name: str) -> dict[str, object]:
    pdf = FIGURES / f"{stem}.pdf"
    require(pdf.is_file() and pdf.stat().st_size > 0, f"missing output: {pdf}")
    reader = PdfReader(str(pdf), strict=True)
    require(len(reader.pages) == 1, f"{display_name} PDF is not one page")
    box = reader.pages[0].mediabox
    width_in = float(box.width) / 72.0
    height_in = float(box.height) / 72.0
    require(abs(width_in - 7.20) < 0.01, f"{display_name} width changed: {width_in}")
    require(abs(height_in - 6.45) < 0.01, f"{display_name} height changed: {height_in}")
    subtypes = font_subtypes(reader)
    require("/Type3" not in subtypes, f"{display_name} contains Type 3 fonts")
    render_pdf(pdf)

    qa_path = FIGURES / f"{stem}_qa.json"
    require(qa_path.is_file(), f"missing build QA record: {qa_path.name}")
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    require(float(qa["minimum_text_pt"]) >= 7.0, f"{display_name} contains text below 7 pt")
    require(int(qa["text_outside_canvas"]) == 0, f"{display_name} contains cropped text")
    recorded_pdf = qa["outputs"]["pdf"]
    require(int(recorded_pdf["bytes"]) == pdf.stat().st_size, f"{display_name} PDF size no longer matches its QA record")
    require(recorded_pdf["sha256"] == file_sha256(pdf), f"{display_name} PDF hash no longer matches its QA record")
    for source_name, expected_hash in qa.get("source_data", {}).items():
        source_path = ROOT / source_name
        require(source_path.is_file(), f"{display_name} source file is missing: {source_name}")
        require(file_sha256(source_path) == expected_hash, f"{display_name} source hash changed: {source_name}")

    record: dict[str, object] = {
        "stem": stem,
        "canvas_inches": [round(width_in, 4), round(height_in, 4)],
        "pdf_sha256": file_sha256(pdf),
        "font_subtypes": sorted(subtypes),
        "minimum_text_pt": float(qa["minimum_text_pt"]),
    }
    companions = {
        "svg": FIGURES / f"{stem}.svg",
        "png": FIGURES / f"{stem}.png",
        "grayscale": FIGURES / f"{stem}_grayscale.png",
    }
    present = {name: path.is_file() and path.stat().st_size > 0 for name, path in companions.items()}
    require(all(present.values()) or not any(present.values()), f"{display_name} has an incomplete export set")
    if all(present.values()):
        with Image.open(companions["png"]) as image:
            require(image.size == (4320, 3870), f"{display_name} color PNG size changed: {image.size}")
        with Image.open(companions["grayscale"]) as image:
            require(image.size == (4320, 3870), f"{display_name} grayscale PNG size changed: {image.size}")
        record["export_profile"] = "full-local"
        record["companion_sha256"] = {
            name: file_sha256(path) for name, path in companions.items()
        }
        qa_keys = {"svg": "svg", "png": "png", "grayscale": "grayscale_png"}
        for name, qa_key in qa_keys.items():
            recorded = qa["outputs"][qa_key]
            require(int(recorded["bytes"]) == companions[name].stat().st_size, f"{display_name} {name} size no longer matches its QA record")
            require(recorded["sha256"] == file_sha256(companions[name]), f"{display_name} {name} hash no longer matches its QA record")
    else:
        record["export_profile"] = "overleaf-pdf"
    return record


def check_figure_set() -> dict[str, dict[str, object]]:
    records: dict[str, dict[str, object]] = {}
    for number, stem in MAIN_FIGURES.items():
        records[f"Fig. {number}"] = check_figure(stem, f"Fig. {number}")
    for number, stem in SUPPLEMENT_DIAGNOSTICS.items():
        records[f"Fig. {number}"] = check_figure(stem, f"Fig. {number}")
    return records


def check_latex_architecture() -> dict[str, object]:
    main = MAIN.read_text(encoding="utf-8")
    supplement = SUPPLEMENT.read_text(encoding="utf-8")
    expected_main = [f"{stem}.pdf" for stem in MAIN_FIGURES.values()]
    observed_main = re.findall(r"\\mainfigure(?:\[[^\]]+\])?\{([^}]+)\}", main)
    require(observed_main == expected_main, f"main figure order changed: {observed_main}")
    require(len(re.findall(r"\\begin\{figure\}", main)) == 6, "main manuscript must contain six figure floats")
    require(len(re.findall(r"\\begin\{figure\}", supplement)) == 14, "Supplement must contain 14 figure environments")
    require(supplement.count(r"\ContinuedFloat") == 1, "Supplement must contain one CTRP continuation float")
    require("fig7_external_regimes.pdf" not in main, "legacy Fig. 7 remains in main.tex")
    require("fig6_risk_validation.pdf" not in main, "risk-validation figure remains in main.tex")
    for label in ("SI-fig:finite_campaign_diagnostics", "SI-fig:finite_campaign_values", "SI-fig:risk_validation"):
        require(label in main, f"main Results do not cite {label}")
    for label in ("fig:finite_campaign_diagnostics", "fig:finite_campaign_values", "fig:risk_validation"):
        require(label in supplement, f"Supplement omits {label}")
    require("Figs. S1 to S13" in main, "main Supplementary Materials count is stale")
    require("Figs. S1 to S13" in supplement, "Supplement front matter count is stale")
    compiled_maps: dict[str, object] = {}
    aux_specs = (
        (COMPILED / "main.aux", MAIN_LABELS, "main"),
        (COMPILED / "supplementary.aux", SUPPLEMENT_LABELS, "supplementary"),
    )
    for aux_path, expected_labels, name in aux_specs:
        if aux_path.is_file():
            aux = aux_path.read_text(encoding="utf-8", errors="replace")
            observed = {
                match.group(1): match.group(2)
                for match in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux)
                if match.group(1) in expected_labels
            }
            require(observed == expected_labels, f"compiled {name} figure-number map changed: {observed}")
            compiled_maps[name] = observed

    build_inputs: dict[str, object] = {}
    fls_specs = (
        (COMPILED / "main.fls", set(expected_main), "main"),
        (COMPILED / "supplementary.fls", set(SUPPLEMENT_FIGURES), "supplementary"),
    )
    for fls_path, expected_inputs, name in fls_specs:
        if fls_path.is_file():
            fls = fls_path.read_text(encoding="utf-8", errors="replace")
            observed_inputs = set(re.findall(r"^INPUT \./figures/([^\s]+\.pdf)$", fls, flags=re.MULTILINE))
            require(observed_inputs == expected_inputs, f"fresh {name} build used an unexpected figure set: {sorted(observed_inputs)}")
            build_inputs[name] = sorted(observed_inputs)

    compiled_copies: dict[str, str] = {}
    for filename in ("main.pdf", "supplementary.pdf", "cover_letter.pdf"):
        root_pdf = ROOT / filename
        compiled_pdf = COMPILED / filename
        if root_pdf.is_file() and compiled_pdf.is_file():
            root_hash = file_sha256(root_pdf)
            require(root_hash == file_sha256(compiled_pdf), f"compiled/{filename} is not the current root PDF")
            compiled_copies[filename] = root_hash
    return {
        "main_figure_count": 6,
        "supplementary_figure_count": 13,
        "supplementary_figure_environments": 14,
        "main_figure_order": expected_main,
        "new_supplementary_diagnostics": list(SUPPLEMENT_DIAGNOSTICS.values()),
        "compiled_figure_number_maps": compiled_maps,
        "fresh_build_figure_inputs": build_inputs,
        "compiled_pdf_copies": compiled_copies,
    }


def check_source_map() -> None:
    text = (SOURCE / "README.md").read_text(encoding="utf-8")
    for number in range(1, 7):
        require(f"## Main Fig. {number} " in text, f"source-data map omits Main Fig. {number}")
    require("## Main Fig. 7 " not in text, "source-data map retains a current Main Fig. 7 section")
    require("## Supplementary Fig. S5 " in text, "source-data map omits Supplementary Fig. S5")


def check_site_selection() -> dict[str, object]:
    manifest = SOURCE / "main_fig2_selected_raw_asset_manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 40, f"selected raw manifest must contain 40 channel files, found {len(rows)}")
    require({int(row["site"]) for row in rows} == {5}, "selected raw manifest is not uniformly site 5")
    require(len({row["unit_id"] for row in rows}) == 2, "selected manifest must contain two compounds")
    require(len({row["replicate_role"] for row in rows}) == 4, "selected manifest must contain four replicate roles")
    require({int(row["channel"]) for row in rows} == {1, 2, 3, 4, 5}, "selected manifest must contain W1--W5")
    require(all(re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) for row in rows), "raw manifest has an invalid SHA-256")

    with (SOURCE / "main_fig2_site_selection_scores.csv").open(newline="", encoding="utf-8") as stream:
        scores = list(csv.DictReader(stream))
    selected = [row for row in scores if row["selected"].lower() == "true"]
    require(len(scores) == 6 and len(selected) == 1 and int(selected[0]["site"]) == 5, "site-score ledger changed")

    transform = json.loads((SOURCE / "main_fig2_selected_site_transform.json").read_text(encoding="utf-8"))
    composites = transform["composites"]
    require(len(composites) == 8, "display transform must bind eight composites")
    require({int(item["site"]) for item in composites} == {5}, "display composites are not uniformly site 5")
    require("does not use predicted or realized gains" in transform["site_selection_blindness"], "display-QC blindness statement changed")

    dense_transform = json.loads((SOURCE / "main_fig2_data_dense_channel_transform.json").read_text(encoding="utf-8"))
    require(int(dense_transform["site"]) == 5, "data-dense channel transform is not bound to site 5")
    require(
        dense_transform["channel_labels"]
        == {"W1": "DNA", "W2": "ER", "W3": "RNA", "W4": "AGP", "W5": "Mito"},
        "data-dense channel labels changed",
    )
    require(set(dense_transform["channel_limits"]) == {"W1", "W2", "W3", "W4", "W5"}, "channel-limit set changed")
    require(all(len(bounds) == 2 and float(bounds[0]) < float(bounds[1]) for bounds in dense_transform["channel_limits"].values()), "invalid pooled channel limits")
    require(float(dense_transform["pixel_size_um"]) == 0.656, "Cell Painting pixel scale changed")
    return {
        "candidate_sites": 6,
        "selected_site": 5,
        "selected_raw_channels": 40,
        "selected_composites": 8,
        "displayed_channels": ["DNA", "ER", "RNA", "AGP", "Mito"],
        "selection_basis": "fixed display-only pixel QC; no predicted or realized gain",
    }


def check_svg_annotations() -> dict[str, object]:
    svg_paths = {number: FIGURES / f"{stem}.svg" for number, stem in MAIN_FIGURES.items()}
    present = [path.is_file() for path in svg_paths.values()]
    if not any(present):
        return {"status": "not included in overleaf-pdf profile"}
    require(all(present), "main SVG set is incomplete")
    svg = {
        number: path.read_text(encoding="utf-8").replace(" / ", "/")
        for number, path in svg_paths.items()
    }
    for number in (1, 2, 5, 6):
        require(svg[number].count("MEASURED ARCHIVE") == 1, f"Fig. {number} measured-archive label changed")
    require(svg[3].count("EXACT CALCULATION") == 1, "Fig. 3 exact-calculation label changed")
    for number in (4,):
        require(svg[number].count("MECHANISM SIMULATION") == 1, f"Fig. {number} simulation label changed")
    required = {
        1: ("11,002 measured outcomes", "595/11,265", "860/860", "0/254"),
        2: ("False discovery", "37.97 &gt; 35", "DNA", "Mito"),
        4: ("All 720 banks", "12.862", "487", "159", "74"),
        5: ("The calibration path identifies a broad-acquisition candidate", "All 105 components", "All point rules"),
        6: ("All seven POSITIVE families score zero", "9 nonzero scores · all 9 NULL", "245/254 scores = 0", "NCIH1563", "Vorinostat"),
    }
    for number, fragments in required.items():
        for fragment in fragments:
            require(fragment in svg[number], f"Fig. {number} omits annotation fragment: {fragment}")
    return {"status": "PASS", "checked_main_svgs": 6}


def main() -> None:
    check_publication_values()
    collision_qa = check_text_collisions()
    figures = check_figure_set()
    architecture = check_latex_architecture()
    check_source_map()
    site_selection = check_site_selection()
    annotations = check_svg_annotations()
    report = {
        "status": "PASS",
        "scope": "six-figure SA release presentation and evidence bindings",
        "figures": figures,
        "architecture": architecture,
        "cell_painting_display_site": site_selection,
        "annotations": annotations,
        "text_collision_qa": collision_qa,
        "publication_source_values": "staged CSV/JSON evidence compared with locked values by validate_publication_values.py",
        "cross_document_scope": "figure numbering, build inputs, file hashes and required source/citation bindings",
        "no_model_refit": True,
    }
    output = ROOT / "visual-composer" / "results-release-qa.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("RESULTS_RELEASE_QA_PASS")


if __name__ == "__main__":
    main()
