#!/usr/bin/env python3
"""Uppercase only the panel-label text operators in Supplementary figures.

The source PDFs are retained as vector artwork.  Each allowed replacement is
bound to a filename, PDF font resource, font size and exact label inventory so
that ordinary plot text and scientific data cannot be changed accidentally.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import fitz
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "figures"

SPECS = {
    "supp_fig_cpg0012_fixed_assignment_cost_sensitivity.pdf": ("Arial-BoldMT", 14.5, "ab"),
    "extended_data_fig1_estimand_audit.pdf": ("Arial-BoldMT", 14.5, "abc"),
    "extended_data_fig2_architecture_diagnostics.pdf": ("Arial-BoldMT", 10.0, "abc"),
    "extended_data_fig3_exact_coverage.pdf": ("Arial-BoldMT", 10.0, "ab"),
    "extended_data_fig4_finite_economics.pdf": ("Arial-BoldMT", 14.5, "ab"),
    "extended_data_fig5_d6_calibration_heterogeneity.pdf": ("Arial-BoldMT", 14.5, "abcde"),
    "extended_data_fig6_risk_comparators.pdf": ("Arial-BoldMT", 14.5, "ab"),
    "extended_data_fig7_ctrp_diagnostics.pdf": ("Arial-BoldMT", 14.5, "abcdef"),
    "extended_data_fig8_study4p_constructibility.pdf": ("DejaVuSans-Bold", 14.0, "abcd"),
}

ARIAL_BOLD = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")
DEJAVU_BOLD = Path(
    font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold"),
        fallback_to_default=False,
    )
)
FONT_FILES = {
    "Arial-BoldMT": ARIAL_BOLD,
    "DejaVuSans-Bold": DEJAVU_BOLD,
}


def uppercase_panel_labels(path: Path, font_name: str, font_size: float, labels: str) -> None:
    document = fitz.open(path)
    if document.page_count != 1:
        raise RuntimeError(f"{path.name}: expected one PDF page")

    page = document[0]
    candidates: list[dict[str, object]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                label = span["text"].strip()
                if (
                    span["font"] == font_name
                    and abs(float(span["size"]) - font_size) < 0.02
                    and label in labels
                ):
                    candidates.append(span)

    found = "".join(str(span["text"]).strip() for span in candidates)
    if found != labels:
        document.close()
        raise RuntimeError(
            f"{path.name}: expected panel labels {labels!r}, found {found!r}"
        )

    for span in candidates:
        # Panel labels occupy the white outer margin in every source figure.
        # Redaction is confined to the exact original text bounding box.
        page.add_redact_annot(fitz.Rect(span["bbox"]), fill=(1, 1, 1))
    page.apply_redactions(
        images=fitz.PDF_REDACT_IMAGE_NONE,
        graphics=fitz.PDF_REDACT_LINE_ART_NONE,
        text=fitz.PDF_REDACT_TEXT_REMOVE,
    )

    font_file = FONT_FILES[font_name]
    if not font_file.is_file():
        document.close()
        raise RuntimeError(f"Required font is unavailable: {font_file}")
    embedded_font_name = "SAUppercasePanelArial" if font_name == "Arial-BoldMT" else "SAUppercasePanelDejaVu"
    page.insert_font(fontname=embedded_font_name, fontfile=str(font_file))

    for span in candidates:
        label = str(span["text"]).strip().upper()
        color = fitz.sRGB_to_pdf(int(span["color"]))
        page.insert_text(
            fitz.Point(span["origin"]),
            label,
            fontname=embedded_font_name,
            fontfile=str(font_file),
            fontsize=float(span["size"]),
            color=color,
            overlay=True,
        )

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".pdf", dir=str(path.parent)
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        document.save(temporary_path, garbage=4, deflate=True, clean=True)
        document.close()
        os.replace(temporary_path, path)
    finally:
        if not document.is_closed:
            document.close()
        if temporary_path.exists():
            temporary_path.unlink()


def main() -> None:
    for filename, (font_name, font_size, labels) in SPECS.items():
        uppercase_panel_labels(FIGURE_DIR / filename, font_name, font_size, labels)
        print(f"{filename}: {labels.upper()}")


if __name__ == "__main__":
    main()
