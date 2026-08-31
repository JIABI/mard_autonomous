#!/usr/bin/env python3
"""Replace embedded DejaVu text in legacy SI PDFs with embedded Arial.

The affected PDFs predate the current Arial-only Matplotlib style.  Rebuilding
them from their historical analysis trees would change established page boxes
and layout corrections.  This script therefore performs a bounded text-layer
rebind: it removes only spans whose embedded font name contains ``DejaVu`` and
reinserts the identical Unicode string at the same baseline, direction, size,
colour and advance width using the matching Arial regular/bold/italic face.
Line art, images, plotted coordinates, labels, page boxes and all Arial spans
are left untouched.

Each input and output is recorded in a machine-readable QA manifest.  The
script also verifies that the normalized extracted text, page geometry and
page count are unchanged and that no DejaVu or Type 3 font remains.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
QA_PATH = FIGURES / "legacy_supplementary_font_rebind_qa.json"

TARGETS = (
    "extended_data_fig2_architecture_diagnostics.pdf",
    "extended_data_fig4_finite_economics.pdf",
    "extended_data_fig5_d6_calibration_heterogeneity.pdf",
    "extended_data_fig6_risk_comparators.pdf",
    "extended_data_fig7_ctrp_diagnostics.pdf",
    "extended_data_fig8_study4p_constructibility.pdf",
)

FONT_FILES = {
    "regular": Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    "bold": Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    "italic": Path("/System/Library/Fonts/Supplemental/Arial Italic.ttf"),
    "bolditalic": Path("/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_text(document: fitz.Document) -> str:
    text = "".join(
        span["text"]
        for page in document
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for span in line.get("spans", [])
    )
    # PyMuPDF's embedded Arial cmap exposes spaces and hyphens using these
    # equivalent Unicode code points.  Normalization is extraction-only; the
    # visible strings inserted into the PDF are unchanged.
    return text.replace("\u00a0", " ").replace("\u00ad", "-")


def font_style(font_name: str) -> str:
    bold = "Bold" in font_name
    italic = "Oblique" in font_name or "Italic" in font_name
    if bold and italic:
        return "bolditalic"
    if bold:
        return "bold"
    if italic:
        return "italic"
    return "regular"


def document_fonts(document: fitz.Document) -> list[dict[str, object]]:
    records: dict[tuple[object, ...], dict[str, object]] = {}
    for page in document:
        for item in page.get_fonts(full=True):
            xref, extension, font_type, base_font, resource_name, encoding, *_ = item
            key = (xref, extension, font_type, base_font, resource_name, encoding)
            records[key] = {
                "xref": int(xref),
                "extension": str(extension),
                "type": str(font_type),
                "base_font": str(base_font),
                "resource": str(resource_name),
                "encoding": str(encoding),
            }
    return list(records.values())


def rebind(path: Path) -> dict[str, object]:
    before_sha = sha256(path)
    document = fitz.open(path)
    before_text = normalized_text(document)
    before_fonts = document_fonts(document)
    page_boxes = [tuple(float(value) for value in page.rect) for page in document]
    page_count = document.page_count
    spans_replaced = 0
    styles_used: set[str] = set()

    for page in document:
        records: list[dict[str, object]] = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                direction = tuple(float(value) for value in line["dir"])
                for span in line.get("spans", []):
                    if "DejaVu" not in str(span["font"]):
                        continue
                    style = font_style(str(span["font"]))
                    quad = fitz.recover_quad(direction, span)
                    advance = math.hypot(quad.ur.x - quad.ul.x, quad.ur.y - quad.ul.y)
                    records.append(
                        {
                            "text": str(span["text"]),
                            "origin": fitz.Point(span["origin"]),
                            "bbox": fitz.Rect(span["bbox"]),
                            "size": float(span["size"]),
                            "color": fitz.sRGB_to_pdf(int(span["color"])),
                            "style": style,
                            "direction": direction,
                            "advance": advance,
                        }
                    )

        if not records:
            continue

        for record in records:
            # Transparent redactions remove only the target text object.  The
            # explicit flags protect every image and plotted vector element.
            # A centered interior rectangle is enough to select the complete
            # PDF text object for removal while avoiding an adjacent line whose
            # font bbox may touch the target math span at its ascent/descent.
            bbox = record["bbox"]
            inset_x = min(float(bbox.width) * 0.20, 1.0)
            inset_y = min(float(bbox.height) * 0.20, 1.0)
            interior = fitz.Rect(
                bbox.x0 + inset_x,
                bbox.y0 + inset_y,
                bbox.x1 - inset_x,
                bbox.y1 - inset_y,
            )
            page.add_redact_annot(interior, fill=False)
        page.apply_redactions(
            images=fitz.PDF_REDACT_IMAGE_NONE,
            graphics=fitz.PDF_REDACT_LINE_ART_NONE,
            text=fitz.PDF_REDACT_TEXT_REMOVE,
        )

        for style in sorted({str(record["style"]) for record in records}):
            font_path = FONT_FILES[style]
            if not font_path.is_file():
                raise RuntimeError(f"Required Arial face is unavailable: {font_path}")
            page.insert_font(fontname=f"SAArial_{style}", fontfile=str(font_path))
            styles_used.add(style)

        font_objects = {
            style: fitz.Font(fontfile=str(FONT_FILES[style]))
            for style in {str(record["style"]) for record in records}
        }
        for record in records:
            style = str(record["style"])
            size = float(record["size"])
            text = str(record["text"])
            raw_advance = font_objects[style].text_length(text, fontsize=size)
            x_scale = float(record["advance"]) / raw_advance if raw_advance > 0 else 1.0
            dx, dy = record["direction"]
            transform = fitz.Matrix(dx * x_scale, dy * x_scale, -dy, dx, 0, 0)
            origin = record["origin"]
            page.insert_text(
                origin,
                text,
                fontname=f"SAArial_{style}",
                fontfile=str(FONT_FILES[style]),
                fontsize=size,
                color=record["color"],
                morph=(origin, transform),
                overlay=True,
            )
        spans_replaced += len(records)

    if spans_replaced == 0:
        document.close()
        if any("DejaVu" in str(record["base_font"]) for record in before_fonts):
            raise RuntimeError(f"{path.name}: embedded DejaVu found without extractable spans")
        if any("Type 3" in str(record["type"]) for record in before_fonts):
            raise RuntimeError(f"{path.name}: Type 3 font remains embedded")
        return {
            "file": str(path.relative_to(ROOT)),
            "before_sha256": before_sha,
            "after_sha256": before_sha,
            "page_count": page_count,
            "page_boxes_points": [list(box) for box in page_boxes],
            "dejavu_spans_replaced": 0,
            "arial_styles_used": [],
            "fonts_after": before_fonts,
            "normalized_text_inventory_unchanged": True,
            "page_geometry_unchanged": True,
            "type3_absent": True,
            "dejavu_absent": True,
            "already_compliant": True,
        }

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.arial.", suffix=".pdf", dir=str(path.parent)
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        document.save(temporary, garbage=4, deflate=True, clean=True)
        document.close()

        rebuilt = fitz.open(temporary)
        after_text = normalized_text(rebuilt)
        after_boxes = [tuple(float(value) for value in page.rect) for page in rebuilt]
        fonts = document_fonts(rebuilt)
        rebuilt.close()

        # Reinserted math spans become later PDF text objects, so extraction
        # order can move even though the visible baseline is unchanged.  A
        # normalized character inventory is the order-independent invariant.
        before_inventory = Counter(char for char in before_text if not char.isspace())
        after_inventory = Counter(char for char in after_text if not char.isspace())
        if after_inventory != before_inventory:
            raise RuntimeError(f"{path.name}: normalized extracted text inventory changed")
        if len(after_boxes) != page_count:
            raise RuntimeError(f"{path.name}: page count changed")
        for before, after in zip(page_boxes, after_boxes):
            if any(abs(left - right) > 1e-5 for left, right in zip(before, after)):
                raise RuntimeError(f"{path.name}: page geometry changed: {before} -> {after}")
        if any("DejaVu" in str(record["base_font"]) for record in fonts):
            raise RuntimeError(f"{path.name}: DejaVu remains embedded")
        if any("Type 3" in str(record["type"]) for record in fonts):
            raise RuntimeError(f"{path.name}: Type 3 font remains embedded")

        os.replace(temporary, path)
    finally:
        if not document.is_closed:
            document.close()
        if temporary.exists():
            temporary.unlink()

    return {
        "file": str(path.relative_to(ROOT)),
        "before_sha256": before_sha,
        "after_sha256": sha256(path),
        "page_count": page_count,
        "page_boxes_points": [list(box) for box in page_boxes],
        "dejavu_spans_replaced": spans_replaced,
        "arial_styles_used": sorted(styles_used),
        "fonts_after": fonts,
        "normalized_text_inventory_unchanged": True,
        "page_geometry_unchanged": True,
        "type3_absent": True,
        "dejavu_absent": True,
    }


def main() -> None:
    reports = []
    for filename in TARGETS:
        target = FIGURES / filename
        if not target.is_file():
            raise FileNotFoundError(target)
        reports.append(rebind(target))
        print(f"{filename}: Arial rebind PASS")
    manifest = {
        "schema": "OPAL_LEGACY_SUPPLEMENTARY_FONT_REBIND_V1",
        "scope": list(TARGETS),
        "method": "DejaVu spans only; identical text, baseline, direction, size, colour, advance and page geometry; plotted graphics untouched",
        "status": "PASS",
        "figures": reports,
    }
    QA_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(QA_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
