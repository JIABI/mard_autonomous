#!/usr/bin/env python3
"""Restore text drawn just outside four legacy Extended Data PDF bounds.

The source graphics are unchanged: this script only enlarges their PDF page
boxes so existing vector axis titles and tick labels remain visible.  Width is
unchanged for ED1, ED3 and ED4.  ED8 gains a 38-pt left strip that is placed in
the manuscript margin, preserving the original 7.2-inch scientific canvas and
14.5-pt panel labels at final size.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figs_v2"
BACKUPS = ROOT / "working" / "original_tight_bounds"

# filename: (left padding, lower padding)
PADDING = {
    "extended_data_fig1_estimand_audit.pdf": (0.0, 20.0),
    "extended_data_fig3_exact_coverage.pdf": (0.0, 20.0),
    "extended_data_fig4_finite_economics.pdf": (0.0, 20.0),
    "extended_data_fig8_study4p_constructibility.pdf": (38.0, 8.0),
}


def restore(filename: str, left_pad: float, lower_pad: float) -> None:
    target = FIGURES / filename
    backup = BACKUPS / filename
    BACKUPS.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        shutil.copy2(target, backup)

    reader = PdfReader(str(backup))
    if len(reader.pages) != 1:
        raise ValueError(f"Expected one page in {backup}")
    page = reader.pages[0]
    box = page.mediabox
    restored = RectangleObject(
        [
            float(box.left) - left_pad,
            float(box.bottom) - lower_pad,
            float(box.right),
            float(box.top),
        ]
    )
    page.mediabox = restored
    page.cropbox = restored

    temporary = target.with_suffix(".restored.pdf")
    writer = PdfWriter()
    writer.add_page(page)
    with temporary.open("wb") as stream:
        writer.write(stream)
    temporary.replace(target)


def main() -> None:
    for filename, (left_pad, lower_pad) in PADDING.items():
        restore(filename, left_pad, lower_pad)


if __name__ == "__main__":
    main()
