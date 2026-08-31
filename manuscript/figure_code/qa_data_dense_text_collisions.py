#!/usr/bin/env python3
"""Check exported data-dense figure text for real bounding-box collisions.

Matplotlib retains dormant tick artists on axes hidden with ``axis('off')``.
Those artists are absent from the exported SVG and are excluded here. Every
reported collision therefore involves two text strings present in the formal
vector output.
"""

from __future__ import annotations

import html
import itertools
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import matplotlib as mpl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figure_code"))

from build_data_dense_figure4 import build as build_figure4  # noqa: E402
from build_data_dense_figures_1_2_6 import (  # noqa: E402
    _load_inputs,
    build_fig1,
    build_fig2,
    build_fig5,
    build_fig6,
)
from sa_figstyle import apply_style  # noqa: E402


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


@lru_cache(maxsize=None)
def exported_text(svg_path: Path) -> frozenset[str]:
    """Return exact visible text nodes from a formal SVG export.

    A raw substring search also matches numbers inside SVG path coordinates
    and style attributes.  That caused dormant Matplotlib tick artists to be
    treated as exported labels.  Parsing only ``<text>`` elements keeps the
    collision audit tied to labels that are actually present in the vector
    output.
    """

    root = ElementTree.parse(svg_path).getroot()
    return frozenset(
        normalize("".join(element.itertext()))
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1] == "text"
    )


def exported(svg_path: Path, text: str) -> bool:
    value = normalize(text)
    return bool(value) and value in exported_text(svg_path)


def collisions(fig: mpl.figure.Figure, svg_path: Path) -> list[dict[str, object]]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    items: list[tuple[str, mpl.transforms.Bbox]] = []
    for artist in fig.findobj(mpl.text.Text):
        value = artist.get_text().strip()
        if not artist.get_visible() or not value or not exported(svg_path, value):
            continue
        items.append((value, artist.get_window_extent(renderer=renderer)))

    found: list[dict[str, object]] = []
    for (left_text, left), (right_text, right) in itertools.combinations(items, 2):
        x0 = max(left.x0, right.x0)
        y0 = max(left.y0, right.y0)
        x1 = min(left.x1, right.x1)
        y1 = min(left.y1, right.y1)
        if x1 <= x0 or y1 <= y0:
            continue
        area = float((x1 - x0) * (y1 - y0))
        if area > 30.0:
            found.append(
                {
                    "left": normalize(left_text),
                    "right": normalize(right_text),
                    "intersection_pixels_at_builder_dpi": area,
                }
            )
    return found


def main() -> None:
    apply_style()
    inputs = _load_inputs()
    builders = {
        "fig1_archive_decisions": lambda: build_fig1(inputs)[0],
        "fig2_cell_painting": lambda: build_fig2(inputs)[0],
        "fig4_executed_value": lambda: build_figure4()[0],
        "fig5_lincs_ljp": lambda: build_fig5(inputs)[0],
        "fig6_ctrp": lambda: build_fig6(inputs)[0],
    }
    report: dict[str, object] = {"status": "PASS", "figures": {}}
    for stem, builder in builders.items():
        svg_path = ROOT / "figures" / f"{stem}.svg"
        if not svg_path.is_file():
            raise RuntimeError(f"Missing formal SVG: {svg_path}")
        fig = builder()
        found = collisions(fig, svg_path)
        mpl.pyplot.close(fig)
        if found:
            raise RuntimeError(f"Exported text collision in {stem}: {found}")
        report["figures"][stem] = {"exported_text_collisions": 0}
    output = ROOT / "visual-composer" / "data-dense-text-collision-qa.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("DATA_DENSE_TEXT_COLLISION_QA_PASS")


if __name__ == "__main__":
    main()
