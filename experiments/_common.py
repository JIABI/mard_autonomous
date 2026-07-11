"""Shared helpers for the per-figure experiment entry points.

Each experiments/figX/run.py reproduces one paper figure end-to-end: it drives the
underlying pipeline in idcoh/ + scripts/, renders the figure into paper/figures/,
and records the headline numbers in paper/numbers.json. Everything is regenerated
from code -- no screenshots, no hand-typed numbers.
"""
from __future__ import annotations
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
PAPER_FIGS = PAPER / "figures"
PAPER_ED = PAPER / "extended_data"
RESULTS = ROOT / "results"


def style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 200, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
    })


def collect(src, dst_name, ed=False):
    """Copy a pipeline-produced figure into paper/figures (or extended_data)."""
    dst_dir = PAPER_ED if ed else PAPER_FIGS
    dst_dir.mkdir(parents=True, exist_ok=True)
    src = Path(src)
    if not src.exists():
        return None
    dst = dst_dir / dst_name
    shutil.copy(src, dst)
    return dst


def write_numbers(figure: str, mapping: dict):
    """Merge this figure's headline numbers into paper/numbers.json (the integrity
    spine: value + source, one entry per figure)."""
    PAPER.mkdir(parents=True, exist_ok=True)
    p = PAPER / "numbers.json"
    data = json.loads(p.read_text()) if p.exists() else {}
    data[figure] = mapping
    p.write_text(json.dumps(data, indent=2, default=float))
    return p


def savefig(fig, name, ed=False):
    (PAPER_ED if ed else PAPER_FIGS).mkdir(parents=True, exist_ok=True)
    out = (PAPER_ED if ed else PAPER_FIGS) / name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def add_smoke_arg(parser):
    parser.add_argument("--smoke", action="store_true",
                        help="fast wiring run (tiny configs); omit for the full paper numbers")
    parser.add_argument("--force", action="store_true", help="ignore cached stage JSONs")
    return parser
