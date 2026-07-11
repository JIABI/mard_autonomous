"""Release hygiene gate: fail on any exploratory codename or stub marker.
Run from the release root: `python scripts/check_release.py`."""
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# case-insensitive codename substrings; "c0" is checked lowercase-only (matplotlib "C0")
FORBIDDEN_CI = ['audit', 'rethink', 'rv2', 'gateA', 'gate_a', 'dpilot', 'phase', 'n23', 'n4', 'smoke_fixture', 'icwm', 'idcoh']
FORBIDDEN_CS = ["c0"]
MARKERS = ['TODO', 'FIXME', 'XXX', 'PLACEHOLDER', 'NotImplemented', 'raise NotImplementedError']
SKIP = {".git", "__pycache__", "data", "results", "paper", ".github"}


def files():
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".sh", ".md", ".toml", ".cff", ".yml", ".yaml"):
            if not any(part in SKIP for part in p.relative_to(ROOT).parts):
                yield p


def main():
    hits = []
    for p in files():
        if p.name == "check_release.py":
            continue
        txt = p.read_text(errors="ignore")
        low = txt.lower()
        for tok in FORBIDDEN_CI:
            for m in re.finditer(re.escape(tok.lower()), low):
                ln = txt[:m.start()].count("\n") + 1
                hits.append((p.relative_to(ROOT), ln, tok))
        for tok in FORBIDDEN_CS:
            for m in re.finditer(re.escape(tok), txt):
                ln = txt[:m.start()].count("\n") + 1
                hits.append((p.relative_to(ROOT), ln, tok))
        for tok in MARKERS:
            for m in re.finditer(re.escape(tok), txt):
                ln = txt[:m.start()].count("\n") + 1
                hits.append((p.relative_to(ROOT), ln, tok))
    if hits:
        print(f"check_release: FAIL ({len(hits)} hits)")
        for f, ln, tok in hits[:80]:
            print(f"  {f}:{ln}: {tok!r}")
        sys.exit(1)
    print("check_release: OK (no forbidden codenames or stub markers)")


if __name__ == "__main__":
    main()
