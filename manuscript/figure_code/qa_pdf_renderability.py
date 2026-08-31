#!/usr/bin/env python3
"""Render every submitted PDF page and reject malformed content streams."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_NAMES = ("main.pdf", "supplementary.pdf")


def _documents() -> tuple[Path, ...]:
    direct = tuple(ROOT / name for name in DOCUMENT_NAMES)
    if all(path.is_file() for path in direct):
        return direct
    return tuple(ROOT / "compiled" / name for name in DOCUMENT_NAMES)


def _run(command: list[str], label: str) -> None:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 or result.stderr:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise SystemExit(f"PDF_RENDERABILITY_QA_FAIL|{label}|{detail}")


def main() -> None:
    renderer = shutil.which("pdftoppm")
    ghostscript = shutil.which("gs")
    extractor = shutil.which("pdftotext")
    if renderer is None:
        raise SystemExit("PDF_RENDERABILITY_QA_FAIL|missing tool|pdftoppm")
    if ghostscript is None:
        raise SystemExit("PDF_RENDERABILITY_QA_FAIL|missing tool|gs")

    with tempfile.TemporaryDirectory(prefix="opal_pdf_qa_") as temporary:
        temporary_path = Path(temporary)
        for document in _documents():
            if not document.is_file():
                raise SystemExit(f"PDF_RENDERABILITY_QA_FAIL|missing|{document.name}")
            prefix = temporary_path / document.stem
            _run(
                [renderer, "-png", "-r", "36", str(document), str(prefix)],
                f"render {document.name}",
            )
            rendered = sorted(temporary_path.glob(f"{document.stem}-*.png"))
            if not rendered:
                raise SystemExit(f"PDF_RENDERABILITY_QA_FAIL|no pages|{document.name}")
            gs_pattern = temporary_path / f"{document.stem}-gs-%03d.png"
            _run(
                [
                    ghostscript,
                    "-q",
                    "-dSAFER",
                    "-dBATCH",
                    "-dNOPAUSE",
                    "-sDEVICE=png16m",
                    "-r36",
                    f"-sOutputFile={gs_pattern}",
                    str(document),
                ],
                f"ghostscript render {document.name}",
            )
            if not sorted(temporary_path.glob(f"{document.stem}-gs-*.png")):
                raise SystemExit(f"PDF_RENDERABILITY_QA_FAIL|no Ghostscript pages|{document.name}")
            try:
                reader = PdfReader(str(document), strict=True)
                for page in reader.pages:
                    contents = page.get_contents()
                    if contents is not None:
                        contents.get_data()
            except Exception as error:
                raise SystemExit(
                    f"PDF_RENDERABILITY_QA_FAIL|strict content decode {document.name}|{error}"
                ) from error
            if extractor is not None:
                _run(
                    [extractor, str(document), str(temporary_path / f"{document.stem}.txt")],
                    f"text {document.name}",
                )

    print("PDF_RENDERABILITY_QA_PASS")


if __name__ == "__main__":
    main()
