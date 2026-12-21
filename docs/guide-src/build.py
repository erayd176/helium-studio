"""Render docs/Helium-Studio-Guide.pdf from guide.html.

    python3 docs/guide-src/build.py

Needs google-chrome (or chromium) and pdftotext. Renders twice: the first pass finds the page
each chapter starts on, the second one prints those numbers into the table of contents.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "Helium-Studio-Guide.pdf"
CHROME = next((c for c in ("google-chrome", "chromium", "chromium-browser") if shutil.which(c)), None)


def render(html: Path, pdf: Path) -> None:
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={profile}",
                        "--no-pdf-header-footer", "--virtual-time-budget=6000", f"--print-to-pdf={pdf}", html.as_uri()],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)


def chapter_pages(pdf: Path) -> dict[str, int]:
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    pages: dict[str, int] = {}
    for no, page in enumerate(text.split("\f"), start=1):
        for m in re.finditer(r"(?im)^\s*chapter\s+(\d+)\s*$", page):
            pages.setdefault(f"c{m.group(1)}", no)
    return pages


def main() -> int:
    if not CHROME or not shutil.which("pdftotext"):
        print("needs google-chrome (or chromium) and pdftotext")
        return 1
    src = (HERE / "guide.html").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        first = Path(tmp) / "first.pdf"
        render(HERE / "guide.html", first)
        pages = chapter_pages(first)
    wanted = re.findall(r'data-for="(c\d+)"', src)
    missing = [c for c in wanted if c not in pages]
    if missing:
        print("no page found for", missing)
        return 1
    filled = re.sub(r'data-for="(c\d+)">\d+<', lambda m: f'data-for="{m.group(1)}">{pages[m.group(1)]}<', src)
    work = HERE / "guide.build.html"
    work.write_text(filled)
    try:
        render(work, OUT)
    finally:
        work.unlink(missing_ok=True)
    if chapter_pages(OUT) != pages:
        print("page numbers moved between the two passes; check the contents page")
        return 1
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} kB), chapters start on pages", ", ".join(str(pages[c]) for c in wanted))
    return 0


if __name__ == "__main__":
    sys.exit(main())
