"""Convert the concise technical framework Markdown to Word."""

from __future__ import annotations

import os
from pathlib import Path

import pypandoc

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
os.chdir(DOCS)

out = DOCS / "DMS_TECH_FRAMEWORK.docx"
pypandoc.convert_file(
    "DMS_TECH_FRAMEWORK.md",
    "docx",
    outputfile=str(out),
    extra_args=["--resource-path=.:.."],
)
print("wrote", out, f"({out.stat().st_size / 1024:.0f} KB)")
