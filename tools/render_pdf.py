"""Render the first pages of the framework PDF to PNG for layout checks."""

from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
pdf = ROOT / "docs" / "DMS_TECH_FRAMEWORK.pdf"
out = ROOT / "docs" / "pdf_preview"
out.mkdir(exist_ok=True)

doc = fitz.open(pdf)
print("pages", doc.page_count)
for i in range(min(3, doc.page_count)):
    pix = doc[i].get_pixmap(dpi=140)
    path = out / f"page{i + 1}.png"
    pix.save(str(path))
    print(path)
