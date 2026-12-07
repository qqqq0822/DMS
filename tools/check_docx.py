"""Inspect the generated docx: embedded images, tables and size."""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
path = ROOT / "docs" / "DMS_SYSTEM_DESIGN.docx"
z = zipfile.ZipFile(path)
media = [n for n in z.namelist() if n.startswith("word/media/")]
xml = z.read("word/document.xml").decode("utf-8", "ignore")
print("file:", path, f"{path.stat().st_size / 1024:.0f} KB")
print("embedded images:", len(media))
for name in media:
    print("  ", name)
print("tables:", xml.count("<w:tbl>"))
print("drawing refs:", xml.count("<w:drawing>"))
print("literal width attrs:", xml.count("{width="))
print("document.xml chars:", len(xml))
