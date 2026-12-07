"""Verify the concise framework docx."""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
path = ROOT / "docs" / "DMS_TECH_FRAMEWORK.docx"
z = zipfile.ZipFile(path)
media = [n for n in z.namelist() if n.startswith("word/media/")]
xml = z.read("word/document.xml").decode("utf-8", "ignore")
print("file:", path, f"{path.stat().st_size / 1024:.0f} KB")
print("embedded images:", len(media))
print("tables:", xml.count("<w:tbl>"))
print("drawing refs:", xml.count("<w:drawing>"))
print("document.xml chars:", len(xml))
