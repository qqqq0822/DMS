"""Verify the generated PPT: slides, pictures, titles, notes."""

from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parent.parent
path = ROOT / "docs" / "DMS_TECH_FRAMEWORK.pptx"
prs = Presentation(str(path))

print("file:", path, f"{path.stat().st_size / 1024:.0f} KB")
print("slides:", len(prs.slides))
print("size:", prs.slide_width / 914400, "x", prs.slide_height / 914400, "in")

for i, slide in enumerate(prs.slides, 1):
    texts = []
    pictures = 0
    for shape in slide.shapes:
        if shape.shape_type == 13:
            pictures += 1
        if shape.has_text_frame and shape.text_frame.text.strip():
            texts.append(shape.text_frame.text.strip().splitlines()[0])
    title = texts[0] if texts else "(no text)"
    notes = ""
    if slide.has_notes_slide:
        notes = slide.notes_slide.notes_text_frame.text.strip().replace("\n", " ")
    print(f"{i:02d} pics={pictures} | {title[:40]} | notes={len(notes)} chars")
