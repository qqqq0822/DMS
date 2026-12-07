"""Inspect a Hugging Face dataset tree using only the standard library."""

import json
import urllib.request

REPO = "LibreYOLO/smoke-uvylj"
URL = f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true"

with urllib.request.urlopen(URL, timeout=30) as response:
    data = json.load(response)

print("entries:", len(data))
for item in data[:8]:
    print(item.get("type"), item.get("path"), item.get("size"))
print("last:", data[-1].get("path") if data else None)
