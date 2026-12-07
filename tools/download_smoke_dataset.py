"""Download the LibreYOLO smoke-uvylj dataset from Hugging Face."""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
local_dir = ROOT / "data" / "datasets" / "smoke"
local_dir.mkdir(parents=True, exist_ok=True)

path = snapshot_download(
    repo_id="LibreYOLO/smoke-uvylj",
    repo_type="dataset",
    local_dir=str(local_dir),
)
print("downloaded to", path)
