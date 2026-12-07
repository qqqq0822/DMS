#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
mkdir -p data/datasets/cigdet
cd data/datasets/cigdet

URL="https://data.mendeley.com/public-files/datasets/6hyrr8typ7/files/24e3327e-155e-4565-ab44-8b45dc6445ee/file_downloaded"

if [ ! -s CigDet_dataset.zip ]; then
  curl -L --retry 3 -o CigDet_dataset.zip "$URL"
fi

ls -lh CigDet_dataset.zip
echo "--- zip listing ---"
if command -v unzip >/dev/null 2>&1; then
  unzip -l CigDet_dataset.zip | head -40
else
  ~/.venvs/dms/bin/python - <<'PY'
import zipfile
with zipfile.ZipFile("CigDet_dataset.zip") as z:
    for name in z.namelist()[:40]:
        print(name)
PY
fi
