#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../data/datasets/cigdet"

if [ ! -d CigDet_dataset ]; then
  if command -v unzip >/dev/null 2>&1; then
    unzip -q CigDet_dataset.zip
  else
    ~/.venvs/dms/bin/python - <<'PY'
import zipfile
with zipfile.ZipFile("CigDet_dataset.zip") as z:
    z.extractall(".")
PY
  fi
fi

echo "--- dirs ---"
find CigDet_dataset -maxdepth 2 -type d | sort
echo "--- counts ---"
echo "images: $(find CigDet_dataset -name '*.jpg' | wc -l)"
echo "labels: $(find CigDet_dataset -name '*.txt' | wc -l)"
echo "--- sample label ---"
f=$(find CigDet_dataset/train -name '*.txt' | head -1)
echo "$f"
head -3 "$f"
echo "--- sample image ---"
i=$(find CigDet_dataset/train -name '*.jpg' | head -1)
file "$i"
