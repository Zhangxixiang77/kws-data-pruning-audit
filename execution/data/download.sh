#!/bin/bash
# download.sh — fetch the public datasets used by this bundle.
# Mirrors: ModelScope (OmniData). Sizes are verified against the exact
# artifacts used in the submitted runs; a size mismatch aborts.
#
# Usage: bash data/download.sh [DEST_DIR]   (default: ./data)
# Produces:  $DEST/gscv2/   (Google Speech Commands v0.02, 105,829 wavs)
#            $DEST/esc50/   (ESC-50, 2,000 wavs + meta)
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$HERE/data}"

GSC_URL="https://modelscope.cn/datasets/OmniData/Speech_Commands/resolve/master/raw/speech_commands_v0.02.tar.gz"
GSC_SIZE=2428923189
ESC_URL="https://modelscope.cn/datasets/OmniData/ESC-50/resolve/master/raw/master.zip"
ESC_SIZE=645694304

fetch() {  # fetch URL SIZE OUTFILE
  for i in 1 2 3 4 5; do
    curl -sL -o "$3" "$1" && break
    echo "[download] retry $i: $1"; sleep 5
  done
  SZ=$(stat -c%s "$3" 2>/dev/null || echo 0)
  echo "[download] size: $SZ (expect $2)"
  [ "$SZ" = "$2" ] || { echo "[download] BAD SIZE for $1"; exit 1; }
}

# --- Google Speech Commands v0.02 ---
if [ ! -f "$DEST/gscv2/validation_list.txt" ]; then
  echo "[download] GSC v2 ..."
  mkdir -p "$DEST/gscv2"
  fetch "$GSC_URL" "$GSC_SIZE" /tmp/gsc_v002.tar.gz
  tar -xzf /tmp/gsc_v002.tar.gz -C "$DEST/gscv2" && rm -f /tmp/gsc_v002.tar.gz
else
  echo "[download] GSC v2 already present."
fi

# --- ESC-50 ---
if [ ! -f "$DEST/esc50/ESC-50-master/meta/esc50.csv" ]; then
  echo "[download] ESC-50 ..."
  mkdir -p "$DEST/esc50"
  fetch "$ESC_URL" "$ESC_SIZE" /tmp/esc50.zip
  python3 - "$DEST/esc50" <<'PY'
import sys, zipfile
with zipfile.ZipFile("/tmp/esc50.zip") as z:
    z.extractall(sys.argv[1])
PY
  rm -f /tmp/esc50.zip
else
  echo "[download] ESC-50 already present."
fi

echo "[download] done. Datasets at: $DEST"
