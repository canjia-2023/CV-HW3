#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

MAGIC123_ROOT="${MAGIC123_ROOT:-$ROOT_DIR/third_party/Magic123}"
SOURCE_DIR="$ROOT_DIR/data/object_c"
DATA_DIR="$MAGIC123_ROOT/data/hw3_object_c/cup"
DOWNLOAD_WEIGHTS=0
HF_BASE="${HF_BASE:-https://huggingface.co}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-dir) SOURCE_DIR="$2"; shift 2 ;;
    --magic123-root) MAGIC123_ROOT="$2"; DATA_DIR="$MAGIC123_ROOT/data/hw3_object_c/cup"; shift 2 ;;
    --download-weights) DOWNLOAD_WEIGHTS=1; shift ;;
    --hf-base) HF_BASE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$DATA_DIR" "$MAGIC123_ROOT/pretrained/zero123" "$MAGIC123_ROOT/pretrained/midas"
cp "$SOURCE_DIR/cup.jpg" "$DATA_DIR/image.jpg"
cp "$SOURCE_DIR/input_rgba.png" "$DATA_DIR/rgba.png"

python -m pip install easydict

if [[ "$DOWNLOAD_WEIGHTS" -eq 1 ]]; then
  curl -L --retry 10 --retry-delay 5 -C - \
    -o "$MAGIC123_ROOT/pretrained/zero123/105000.ckpt" \
    "$HF_BASE/cvlab/zero123-weights/resolve/main/105000.ckpt"
  curl -L --retry 10 --retry-delay 5 -C - \
    -o "$MAGIC123_ROOT/pretrained/midas/dpt_beit_large_512.pt" \
    "https://github.com/isl-org/MiDaS/releases/download/v3_1/dpt_beit_large_512.pt"
fi

echo "Object C input prepared under: $DATA_DIR"
