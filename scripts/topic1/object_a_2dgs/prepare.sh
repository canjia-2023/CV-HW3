#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

SOURCE_DIR="$ROOT_DIR/data/object_a"
TARGET_DIR="$ROOT_DIR/data/object_a_sparse1"
SPARSE_INDEX=1
COLMAP_BIN="${COLMAP_BIN:-colmap}"
SKIP_UNDISTORT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-dir) SOURCE_DIR="$2"; shift 2 ;;
    --target-dir) TARGET_DIR="$2"; shift 2 ;;
    --sparse-index) SPARSE_INDEX="$2"; shift 2 ;;
    --colmap) COLMAP_BIN="$2"; shift 2 ;;
    --skip-undistort) SKIP_UNDISTORT=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

INPUT_DIR="$SOURCE_DIR/input"
SPARSE_DIR="$SOURCE_DIR/distorted/sparse/$SPARSE_INDEX"
TXT_DIR="$TARGET_DIR/sparse${SPARSE_INDEX}_txt"
MIXED_INPUT_DIR="$TARGET_DIR/input_mixed"
TARGET_SPARSE_DIR="$TARGET_DIR/sparse"
TARGET_SPARSE0_DIR="$TARGET_SPARSE_DIR/0"

[[ -d "$INPUT_DIR" ]] || { echo "Missing source input images: $INPUT_DIR" >&2; exit 1; }
[[ -f "$SPARSE_DIR/images.bin" ]] || { echo "Missing COLMAP sparse model: $SPARSE_DIR" >&2; exit 1; }

mkdir -p "$TARGET_DIR" "$TXT_DIR" "$MIXED_INPUT_DIR"

echo "Exporting COLMAP sparse model to TXT"
"$COLMAP_BIN" model_converter \
  --input_path "$SPARSE_DIR" \
  --output_path "$TXT_DIR" \
  --output_type TXT

python - "$TXT_DIR/cameras.txt" "$TXT_DIR/images.txt" "$INPUT_DIR" "$MIXED_INPUT_DIR" <<'PY'
from pathlib import Path
import shutil
import sys

from PIL import Image

cameras_txt = Path(sys.argv[1])
images_txt = Path(sys.argv[2])
input_dir = Path(sys.argv[3])
output_dir = Path(sys.argv[4])

camera_sizes = {}
for line in cameras_txt.read_text(encoding="utf-8").splitlines():
    if not line or line.startswith("#"):
        continue
    parts = line.split()
    if len(parts) >= 4:
        camera_sizes[parts[0]] = (int(parts[2]), int(parts[3]))

lines = [line for line in images_txt.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
prepared = copied = resized = 0
for i in range(0, len(lines), 2):
    parts = lines[i].split()
    if len(parts) < 10:
        continue
    camera_id = parts[8]
    image_name = parts[9]
    src = input_dir / image_name
    dst = output_dir / image_name
    if camera_id not in camera_sizes:
        raise RuntimeError(f"Missing camera {camera_id} for {image_name}")
    if not src.exists():
        raise FileNotFoundError(src)
    width, height = camera_sizes[camera_id]
    with Image.open(src) as img:
        if img.size == (width, height):
            shutil.copy2(src, dst)
            copied += 1
        else:
            img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS).save(dst)
            resized += 1
    prepared += 1

print(f"Prepared images: {prepared} copied={copied} resized={resized}")
PY

if [[ "$SKIP_UNDISTORT" -eq 0 ]]; then
  "$COLMAP_BIN" image_undistorter \
    --image_path "$MIXED_INPUT_DIR" \
    --input_path "$SPARSE_DIR" \
    --output_path "$TARGET_DIR" \
    --output_type COLMAP
fi

mkdir -p "$TARGET_SPARSE0_DIR"
for file in cameras.bin images.bin points3D.bin frames.bin rigs.bin; do
  [[ -f "$TARGET_SPARSE_DIR/$file" ]] && cp -f "$TARGET_SPARSE_DIR/$file" "$TARGET_SPARSE0_DIR/$file"
done

echo "Prepared 2DGS dataset: $TARGET_DIR"
