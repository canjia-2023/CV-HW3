#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

ITERATION=-1
IMAGES="images_4"
RESOLUTION=1
GARDEN_DIR="$ROOT_DIR/data/garden/360_v2/garden"
MODEL_DIR="$ROOT_DIR/outputs/garden_2dgs"
EXTRA_ARGS=(--skip_test --skip_mesh)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iteration) ITERATION="$2"; shift 2 ;;
    --images) IMAGES="$2"; shift 2 ;;
    --resolution) RESOLUTION="$2"; shift 2 ;;
    --garden-dir) GARDEN_DIR="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --render-path) EXTRA_ARGS+=(--render_path); shift ;;
    --mesh) EXTRA_ARGS=(--skip_test); shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -d "$MODEL_DIR" ]] || { echo "Missing model directory: $MODEL_DIR" >&2; exit 1; }

cd "$ROOT_DIR/third_party/2d-gaussian-splatting"
python render.py \
  -s "$GARDEN_DIR" \
  -m "$MODEL_DIR" \
  --images "$IMAGES" \
  -r "$RESOLUTION" \
  --iteration "$ITERATION" \
  --depth_ratio 0 \
  "${EXTRA_ARGS[@]}"
