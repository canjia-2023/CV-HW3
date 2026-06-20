#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

GPU=0
ITERATIONS=30000
IMAGES="images_4"
RESOLUTION=1
GARDEN_DIR="$ROOT_DIR/data/garden/360_v2/garden"
MODEL_DIR="$ROOT_DIR/outputs/garden_2dgs"
EVAL_FLAG=()
SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --iterations) ITERATIONS="$2"; shift 2 ;;
    --images) IMAGES="$2"; shift 2 ;;
    --resolution) RESOLUTION="$2"; shift 2 ;;
    --garden-dir) GARDEN_DIR="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --eval) EVAL_FLAG=(--eval); shift ;;
    --smoke) SMOKE=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "$SMOKE" -eq 1 ]]; then
  ITERATIONS=100
  IMAGES="images_8"
  RESOLUTION=2
fi

[[ -f "$GARDEN_DIR/sparse/0/images.bin" ]] || { echo "Missing sparse model: $GARDEN_DIR/sparse/0" >&2; exit 1; }
[[ -d "$GARDEN_DIR/$IMAGES" ]] || { echo "Missing image directory: $GARDEN_DIR/$IMAGES" >&2; exit 1; }
mkdir -p "$MODEL_DIR"

cd "$ROOT_DIR/third_party/2d-gaussian-splatting"
CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train.py \
  -s "$GARDEN_DIR" \
  -m "$MODEL_DIR" \
  --images "$IMAGES" \
  -r "$RESOLUTION" \
  --iterations "$ITERATIONS" \
  --save_iterations "$ITERATIONS" \
  --test_iterations "$ITERATIONS" \
  --depth_ratio 0 \
  --lambda_normal 0.05 \
  "${EVAL_FLAG[@]}"
