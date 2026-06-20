#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

GPU=0
ITERATIONS=30000
RESOLUTION=8
DATASET_DIR="$ROOT_DIR/data/object_a_sparse1"
MODEL_DIR="$ROOT_DIR/outputs/object_a_sparse1"
EVAL_FLAG=()
SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --iterations) ITERATIONS="$2"; shift 2 ;;
    --resolution) RESOLUTION="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --eval) EVAL_FLAG=(--eval); shift ;;
    --smoke) SMOKE=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "$SMOKE" -eq 1 ]]; then
  ITERATIONS=10
  MODEL_DIR="$ROOT_DIR/outputs/object_a_sparse1_smoke"
fi

[[ -d "$DATASET_DIR/images" ]] || { echo "Missing images: $DATASET_DIR/images" >&2; exit 1; }
[[ -f "$DATASET_DIR/sparse/0/images.bin" ]] || { echo "Missing sparse model: $DATASET_DIR/sparse/0" >&2; exit 1; }
mkdir -p "$MODEL_DIR"

cd "$ROOT_DIR/third_party/2d-gaussian-splatting"
CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train.py \
  -s "$DATASET_DIR" \
  -m "$MODEL_DIR" \
  --iterations "$ITERATIONS" \
  --save_iterations "$ITERATIONS" \
  --test_iterations "$ITERATIONS" \
  -r "$RESOLUTION" \
  "${EVAL_FLAG[@]}"
