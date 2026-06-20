#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

ITERATION=30000
RESOLUTION=8
DATASET_DIR="$ROOT_DIR/data/object_a_sparse1"
MODEL_DIR="$ROOT_DIR/outputs/object_a_sparse1"
EXTRA_ARGS=(--skip_test --skip_mesh)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iteration) ITERATION="$2"; shift 2 ;;
    --resolution) RESOLUTION="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --render-path) EXTRA_ARGS+=(--render_path); shift ;;
    --mesh) EXTRA_ARGS=(--skip_test); shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -d "$MODEL_DIR" ]] || { echo "Missing model directory: $MODEL_DIR" >&2; exit 1; }

cd "$ROOT_DIR/third_party/2d-gaussian-splatting"
python render.py \
  -s "$DATASET_DIR" \
  -m "$MODEL_DIR" \
  --iteration "$ITERATION" \
  -r "$RESOLUTION" \
  "${EXTRA_ARGS[@]}"
