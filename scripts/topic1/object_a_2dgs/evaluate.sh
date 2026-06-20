#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

ITERATION=30000
MODEL_DIR="$ROOT_DIR/outputs/object_a_sparse1"
OUTPUT_FILE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iteration) ITERATION="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --output) OUTPUT_FILE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

RENDER_DIR="$MODEL_DIR/train/ours_$ITERATION"
[[ -d "$RENDER_DIR/renders" ]] || { echo "Missing renders: $RENDER_DIR/renders" >&2; exit 1; }
if [[ -z "$OUTPUT_FILE" ]]; then
  OUTPUT_FILE="$RENDER_DIR/metrics.txt"
fi

python "$SCRIPT_DIR/evaluate.py" --render-dir "$RENDER_DIR" --output "$OUTPUT_FILE"
