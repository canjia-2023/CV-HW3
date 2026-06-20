#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPU=0
ITERATIONS=30000
IMAGES="images_4"
RESOLUTION=1
SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --iterations) ITERATIONS="$2"; shift 2 ;;
    --images) IMAGES="$2"; shift 2 ;;
    --resolution) RESOLUTION="$2"; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "$SMOKE" -eq 1 ]]; then
  "$SCRIPT_DIR/train.sh" --gpu "$GPU" --smoke
else
  "$SCRIPT_DIR/train.sh" --gpu "$GPU" --iterations "$ITERATIONS" --images "$IMAGES" --resolution "$RESOLUTION"
  "$SCRIPT_DIR/render.sh" --iteration "$ITERATIONS" --images "$IMAGES" --resolution "$RESOLUTION"
fi
