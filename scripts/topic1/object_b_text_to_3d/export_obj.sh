#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

GPU=0
RUN_DIR=""
ENV_NAME="${ENV_NAME:-cv-aigc}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -n "$RUN_DIR" ]] || { echo "--run-dir is required" >&2; exit 1; }

cd "$ROOT_DIR/third_party/threestudio"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" \
conda run -n "$ENV_NAME" python launch.py \
  --config "outputs/dreamfusion-sd-apple/$RUN_DIR/configs/parsed.yaml" \
  --export \
  --gpu "$GPU" \
  resume="outputs/dreamfusion-sd-apple/$RUN_DIR/ckpts/last.ckpt" \
  system.exporter_type=mesh-exporter \
  system.exporter.fmt=obj \
  system.exporter.save_uv=false \
  system.exporter.save_texture=true \
  system.geometry.isosurface_method=mc-cpu \
  system.geometry.isosurface_resolution=96 \
  system.geometry.isosurface_threshold=auto \
  system.geometry.isosurface_remove_outliers=false \
  system.geometry.isosurface_coarse_to_fine=false
