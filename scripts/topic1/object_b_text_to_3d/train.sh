#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

GPU=0
MAX_STEPS=1500
TAG="red_apple_simple"
ENV_NAME="${ENV_NAME:-cv-aigc}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

cd "$ROOT_DIR/third_party/threestudio"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" \
conda run -n "$ENV_NAME" python launch.py \
  --config ../../configs/dreamfusion-sd-apple.yaml \
  --train \
  --gpu "$GPU" \
  tag="$TAG" \
  trainer.max_steps="$MAX_STEPS" \
  checkpoint.every_n_train_steps=500 \
  checkpoint.save_top_k=-1
