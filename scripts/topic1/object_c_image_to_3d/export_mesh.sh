#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
MAGIC123_ROOT="${MAGIC123_ROOT:-$ROOT_DIR/third_party/Magic123}"
cd "$MAGIC123_ROOT"
if [ -d "venv_magic123" ]; then
  source venv_magic123/bin/activate
fi

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python main.py -O \
  --six_views \
  --save_mesh \
  --image data/hw3_object_c/cup/rgba.png \
  --workspace out/magic123-hw3cup-lowmem/hw3_object_c/magic123_cup_100it_tiny_lowmem \
  --ckpt latest \
  --w 64 --h 64 --W 64 --H 64 \
  --mcubes_resolution 96 \
  --decimate_target -1 \
  --bg_radius -1
