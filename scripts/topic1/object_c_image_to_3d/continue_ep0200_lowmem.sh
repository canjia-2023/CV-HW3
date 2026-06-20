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
  --text "A high-resolution DSLR image of a white ceramic mug with colorful hand-drawn flowers, butterflies, and stars" \
  --sd_version 1.5 \
  --image data/hw3_object_c/cup/rgba.png \
  --workspace out/magic123-hw3cup-lowmem/hw3_object_c/magic123_cup_100it_tiny_lowmem \
  --ckpt latest \
  --optim adam \
  --iters 200 \
  --known_iters 20 \
  --known_view_interval 10 \
  --guidance SD zero123 \
  --lambda_guidance 1.0 40 \
  --guidance_scale 100 5 \
  --latent_iter_ratio 0 \
  --normal_iter_ratio 0 \
  --textureless_iter_ratio 0 \
  --albedo_iter_ratio 1 \
  --lambda_depth 0 \
  --t_range 0.2 0.6 \
  --bg_radius -1 \
  --vram_O \
  --w 64 --h 64 --W 64 --H 64 \
  --dataset_size_train 1 --dataset_size_valid 1 --dataset_size_test 8
