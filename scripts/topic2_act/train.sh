#!/bin/bash
# ============================================================
# ACT Training on CALVIN (LeRobot)
# ============================================================
# Prerequisites: conda activate cv-lerobot
# Run from: codes_upload
#
# Usage:
#   bash scripts/topic2_act/train.sh baseline     # Train on single env B
#   bash scripts/topic2_act/train.sh joint        # Train on A+B+C combined
# ============================================================

set -e
MODE="${1:-joint}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

# ---- Common ACT hyperparameters ----
HPARAMS=(
    --policy.type=act
    --policy.device=cuda
    --policy.chunk_size=30
    --policy.n_action_steps=30
    --policy.use_vae=true
    --policy.dim_model=512
    --policy.n_encoder_layers=4
    --policy.n_decoder_layers=1
    --policy.vision_backbone=resnet18
    --policy.push_to_hub=false
    --batch_size=8
    --steps=200000
    --save_freq=20000
    --log_freq=200
    --eval_freq=-1
    --num_workers=4
    --seed=1000
    --wandb.enable=false
)

if [ "$MODE" = "baseline" ]; then
    echo "=== Training: Single Environment B (Baseline) ==="
    DATASET_DIR="$ROOT_DIR/data/calvin_splitB"
    OUTPUT_DIR="$ROOT_DIR/outputs/train/act_calvin_splitB"
    python -m lerobot.scripts.lerobot_train \
        --dataset.repo_id=calvin-lerobot-splitB \
        --dataset.root="$DATASET_DIR" \
        --dataset.use_imagenet_stats=false \
        --output_dir="$OUTPUT_DIR" \
        --job_name=act_calvin_splitB \
        "${HPARAMS[@]}"

elif [ "$MODE" = "joint" ]; then
    echo "=== Training: A+B+C Joint Training ==="
    DATASET_DIR="$ROOT_DIR/data/calvin_splitABC"
    OUTPUT_DIR="$ROOT_DIR/outputs/train/act_calvin_splitABC"
    python -m lerobot.scripts.lerobot_train \
        --dataset.repo_id=calvin-lerobot-splitABC \
        --dataset.root="$DATASET_DIR" \
        --dataset.use_imagenet_stats=false \
        --output_dir="$OUTPUT_DIR" \
        --job_name=act_calvin_splitABC \
        "${HPARAMS[@]}"

else
    echo "Usage: bash scripts/topic2/train.sh [baseline|joint]"
    exit 1
fi

echo ""
echo "Training done. Checkpoints saved to: $OUTPUT_DIR/checkpoints/"
