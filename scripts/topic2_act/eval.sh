#!/bin/bash
# ============================================================
# Zero-Shot Evaluation on Unseen Environment D
# ============================================================
# Prerequisites: conda activate cv-lerobot
# Run from: codes_upload
#
# Usage:
#   bash scripts/topic2_act/eval.sh baseline       # Eval single-env B model on D
#   bash scripts/topic2_act/eval.sh joint          # Eval A+B+C joint model on D
# ============================================================

set -e
MODE="${1:-joint}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

EVAL_DATASET="$ROOT_DIR/data/calvin_splitD_eval"

if [ "$MODE" = "baseline" ]; then
    CKPT="$ROOT_DIR/outputs/train/act_calvin_splitB/checkpoints/200000"
elif [ "$MODE" = "joint" ]; then
    CKPT="$ROOT_DIR/outputs/train/act_calvin_splitABC/checkpoints/200000"
else
    echo "Usage: bash scripts/topic2_act/eval.sh [baseline|joint]"
    exit 1
fi

echo "=== Zero-Shot Evaluation ==="
echo "Checkpoint: $CKPT"
echo "Dataset:    $EVAL_DATASET"
echo ""

python "$ROOT_DIR/src/topic2/eval_zeroshot.py" \
    --checkpoint "$CKPT" \
    --dataset-root "$EVAL_DATASET" \
    --device cuda
