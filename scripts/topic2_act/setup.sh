#!/bin/bash
# ============================================================
# Environment Setup — ACT Policy Training on CALVIN (LeRobot)
# ============================================================
# Prerequisites: NVIDIA GPU with CUDA 12.8+, Miniconda
#
# Usage:
#   bash setup.sh          # Full setup
#   bash setup.sh --dry    # Print commands only

set -e

ENV_NAME="cv-lerobot"
PYTHON_VER="3.12"

echo "=== Step 1: Create conda environment ==="
conda create -n $ENV_NAME python=$PYTHON_VER -y

echo ""
echo "=== Step 2: Install PyTorch (CUDA 12.8) ==="
conda activate $ENV_NAME
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128

echo ""
echo "=== Step 3: Install LeRobot and dependencies ==="
pip install lerobot==0.5.2

echo ""
echo "=== Step 4: Install remaining packages ==="
cd "$(dirname "$0")"
pip install -r requirements.txt

echo ""
echo "=== Done ==="
echo "Environment '$ENV_NAME' is ready."
echo "  conda activate $ENV_NAME"
echo "  python -c 'import torch; print(torch.cuda.is_available())'"
