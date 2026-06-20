#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

ENV_NAME="${ENV_NAME:-cv-aigc}"
PYTHON_VER="${PYTHON_VER:-3.10}"

conda create -n "$ENV_NAME" "python=$PYTHON_VER" -y
conda run -n "$ENV_NAME" python -m pip install --upgrade pip
conda run -n "$ENV_NAME" python -m pip install -r "$SCRIPT_DIR/requirements.txt"
conda run -n "$ENV_NAME" python -m pip install -r "$ROOT_DIR/third_party/threestudio/requirements.txt"

echo "Environment ready: $ENV_NAME"
