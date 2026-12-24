#!/usr/bin/env bash
# ForceFlow独立环境；单GPU推理，所有参数原样传递，Ctrl+C停止。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export FORCEFLOW_PROJECT_ROOT="${FORCEFLOW_PROJECT_ROOT:-/home/wjb/ForceFlow_Project/code}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TORCH_HOME="$FORCEFLOW_PROJECT_ROOT/.runtime/cache/torch"
exec "$FORCEFLOW_PROJECT_ROOT/.venv/bin/python" -B "$SCRIPT_DIR/server.py" "$@"
