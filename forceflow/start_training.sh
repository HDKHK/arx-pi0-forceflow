#!/usr/bin/env bash
# 在项目独立环境中启动3卡DDP；所有附加参数传入训练入口。
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0,1,2
export OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.runtime/cache"
export TORCH_HOME="$PWD/.runtime/cache/torch"
exec .venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=3 -m pipeline.train "$@"
