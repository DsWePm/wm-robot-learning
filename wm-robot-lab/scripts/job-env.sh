#!/usr/bin/env bash
# 作用：设置项目虚拟环境、缓存和渲染后端，并切换到仿真与训练目录。
set -euo pipefail

JOB_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/job-wm-robot-lab"
export HF_HOME="$JOB_PROJECT_DIR/.cache/huggingface"
export LIBERO_CONFIG_PATH="$JOB_PROJECT_DIR/.cache/libero"
export WANDB_MODE="offline"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"
# WSL2 下通过 Mesa 的 d3d12 驱动用 NVIDIA GPU 渲染；需要退回 CPU 渲染时运行：GALLIUM_DRIVER=llvmpipe bash scripts/run.sh ...
export GALLIUM_DRIVER="${GALLIUM_DRIVER:-d3d12}"
export PATH="$HOME/.local/bin:$PATH"
cd -- "$JOB_PROJECT_DIR"
