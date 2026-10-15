#!/usr/bin/env bash
set -euo pipefail

JOB_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/job-wm-robot-lab"
export HF_HOME="$JOB_PROJECT_DIR/.cache/huggingface"
export LIBERO_CONFIG_PATH="$JOB_PROJECT_DIR/.cache/libero"
export WANDB_MODE="offline"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"
export PATH="$HOME/.local/bin:$PATH"
cd -- "$JOB_PROJECT_DIR"
