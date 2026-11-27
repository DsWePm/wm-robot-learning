#!/usr/bin/env bash
# 作用：依次检查依赖、训练命令和 LIBERO 仿真工具链，把结果保存到 smoke 输出目录。
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/job-env.sh"
mkdir -p outputs/smoke
uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
uv run --frozen lerobot-train --help > outputs/smoke/lerobot-train-help.txt
uv run --frozen lerobot-eval --help > outputs/smoke/lerobot-eval-help.txt
uv run --frozen python scripts/check_training.py
uv run --frozen python scripts/check_libero.py
