#!/usr/bin/env bash
# 作用：按锁定版本建立 Python 环境，检查依赖与 CUDA 可用性；重建环境时手动运行。
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/job-env.sh"
uv python install 3.12
uv sync --locked
uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
uv run --frozen python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
