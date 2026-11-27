#!/usr/bin/env bash
# 作用：加载项目环境后运行指定命令；无参数时进入已激活虚拟环境的交互终端。
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/job-env.sh"
if [[ $# -eq 0 ]]; then
    source "$UV_PROJECT_ENVIRONMENT/bin/activate"
    exec bash --noprofile --norc -i
fi
exec uv run --frozen "$@"
