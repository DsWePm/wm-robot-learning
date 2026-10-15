#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/job-env.sh"
if [[ $# -eq 0 ]]; then
    source "$UV_PROJECT_ENVIRONMENT/bin/activate"
    exec bash --noprofile --norc -i
fi
exec uv run --frozen "$@"
