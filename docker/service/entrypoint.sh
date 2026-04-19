#!/usr/bin/env bash
# LTX-2 video generation service entrypoint.
#
# Guarantees:
#   1. Workspace is mounted at /workspace.
#   2. Gemma3-compatible transformers is installed (base image may not have it).
#   3. uvicorn is exec'd as PID 1 so docker-stop signals reach it directly.
set -euo pipefail

if [[ ! -d /workspace/packages/ltx-pipelines/src/ltx_pipelines/service ]]; then
    echo "[entrypoint] ERROR: /workspace does not contain the ltx-pipelines source tree." >&2
    echo "[entrypoint]        Did you forget to bind-mount the repo at /workspace?" >&2
    exit 2
fi

# Defensive: re-assert transformers pin in case base image shifted.
python -c "import transformers, sys; \
v=transformers.__version__; \
sys.exit(0 if v.startswith('4.') else 1)" \
    || pip install --no-cache-dir --quiet 'transformers>=4.52,<5'

cd /workspace
exec python scripts/serve.py "$@"
