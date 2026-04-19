# LTX-2 video generation HTTP service.
#
# Extends the upstream ``c6sneaky/ltx2:latest`` image (torch 2.10 + CUDA 13 +
# everything ltx-pipelines needs) and adds only the HTTP layer. The workspace
# is bind-mounted at runtime so code changes don't require a rebuild; only
# dependency bumps should force one.
ARG BASE_IMAGE=c6sneaky/ltx2:latest
FROM ${BASE_IMAGE}

# transformers>=5 drops Gemma3 compat on this base image — pin to the last
# supported 4.x line. (Same workaround used by generate_video.py.)
#
# The service layer itself depends on fastapi/uvicorn/pydantic v2. These are
# baked into the image so the container can serve requests immediately after
# start without touching the network.
RUN pip install --no-cache-dir \
        'transformers>=4.52,<5' \
        'fastapi>=0.115' \
        'uvicorn[standard]>=0.30' \
        'pydantic>=2.6' \
        'pydantic-settings>=2.3' \
        'anyio>=4.4' \
        'httpx>=0.27'

# Workspace is bind-mounted at /workspace; Python needs to find the two
# source trees regardless of CWD.
ENV PYTHONPATH=/workspace/packages/ltx-pipelines/src:/workspace/packages/ltx-core/src

# CUBLASLT tuning (iter-3 US-2). Lets DistilledPipeline hit nvjet_sm121 kernels
# on GB10 without needing callers to set these on every `docker run`.
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    TORCH_CUDABLAS_PREFER_CUBLASLT=1 \
    CUBLASLT_SPLIT_K_THRESHOLD=1

# Service defaults (can be overridden at runtime).
ENV LTX_SERVICE_OUTPUTS_DIR=/outputs \
    LTX_SERVICE_PERSIST_TIER=all \
    LTX_SERVICE_QUEUE_DEPTH=16 \
    LTX_SERVICE_HOST=0.0.0.0 \
    LTX_SERVICE_PORT=8000

WORKDIR /workspace
EXPOSE 8000

COPY entrypoint.sh /usr/local/bin/ltx-service-entrypoint
RUN chmod +x /usr/local/bin/ltx-service-entrypoint

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3); sys.exit(0)" || exit 1

ENTRYPOINT ["/usr/local/bin/ltx-service-entrypoint"]
