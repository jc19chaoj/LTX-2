"""Entry point for the LTX-2 video generation HTTP service.

Usage (inside the container):
    python scripts/serve.py --port 8000

Environment variables (see ``ltx_pipelines.service.ServiceSettings``):
    LTX_SERVICE_DISTILLED_CHECKPOINT_PATH
    LTX_SERVICE_SPATIAL_UPSAMPLER_PATH
    LTX_SERVICE_GEMMA_ROOT
    LTX_SERVICE_OUTPUTS_DIR
    LTX_SERVICE_PERSIST_TIER       (none|transformer|safe|all; default "all")
    LTX_SERVICE_QUEUE_DEPTH        (default 16)
    LTX_SERVICE_WARMUP_ON_STARTUP  (0|1; default 0)
    LTX_SERVICE_HOST               (default 0.0.0.0)
    LTX_SERVICE_PORT               (default 8000)
"""

from __future__ import annotations

import argparse
import logging

import uvicorn

from ltx_pipelines.service.app import create_app
from ltx_pipelines.service.config import ServiceSettings
from ltx_pipelines.service.pipeline_adapter import DistilledPipelineAdapter


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LTX-2 video generation HTTP service")
    p.add_argument("--host", default=None, help="Bind host (overrides LTX_SERVICE_HOST)")
    p.add_argument("--port", type=int, default=None, help="Bind port (overrides LTX_SERVICE_PORT)")
    p.add_argument("--queue-depth", type=int, default=None)
    p.add_argument(
        "--persist-tier",
        choices=("none", "transformer", "safe", "all"),
        default=None,
    )
    p.add_argument("--torch-compile", action="store_true", default=False)
    p.add_argument("--log-level", default="info")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=args.log_level.upper(),
    )
    settings = ServiceSettings()
    if args.queue_depth is not None:
        settings = settings.model_copy(update={"queue_depth": args.queue_depth})
    if args.persist_tier is not None:
        settings = settings.model_copy(update={"persist_tier": args.persist_tier})
    if args.torch_compile:
        settings = settings.model_copy(update={"torch_compile": True})
    if args.host is not None:
        settings = settings.model_copy(update={"host": args.host})
    if args.port is not None:
        settings = settings.model_copy(update={"port": args.port})

    def factory() -> DistilledPipelineAdapter:
        return DistilledPipelineAdapter(
            distilled_checkpoint_path=settings.distilled_checkpoint_path,
            spatial_upsampler_path=settings.spatial_upsampler_path,
            gemma_root=settings.gemma_root,
            persist_tier=settings.persist_tier,
            tune_blas=settings.tune_blas,
            torch_compile=settings.torch_compile,
        )

    app = create_app(settings=settings, pipeline_factory=factory)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
