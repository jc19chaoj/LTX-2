"""FastAPI application factory for the LTX-2 video generation service.

The lifespan hook keeps a single pipeline-like object resident across requests
and drains a queue via :class:`GeneratorWorker`. In tests the pipeline is a
CPU-only stub; in production (PR-3) it is :class:`DistilledPipeline`.
"""

from __future__ import annotations

from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING, Callable

from fastapi import FastAPI

from ltx_pipelines.service.config import ServiceSettings
from ltx_pipelines.service.routes import router
from ltx_pipelines.service.worker import GeneratorWorker, PipelineAdapter

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def create_app(
    settings: ServiceSettings | None = None,
    pipeline_factory: Callable[[], PipelineAdapter] | None = None,
) -> FastAPI:
    """Build a FastAPI app.

    ``pipeline_factory`` is a zero-argument callable returning a PipelineAdapter.
    Tests pass a stub; production code passes a DistilledPipeline-backed factory.
    When ``None``, the app will refuse to start up (raises on first request).
    """

    settings = settings or ServiceSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> "AsyncIterator[None]":
        pipeline: PipelineAdapter | None = None
        worker: GeneratorWorker | None = None
        try:
            if pipeline_factory is not None:
                pipeline = pipeline_factory()
                worker = GeneratorWorker(
                    pipeline=pipeline,
                    outputs_dir=settings.outputs_dir,
                    queue_depth=settings.queue_depth,
                )
                await worker.start()
                app.state.worker = worker
                app.state.pipeline = pipeline
                app.state.pipeline_ready = True
            yield
        finally:
            app.state.pipeline_ready = False
            if worker is not None:
                await worker.stop()
            if pipeline is not None and hasattr(pipeline, "close"):
                with suppress(Exception):
                    pipeline.close()

    app = FastAPI(
        title="LTX-2 Video Generation Service",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.pipeline_ready = False
    app.include_router(router)
    return app
