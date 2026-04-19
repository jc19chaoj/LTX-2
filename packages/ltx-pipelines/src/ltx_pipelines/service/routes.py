"""HTTP route handlers for the video generation service.

Endpoints:
  - POST /v1/jobs          → submit a JobRequest; returns job_id + status_url
  - GET  /v1/jobs/{id}     → poll JobState
  - GET  /v1/jobs/{id}/video → stream the mp4 once status == done
  - GET  /healthz          → liveness + worker counters
  - GET  /metrics          → simple JSON metrics snapshot
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from ltx_pipelines.service.models import (
    HealthResponse,
    JobRequest,
    JobState,
    JobStatus,
    JobSubmitResponse,
    MetricsSnapshot,
)
from ltx_pipelines.service.worker import GeneratorWorker, QueueFullError

router = APIRouter()


def _worker(request: Request) -> GeneratorWorker:
    worker: GeneratorWorker | None = getattr(request.app.state, "worker", None)
    if worker is None:
        raise HTTPException(status_code=503, detail="service not ready")
    return worker


@router.post("/v1/jobs", response_model=JobSubmitResponse, status_code=202)
async def submit_job(req: JobRequest, request: Request) -> JobSubmitResponse:
    worker = _worker(request)
    try:
        state = worker.submit(req)
    except QueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return JobSubmitResponse(
        job_id=state.job_id,
        status=state.status,
        status_url=f"/v1/jobs/{state.job_id}",
    )


@router.get("/v1/jobs/{job_id}", response_model=JobState)
async def get_job(job_id: UUID, request: Request) -> JobState:
    worker = _worker(request)
    state = worker.store.get(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"no such job: {job_id}")
    return state


@router.get("/v1/jobs/{job_id}/video")
async def get_video(job_id: UUID, request: Request) -> FileResponse:
    worker = _worker(request)
    state = worker.store.get(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"no such job: {job_id}")
    if state.status != JobStatus.DONE:
        raise HTTPException(status_code=409, detail=f"job is {state.status.value}, not done")
    if state.video_path is None or not Path(state.video_path).exists():
        raise HTTPException(status_code=410, detail="video file no longer available")
    # Defense-in-depth: refuse to serve anything outside the configured outputs_dir
    # even if video_path is ever populated from an untrusted source.
    video = Path(state.video_path).resolve()
    outputs = worker.outputs_dir.resolve()
    if not video.is_relative_to(outputs):
        raise HTTPException(status_code=403, detail="forbidden")
    return FileResponse(video, media_type="video/mp4", filename=f"{job_id}.mp4")


@router.get("/healthz", response_model=HealthResponse)
async def healthz(request: Request) -> HealthResponse:
    app = request.app
    worker: GeneratorWorker | None = getattr(app.state, "worker", None)
    settings = app.state.settings
    return HealthResponse(
        pipeline_ready=bool(getattr(app.state, "pipeline_ready", False)),
        queue_depth=settings.queue_depth,
        queue_size=worker.queue_size if worker else 0,
        active_job_id=worker.active_job_id if worker else None,
        jobs_completed=worker.store.jobs_completed if worker else 0,
        jobs_failed=worker.store.jobs_failed if worker else 0,
    )


@router.get("/metrics", response_model=MetricsSnapshot)
async def metrics(request: Request) -> MetricsSnapshot:
    app = request.app
    worker: GeneratorWorker | None = getattr(app.state, "worker", None)
    settings = app.state.settings
    return MetricsSnapshot(
        pipeline_ready=bool(getattr(app.state, "pipeline_ready", False)),
        queue_size=worker.queue_size if worker else 0,
        queue_depth=settings.queue_depth,
        active_job_id=worker.active_job_id if worker else None,
        jobs_queued_total=worker.store.jobs_queued if worker else 0,
        jobs_completed_total=worker.store.jobs_completed if worker else 0,
        jobs_failed_total=worker.store.jobs_failed if worker else 0,
        last_phase_timings_s=dict(worker.store.last_phase_timings_s) if worker else {},
    )
