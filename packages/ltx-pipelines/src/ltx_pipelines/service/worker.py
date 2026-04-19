"""GeneratorWorker: single-consumer queue drain for the video generation service.

The worker owns one pipeline-like object (DistilledPipeline in production, a
stub in tests) and drains jobs from an ``asyncio.Queue`` serially. The actual
generation call happens in a worker thread via ``anyio.to_thread.run_sync`` so
HTTP status handlers keep draining the event loop while the GPU is busy.

The ``PipelineAdapter`` Protocol keeps this module free of torch / GPU imports,
which means the queue and state machine are unit-testable on CPU.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol
from uuid import UUID

import anyio

from ltx_pipelines.service.models import JobRequest, JobState, JobStatus

log = logging.getLogger(__name__)


class PipelineAdapter(Protocol):
    """Narrow surface the worker needs; DistilledPipeline implements the real one."""

    def generate(self, request: JobRequest, output_path: Path) -> dict[str, float]:
        """Render ``request`` to ``output_path`` (mp4). Return phase timings in seconds."""
        ...

    def close(self) -> None:
        """Release pipeline resources (GPU weights, CUDA streams, etc.)."""
        ...


@dataclass
class JobStore:
    """In-memory JobState store. Restart-ephemeral by design (plan §4)."""

    _by_id: dict[UUID, JobState] = field(default_factory=dict)
    jobs_completed: int = 0
    jobs_failed: int = 0
    jobs_queued: int = 0
    last_phase_timings_s: dict[str, float] = field(default_factory=dict)

    def add(self, state: JobState) -> None:
        self._by_id[state.job_id] = state
        self.jobs_queued += 1

    def get(self, job_id: UUID) -> JobState | None:
        return self._by_id.get(job_id)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._by_id

    def __len__(self) -> int:
        return len(self._by_id)


class QueueFullError(RuntimeError):
    """Raised when the request queue is at configured depth."""


@dataclass
class GeneratorWorker:
    pipeline: PipelineAdapter
    outputs_dir: Path
    queue_depth: int
    store: JobStore = field(default_factory=JobStore)
    _queue: asyncio.Queue[UUID] = field(init=False)
    _task: asyncio.Task[None] | None = field(default=None, init=False)
    _active_job_id: UUID | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.queue_depth < 1:
            raise ValueError(f"queue_depth must be >= 1 (got {self.queue_depth})")
        self._queue = asyncio.Queue(maxsize=self.queue_depth)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    @property
    def active_job_id(self) -> UUID | None:
        return self._active_job_id

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    def submit(self, request: JobRequest) -> JobState:
        state = JobState(request=request)
        try:
            self._queue.put_nowait(state.job_id)
        except asyncio.QueueFull as exc:
            raise QueueFullError(
                f"queue is at capacity ({self.queue_depth}); retry later",
            ) from exc
        self.store.add(state)
        return state

    async def start(self) -> None:
        if self._task is not None:
            return
        self._task = asyncio.create_task(self._run(), name="ltx-service-worker")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self._task
        self._task = None

    async def _run(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                await self._run_one(job_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("GeneratorWorker unexpected error on job_id=%s", job_id)
            finally:
                self._queue.task_done()

    async def _run_one(self, job_id: UUID) -> None:
        state = self.store.get(job_id)
        if state is None:
            log.warning("GeneratorWorker: missing JobState for job_id=%s", job_id)
            return
        self._active_job_id = job_id
        state.status = JobStatus.RUNNING
        state.started_at = datetime.now(timezone.utc)
        output_path = self.outputs_dir / f"{job_id}.mp4"
        t0 = time.perf_counter()
        try:
            timings = await anyio.to_thread.run_sync(self.pipeline.generate, state.request, output_path)
            state.phase_timings_s = dict(timings)
            state.phase_timings_s.setdefault("total", time.perf_counter() - t0)
            state.video_path = str(output_path)
            state.status = JobStatus.DONE
            self.store.jobs_completed += 1
            self.store.last_phase_timings_s = dict(state.phase_timings_s)
        except asyncio.CancelledError:
            state.status = JobStatus.ERROR
            state.error = "cancelled"
            self.store.jobs_failed += 1
            raise
        except Exception as exc:
            log.exception("Job %s failed", job_id)
            state.status = JobStatus.ERROR
            state.error = f"generation failed ({type(exc).__name__}); see server logs"
            self.store.jobs_failed += 1
        finally:
            state.finished_at = datetime.now(timezone.utc)
            self._active_job_id = None
