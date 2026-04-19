"""Queue-behaviour tests for GeneratorWorker (CPU-only, no GPU, no HTTP).

Loads the worker module via importlib to avoid triggering the torch-heavy
``ltx_pipelines/__init__.py``. Uses a StubPipeline whose ``generate`` we control
with an asyncio.Event so we can assert FIFO ordering and queue overflow
behaviour deterministically.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import threading
from pathlib import Path
from types import ModuleType

import pytest

SERVICE_DIR = Path(__file__).resolve().parents[1] / "src" / "ltx_pipelines" / "service"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Register a synthetic ltx_pipelines[.service] package so worker.py's absolute
# imports ("from ltx_pipelines.service.models import ...") resolve without
# executing the real ``ltx_pipelines/__init__.py`` (which imports torch).
if "ltx_pipelines" not in sys.modules:
    pkg = ModuleType("ltx_pipelines")
    pkg.__path__ = []  # type: ignore[attr-defined]
    sys.modules["ltx_pipelines"] = pkg
if "ltx_pipelines.service" not in sys.modules:
    svc = ModuleType("ltx_pipelines.service")
    svc.__path__ = [str(SERVICE_DIR)]  # type: ignore[attr-defined]
    sys.modules["ltx_pipelines.service"] = svc

models = _load("ltx_pipelines.service.models", SERVICE_DIR / "models.py")
worker_mod = _load("ltx_pipelines.service.worker", SERVICE_DIR / "worker.py")
JobRequest = models.JobRequest
JobStatus = models.JobStatus
GeneratorWorker = worker_mod.GeneratorWorker
QueueFullError = worker_mod.QueueFullError


class StubPipeline:
    """Records which jobs ran (FIFO) and optionally blocks on a shared gate."""

    def __init__(self, gate: threading.Event | None = None) -> None:
        self.order: list[str] = []
        self.gate = gate

    def generate(self, request: JobRequest, output_path: Path) -> dict[str, float]:
        if self.gate is not None:
            self.gate.wait(timeout=5.0)
        self.order.append(request.prompt)
        output_path.write_bytes(b"\x00\x00\x00")
        return {"pipeline_call": 0.0, "encode": 0.0}


@pytest.fixture
def outputs_tmp(tmp_path: Path) -> Path:
    out = tmp_path / "outputs"
    out.mkdir()
    return out


@pytest.mark.anyio
async def test_submit_enqueues_and_drains_fifo(outputs_tmp: Path) -> None:
    stub = StubPipeline()
    worker = GeneratorWorker(pipeline=stub, outputs_dir=outputs_tmp, queue_depth=8)
    await worker.start()
    try:
        a = worker.submit(JobRequest(prompt="alpha"))
        b = worker.submit(JobRequest(prompt="beta"))
        c = worker.submit(JobRequest(prompt="gamma"))
        # Drain
        for _ in range(100):
            if all(worker.store.get(s.job_id).status == JobStatus.DONE for s in (a, b, c)):
                break
            await asyncio.sleep(0.02)
        assert stub.order == ["alpha", "beta", "gamma"]
        for state in (a, b, c):
            fresh = worker.store.get(state.job_id)
            assert fresh.status is JobStatus.DONE
            assert fresh.video_path is not None
            assert Path(fresh.video_path).exists()
    finally:
        await worker.stop()


@pytest.mark.anyio
async def test_queue_overflow_raises_429_worthy_error(outputs_tmp: Path) -> None:
    gate = threading.Event()
    stub = StubPipeline(gate=gate)
    worker = GeneratorWorker(pipeline=stub, outputs_dir=outputs_tmp, queue_depth=2)
    await worker.start()
    try:
        worker.submit(JobRequest(prompt="first"))  # goes into worker immediately
        # Give the worker a tick to pull "first" off the queue
        await asyncio.sleep(0.05)
        worker.submit(JobRequest(prompt="q1"))
        worker.submit(JobRequest(prompt="q2"))
        with pytest.raises(QueueFullError):
            worker.submit(JobRequest(prompt="q3"))
    finally:
        gate.set()
        await worker.stop()


@pytest.mark.anyio
async def test_generate_exception_marks_job_error(outputs_tmp: Path) -> None:
    class BoomPipeline:
        def generate(self, _request: JobRequest, _output_path: Path) -> dict[str, float]:
            raise RuntimeError("boom")

    worker = GeneratorWorker(pipeline=BoomPipeline(), outputs_dir=outputs_tmp, queue_depth=4)
    await worker.start()
    try:
        state = worker.submit(JobRequest(prompt="kaboom"))
        for _ in range(100):
            fresh = worker.store.get(state.job_id)
            if fresh.status in (JobStatus.DONE, JobStatus.ERROR):
                break
            await asyncio.sleep(0.02)
        final = worker.store.get(state.job_id)
        assert final.status is JobStatus.ERROR
        assert "RuntimeError" in (final.error or "")
        assert worker.store.jobs_failed == 1
        assert worker.store.jobs_completed == 0
    finally:
        await worker.stop()


@pytest.mark.anyio
async def test_queue_depth_validation(outputs_tmp: Path) -> None:
    with pytest.raises(ValueError, match="queue_depth"):
        GeneratorWorker(pipeline=StubPipeline(), outputs_dir=outputs_tmp, queue_depth=0)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
