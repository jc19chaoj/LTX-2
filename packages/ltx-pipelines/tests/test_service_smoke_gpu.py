"""End-to-end smoke test for the real pipeline (GPU required).

Marked ``@pytest.mark.gpu`` and skipped on CPU-only runners. Exercises the full
HTTP surface against a live DistilledPipeline:
  - POST a small (9-frame) 512x384 job
  - Poll until done
  - Download the mp4 and assert it is non-empty and starts with an ISO BMFF
    signature ("ftyp" at offset 4)

This test is slow (≥60 s cold) and writes real GPU memory. Only run it inside
the service container (or with the repo's models accessible locally).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # type: ignore[attr-defined]
    pytest.skip("CUDA GPU not available", allow_module_level=True)

fastapi_testclient = pytest.importorskip("fastapi.testclient")
service_app = pytest.importorskip("ltx_pipelines.service.app")
service_config = pytest.importorskip("ltx_pipelines.service.config")
service_adapter = pytest.importorskip("ltx_pipelines.service.pipeline_adapter")

TestClient = fastapi_testclient.TestClient
create_app = service_app.create_app
ServiceSettings = service_config.ServiceSettings
DistilledPipelineAdapter = service_adapter.DistilledPipelineAdapter

pytestmark = pytest.mark.gpu


def _required_env(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        pytest.skip(f"{name} not set — cannot run smoke test")
    return v


@pytest.fixture
def client(tmp_path: Path):  # noqa: ANN201
    distilled = _required_env("LTX_DISTILLED_CKPT")
    upsampler = _required_env("LTX_UPSAMPLER")
    gemma = _required_env("LTX_GEMMA")

    settings = ServiceSettings(
        distilled_checkpoint_path=distilled,
        spatial_upsampler_path=upsampler,
        gemma_root=gemma,
        outputs_dir=tmp_path / "outputs",
        queue_depth=2,
        persist_tier="all",
    )

    def factory() -> DistilledPipelineAdapter:
        return DistilledPipelineAdapter(
            distilled_checkpoint_path=settings.distilled_checkpoint_path,
            spatial_upsampler_path=settings.spatial_upsampler_path,
            gemma_root=settings.gemma_root,
            persist_tier=settings.persist_tier,
        )

    app = create_app(settings=settings, pipeline_factory=factory)
    with TestClient(app) as c:
        yield c


def test_end_to_end_generates_mp4(client) -> None:  # noqa: ANN001
    # Small-frame job to keep smoke test time sensible
    submit = client.post(
        "/v1/jobs",
        json={
            "prompt": "a cat walking across a sunlit kitchen",
            "num_frames": 9,
            "height": 384,
            "width": 256,
            "seed": 42,
        },
    ).json()
    job_id = submit["job_id"]

    deadline = time.time() + 600.0  # 10 minutes max including cold start
    state = None
    while time.time() < deadline:
        state = client.get(f"/v1/jobs/{job_id}").json()
        if state["status"] in ("done", "error"):
            break
        time.sleep(1.0)
    assert state is not None, state
    assert state["status"] == "done", state

    video = client.get(f"/v1/jobs/{job_id}/video")
    assert video.status_code == 200
    assert len(video.content) > 1024
    # ISO BMFF ("ftyp" box at byte 4) — standard mp4 signature.
    assert video.content[4:8] == b"ftyp", video.content[:16]
