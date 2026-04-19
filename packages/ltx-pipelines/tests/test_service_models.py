"""Unit tests for ``ltx_pipelines.service.models`` (CPU-only, no GPU / no HTTP).

Loads the ``service.models`` and ``service.config`` submodules via ``importlib``
so the heavyweight ``ltx_pipelines/__init__.py`` (which pulls in ``torch``) is
not executed — these tests are pure-Python and must run on any CI lane.

Validates the hard invariants inherited from DistilledPipeline:
  - ``num_frames`` must satisfy ``frames % 8 == 1``
  - ``width`` and ``height`` must be divisible by 64 (two-stage pipeline runs
    stage 1 at half resolution, so the user-facing dim must stay div-by-32
    after halving)
  - JobState defaults (UUID, timestamps, status=QUEUED)
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import ValidationError

SERVICE_DIR = (
    Path(__file__).resolve().parents[1] / "src" / "ltx_pipelines" / "service"
)


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Note: models.py does not import ltx_pipelines.* so loading it in isolation is
# safe. If this ever stops being true, the import above must be revisited.
models = _load("ltx_pipelines_service_models_under_test", SERVICE_DIR / "models.py")
JobRequest = models.JobRequest
JobState = models.JobState
JobStatus = models.JobStatus


def test_defaults_are_valid() -> None:
    req = JobRequest(prompt="a cat walking")
    assert req.num_frames == 121
    assert req.height == 768
    assert req.width == 512
    assert req.num_frames % 8 == 1
    assert req.height % 64 == 0
    assert req.width % 64 == 0


@pytest.mark.parametrize("frames", [1, 9, 17, 25, 121, 249])
def test_num_frames_mod8_plus_1_pass(frames: int) -> None:
    req = JobRequest(prompt="x", num_frames=frames)
    assert req.num_frames == frames


@pytest.mark.parametrize("frames", [0, 2, 8, 16, 120, 122])
def test_num_frames_mod8_plus_1_reject(frames: int) -> None:
    with pytest.raises(ValidationError, match=r"frames % 8 == 1|greater than or equal"):
        JobRequest(prompt="x", num_frames=frames)


@pytest.mark.parametrize(("h", "w"), [(768, 512), (512, 384), (1024, 768)])
def test_dimensions_divisible_by_64_pass(h: int, w: int) -> None:
    req = JobRequest(prompt="x", height=h, width=w)
    assert req.height == h
    assert req.width == w


# Includes div-32-but-not-64 cases (544, 416, 352, 736) to guard the
# two-stage pipeline's halving requirement, plus the usual off-by-one rejects.
@pytest.mark.parametrize(
    ("h", "w"),
    [(769, 512), (768, 513), (500, 400), (544, 384), (768, 416), (352, 352)],
)
def test_dimensions_divisible_by_64_reject(h: int, w: int) -> None:
    with pytest.raises(ValidationError, match="divisible by 64"):
        JobRequest(prompt="x", height=h, width=w)


def test_empty_prompt_rejected() -> None:
    with pytest.raises(ValidationError):
        JobRequest(prompt="")


def test_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        JobRequest(prompt="x", unknown_field=1)  # type: ignore[call-arg]


def test_jobstate_defaults() -> None:
    state = JobState(request=JobRequest(prompt="x"))
    assert state.status is JobStatus.QUEUED
    assert state.started_at is None
    assert state.finished_at is None
    assert state.phase_timings_s == {}
    assert state.video_path is None
    assert state.error is None
    assert state.submitted_at.tzinfo == timezone.utc
    assert isinstance(state.submitted_at, datetime)


def test_jobstate_unique_ids() -> None:
    a = JobState(request=JobRequest(prompt="x"))
    b = JobState(request=JobRequest(prompt="x"))
    assert a.job_id != b.job_id
