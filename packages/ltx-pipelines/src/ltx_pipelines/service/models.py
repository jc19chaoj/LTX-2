"""Pydantic v2 request/response/state models for the video generation service."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=4096)
    height: int = Field(default=768, ge=64, le=4096)
    width: int = Field(default=512, ge=64, le=4096)
    num_frames: int = Field(default=121, ge=1, le=2049)
    frame_rate: float = Field(default=24.0, gt=0.0, le=240.0)
    seed: int = Field(default=42)
    enhance_prompt: bool = Field(default=False)

    @field_validator("num_frames")
    @classmethod
    def _num_frames_mod8_plus_1(cls, v: int) -> int:
        if v % 8 != 1:
            raise ValueError(f"num_frames must satisfy frames % 8 == 1 (got {v})")
        return v

    @field_validator("height", "width")
    @classmethod
    def _dim_divisible_by_64(cls, v: int) -> int:
        if v % 64 != 0:
            raise ValueError(f"height and width must be divisible by 64 (got {v})")
        return v


class JobSubmitResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    status_url: str


class JobState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: UUID = Field(default_factory=uuid4)
    request: JobRequest
    status: JobStatus = JobStatus.QUEUED
    submitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    phase_timings_s: dict[str, float] = Field(default_factory=dict)
    video_path: str | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    pipeline_ready: bool
    queue_depth: int
    queue_size: int
    active_job_id: UUID | None = None
    jobs_completed: int = 0
    jobs_failed: int = 0


class MetricsSnapshot(BaseModel):
    pipeline_ready: bool
    queue_size: int
    queue_depth: int
    active_job_id: UUID | None
    jobs_queued_total: int
    jobs_completed_total: int
    jobs_failed_total: int
    last_phase_timings_s: dict[str, float]
