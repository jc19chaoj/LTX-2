"""LTX-2 video generation HTTP service.

Thin FastAPI wrapper around :class:`ltx_pipelines.DistilledPipeline`. Designed to
run inside a long-lived Docker container so model weights stay resident on the
GPU between requests. See ``.omc/plans/video-generation-service-docker.md``.
"""

from ltx_pipelines.service.config import ServiceSettings
from ltx_pipelines.service.models import JobRequest, JobState, JobStatus

__all__ = ["JobRequest", "JobState", "JobStatus", "ServiceSettings"]
