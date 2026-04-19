"""Service settings, driven by environment variables.

All paths default to the container layout described in
``.omc/plans/video-generation-service-docker.md``.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServiceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LTX_SERVICE_", extra="ignore")

    distilled_checkpoint_path: str = Field(
        default="/models/LTX-2.3/ltx-2.3-22b-distilled.safetensors",
    )
    spatial_upsampler_path: str = Field(
        default="/models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors",
    )
    gemma_root: str = Field(default="/models/gemma-3-12b-it-qat-q4_0-unquantized")

    outputs_dir: Path = Field(default=Path("/outputs"))
    persist_tier: str = Field(default="all")
    tune_blas: bool = Field(default=True)
    torch_compile: bool = Field(default=False)

    queue_depth: int = Field(default=16, ge=1, le=1024)
    shutdown_grace_s: float = Field(default=120.0, ge=1.0)

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
