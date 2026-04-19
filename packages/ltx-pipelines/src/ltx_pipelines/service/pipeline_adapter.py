"""DistilledPipeline adapter that satisfies ``PipelineAdapter`` Protocol.

Isolated in its own module so tests can import the queue/worker stack without
pulling in torch. Only ``scripts/serve.py`` (and PR-3 integration tests marked
``@pytest.mark.gpu``) import this module.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from ltx_core.model.video_vae import TilingConfig
from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.utils.blocks import PersistTier
from ltx_pipelines.utils.media_io import encode_video

if TYPE_CHECKING:
    from ltx_pipelines.service.models import JobRequest


_TIER_MAP = {
    "none": PersistTier.NONE,
    "transformer": PersistTier.TRANSFORMER,
    "safe": PersistTier.SAFE,
    "all": PersistTier.ALL,
}


class DistilledPipelineAdapter:
    """Thin PipelineAdapter: builds DistilledPipeline once, reuses it per job.

    The underlying pipeline already caches all blocks across calls when
    ``persist_tier=PersistTier.ALL``, so the adapter is a near-pass-through.
    """

    def __init__(
        self,
        distilled_checkpoint_path: str,
        spatial_upsampler_path: str,
        gemma_root: str,
        persist_tier: str = "all",
        tune_blas: bool = True,
        torch_compile: bool = False,
    ) -> None:
        if persist_tier not in _TIER_MAP:
            raise ValueError(
                f"persist_tier must be one of {sorted(_TIER_MAP)} (got {persist_tier!r})",
            )
        self._pipeline = DistilledPipeline(
            distilled_checkpoint_path=distilled_checkpoint_path,
            spatial_upsampler_path=spatial_upsampler_path,
            gemma_root=gemma_root,
            loras=[],
            quantization=None,
            torch_compile=torch_compile,
            persist_tier=_TIER_MAP[persist_tier],
            tune_blas=tune_blas,
            tune_blas_bf16_reorder=False,
        )

    def generate(self, request: "JobRequest", output_path: Path) -> dict[str, float]:
        # DistilledPipeline.__call__ is NOT decorated with @torch.inference_mode()
        # (only the module's CLI main() is). Without this guard, autograd tracks
        # intermediate activations during weight load and denoise, adding ~15 GB
        # of unified-memory pressure and OOM-killing the 128 GB GB10 host.
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            t_call = time.perf_counter()
            video_iter, audio = self._pipeline(
                prompt=request.prompt,
                seed=request.seed,
                height=request.height,
                width=request.width,
                num_frames=request.num_frames,
                frame_rate=request.frame_rate,
                images=[],
                tiling_config=TilingConfig.default(),
                enhance_prompt=request.enhance_prompt,
                streaming_prefetch_count=None,
            )
            t_enc = time.perf_counter()
            if hasattr(video_iter, "__enter__"):
                with video_iter as chunks:
                    encode_video(
                        chunks,
                        fps=int(request.frame_rate),
                        audio=audio,
                        output_path=str(output_path),
                        video_chunks_number=1,
                    )
            else:
                encode_video(
                    video_iter,
                    fps=int(request.frame_rate),
                    audio=audio,
                    output_path=str(output_path),
                    video_chunks_number=1,
                )
            t_end = time.perf_counter()
        return {
            "pipeline_call_s": t_enc - t_call,
            "encode_s": t_end - t_enc,
        }

    def close(self) -> None:
        self._pipeline.close()
