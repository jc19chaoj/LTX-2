"""CUDA-gated parity test for PR-2 ``torch.compile`` on :class:`LatentUpsampler`.

Numerics contract (plan PR-2): **Inductor-deterministic** under
``dynamic=False``. Acceptance: ``torch.allclose(rtol=1e-5, atol=1e-6)`` on the
upsampled latent between eager and compiled variants. This test compares two
``DistilledPipeline`` constructions on a small reference generation:

* ``torch_compile=False, persist_tier=safe`` — eager reference.
* ``torch_compile=True,  persist_tier=safe`` — compiled under PR-2.

The test is marked ``skipif(not torch.cuda.is_available())`` and requires a
real checkpoint trio. Path env vars:

* ``LTX2_DISTILLED_CHECKPOINT`` — distilled safetensors path.
* ``LTX2_SPATIAL_UPSAMPLER``   — spatial upsampler safetensors path.
* ``LTX2_GEMMA_ROOT``          — Gemma 3-12B directory.

Any missing env var → skip (manual-run semantics per the plan).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from ltx_core.components.noisers import GaussianNoiser
from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.utils.blocks import PersistTier
from ltx_pipelines.utils.constants import DISTILLED_SIGMAS
from ltx_pipelines.utils.denoisers import SimpleDenoiser
from ltx_pipelines.utils.helpers import combined_image_conditionings
from ltx_pipelines.utils.types import ModalitySpec

_REQUIRED_ENV_VARS = ("LTX2_DISTILLED_CHECKPOINT", "LTX2_SPATIAL_UPSAMPLER", "LTX2_GEMMA_ROOT")


def _missing_env_vars() -> list[str]:
    return [name for name in _REQUIRED_ENV_VARS if not os.environ.get(name)]


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    pytest.mark.skipif(bool(_missing_env_vars()), reason=f"missing env vars: {_missing_env_vars()}"),
]


@pytest.fixture(scope="module")
def checkpoint_paths() -> dict[str, str]:
    paths = {name: os.environ[name] for name in _REQUIRED_ENV_VARS}
    for name, value in paths.items():
        if not Path(value).expanduser().exists():
            pytest.skip(f"path for {name} does not exist on disk: {value}")
    return paths


def _run_small_generation(
    distilled_checkpoint: str,
    spatial_upsampler: str,
    gemma_root: str,
    *,
    torch_compile: bool,
) -> torch.Tensor:
    """Run one tiny 512x512x1s distilled generation; return the upsampled latent.

    The assertion target is the latent output of ``VideoUpsampler``; we stop
    short of Stage-2 so the comparison isolates the PR-2 effect.
    """
    pipeline = DistilledPipeline(
        distilled_checkpoint_path=distilled_checkpoint,
        gemma_root=gemma_root,
        spatial_upsampler_path=spatial_upsampler,
        loras=[],
        torch_compile=torch_compile,
        persist_tier=PersistTier.SAFE,
    )
    with pipeline:
        generator = torch.Generator(device=pipeline.device).manual_seed(0)
        noiser = GaussianNoiser(generator=generator)

        (ctx_p,) = pipeline.prompt_encoder(["a cat sitting on a table"])
        video_context, audio_context = ctx_p.video_encoding, ctx_p.audio_encoding

        stage_1_sigmas = DISTILLED_SIGMAS.to(dtype=torch.float32, device=pipeline.device)
        stage_1_w, stage_1_h = 256, 256  # 512//2
        stage_1_conditionings = pipeline.image_conditioner(
            lambda enc: combined_image_conditionings(
                images=[],
                height=stage_1_h,
                width=stage_1_w,
                video_encoder=enc,
                dtype=pipeline.dtype,
                device=pipeline.device,
            )
        )
        video_state, _audio_state = pipeline.stage(
            denoiser=SimpleDenoiser(video_context, audio_context),
            sigmas=stage_1_sigmas,
            noiser=noiser,
            width=stage_1_w,
            height=stage_1_h,
            frames=9,  # 1 second @ 8fps + 1
            fps=8.0,
            video=ModalitySpec(context=video_context, conditionings=stage_1_conditionings),
            audio=ModalitySpec(context=audio_context),
        )

        upscaled = pipeline.upsampler(video_state.latent[:1])
    return upscaled.detach().float().cpu()


def test_compiled_vs_eager_upsampler_latent_allclose(checkpoint_paths: dict[str, str]) -> None:
    """Eager and compiled upsampler outputs must match under rtol=1e-5.

    Contract: Inductor-deterministic with dynamic=False (plan PR-2 numerics).
    """
    eager = _run_small_generation(
        distilled_checkpoint=checkpoint_paths["LTX2_DISTILLED_CHECKPOINT"],
        spatial_upsampler=checkpoint_paths["LTX2_SPATIAL_UPSAMPLER"],
        gemma_root=checkpoint_paths["LTX2_GEMMA_ROOT"],
        torch_compile=False,
    )
    torch.cuda.empty_cache()

    peak_before = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    compiled = _run_small_generation(
        distilled_checkpoint=checkpoint_paths["LTX2_DISTILLED_CHECKPOINT"],
        spatial_upsampler=checkpoint_paths["LTX2_SPATIAL_UPSAMPLER"],
        gemma_root=checkpoint_paths["LTX2_GEMMA_ROOT"],
        torch_compile=True,
    )
    peak_after = torch.cuda.max_memory_allocated()

    assert eager.shape == compiled.shape, f"shape mismatch: eager={eager.shape} compiled={compiled.shape}"
    # Plan PR-2 numerics contract — Inductor-deterministic, rtol=1e-5.
    assert torch.allclose(eager, compiled, rtol=1e-5, atol=1e-6), (
        f"eager vs compiled upsampler latent differ beyond rtol=1e-5. "
        f"max_abs_diff={(eager - compiled).abs().max().item():.3e}"
    )

    # Observability: log peak VRAM + wall-clock deltas (not an assertion).
    log_path = Path(".omc/artifacts/profile/iter5/pr2_parity_log.txt")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as fh:
        fh.write(
            f"compiled_vs_eager: shape={tuple(eager.shape)} "
            f"peak_vram_before={peak_before} peak_vram_after={peak_after}\n"
        )
