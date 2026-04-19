"""CUDA-gated recompile-guard test for PR-2 upsampler + DiT compile.

Instruments ``torch._dynamo.utils.compile_times()`` and
``torch._inductor.codecache.FxGraphCache._cache`` at 4 snapshot points spanning
two back-to-back ``DistilledPipeline.__call__`` invocations:

    Snapshot 1: before first __call__
    Snapshot 2: after Stage-1 inside first __call__
    Snapshot 3: after Stage-2 inside first __call__
    Snapshot 4: end of second __call__

Gate (plan PR-2 acceptance):
    delta 1→2 : arbitrary (cold compile of Stage-1 + upsampler allowed).
    delta 2→3 : ≤ 1 new artifact (intra-call Stage 1 → Stage 2 boundary; cold).
    delta 3→4 : 0 new artifacts (warm — no recompile across full second call).

Skipped cleanly when CUDA unavailable or any env var is missing.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.utils.blocks import PersistTier

_REQUIRED_ENV_VARS = ("LTX2_DISTILLED_CHECKPOINT", "LTX2_SPATIAL_UPSAMPLER", "LTX2_GEMMA_ROOT")


def _missing_env_vars() -> list[str]:
    return [name for name in _REQUIRED_ENV_VARS if not os.environ.get(name)]


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    pytest.mark.skipif(bool(_missing_env_vars()), reason=f"missing env vars: {_missing_env_vars()}"),
]


def _fx_cache_size() -> int:
    try:
        return len(torch._inductor.codecache.FxGraphCache._cache)  # type: ignore[attr-defined]
    except Exception:
        return 0


def _compile_times_total_s() -> float:
    try:
        phases = torch._dynamo.utils.compile_times()  # type: ignore[attr-defined]
        return float(sum(sum(durs) for _, durs in phases))
    except Exception:
        return 0.0


@pytest.fixture(scope="module")
def checkpoint_paths() -> dict[str, str]:
    paths = {name: os.environ[name] for name in _REQUIRED_ENV_VARS}
    for name, value in paths.items():
        if not Path(value).expanduser().exists():
            pytest.skip(f"path for {name} does not exist on disk: {value}")
    return paths


def test_stage2_recompile_count_zero_on_warm(checkpoint_paths: dict[str, str]) -> None:
    """After a cold first call, the second call must trigger zero new compile artifacts.

    Intra-call Stage 1 → Stage 2 boundary is allowed to contribute ≤ 1 new
    artifact on cold (plan PR-2 acceptance line). The intra-call probe is
    realized via a one-shot hook on ``DiffusionStage.__call__`` call count.
    """
    pipeline = DistilledPipeline(
        distilled_checkpoint_path=checkpoint_paths["LTX2_DISTILLED_CHECKPOINT"],
        gemma_root=checkpoint_paths["LTX2_GEMMA_ROOT"],
        spatial_upsampler_path=checkpoint_paths["LTX2_SPATIAL_UPSAMPLER"],
        loras=[],
        torch_compile=True,
        persist_tier=PersistTier.SAFE,
    )

    snapshots: dict[str, tuple[float, int]] = {}

    # Intra-call probe: patch pipeline.stage.__call__ so we snapshot between
    # the Stage-1 and Stage-2 invocations within a single __call__.
    original_stage_call = pipeline.stage.__call__
    call_counter = {"n": 0}

    def _instrumented_stage_call(*args: object, **kwargs: object) -> object:
        out = original_stage_call(*args, **kwargs)
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            snapshots["after_stage1"] = (_compile_times_total_s(), _fx_cache_size())
        elif call_counter["n"] == 2:
            snapshots["after_stage2"] = (_compile_times_total_s(), _fx_cache_size())
        return out

    pipeline.stage.__call__ = _instrumented_stage_call  # type: ignore[method-assign]

    try:
        with pipeline:
            snapshots["before_call_1"] = (_compile_times_total_s(), _fx_cache_size())

            _video_iter, _audio = pipeline(
                prompt="a cat sitting on a table",
                seed=0,
                height=512,
                width=512,
                num_frames=9,
                frame_rate=8.0,
                images=[],
            )
            # Reset counter so the second call's two stage invocations map to
            # snapshot slots without overwriting Stage-1/Stage-2 from call 1.
            call_counter["n"] = 10  # sentinel past 2 → no more slot writes

            _video_iter2, _audio2 = pipeline(
                prompt="a cat sitting on a table",
                seed=0,
                height=512,
                width=512,
                num_frames=9,
                frame_rate=8.0,
                images=[],
            )
            snapshots["end_call_2"] = (_compile_times_total_s(), _fx_cache_size())
    finally:
        pipeline.stage.__call__ = original_stage_call  # type: ignore[method-assign]

    required = ("before_call_1", "after_stage1", "after_stage2", "end_call_2")
    for key in required:
        assert key in snapshots, f"missing snapshot {key} (call ordering drifted)"

    fx_2 = snapshots["after_stage1"][1]
    fx_3 = snapshots["after_stage2"][1]
    fx_4 = snapshots["end_call_2"][1]

    # Plan PR-2 acceptance — warm recompile count == 0.
    assert fx_4 - fx_3 == 0, (
        f"warm second call triggered {fx_4 - fx_3} new compile artifacts "
        f"(fx3={fx_3}, fx4={fx_4}). Expected 0 on warm path."
    )
    # Intra-call boundary on cold: ≤ 1 new artifact.
    assert fx_3 - fx_2 <= 1, (
        f"Stage 1 → Stage 2 intra-call boundary triggered {fx_3 - fx_2} new artifacts "
        f"(fx2={fx_2}, fx3={fx_3}). Expected ≤ 1 on cold."
    )

    # Observability: log the full snapshot table.
    log_path = Path(".omc/artifacts/profile/iter5/pr2_recompile_log.txt")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as fh:
        fh.write("snapshot table (compile_time_s, fx_cache_size):\n")
        for key in required:
            fh.write(f"  {key}: {snapshots[key]}\n")
