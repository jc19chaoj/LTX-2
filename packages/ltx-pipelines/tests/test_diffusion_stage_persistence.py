"""CPU-only tests for the PR-2 DiffusionStage persistence cache.

The tests stub out the heavy ``_build_transformer`` path so the cache logic
can be exercised without loading a real 22B checkpoint. Integration-level
latent-hash parity is validated separately by running the profile harness
with and without ``--persist-transformer`` on a real GPU.
"""

from __future__ import annotations

import pytest
import torch

from ltx_core.components.noisers import GaussianNoiser
from ltx_core.loader.primitives import LoraPathStrengthAndSDOps
from ltx_pipelines.utils import blocks as blocks_module
from ltx_pipelines.utils.blocks import DiffusionStage


@pytest.fixture(autouse=True)
def _stub_cleanup_memory_for_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """``cleanup_memory()`` calls ``torch.cuda.synchronize`` which raises CPU-only.

    These tests are CPU-only by design (they stub ``_build_transformer``); patch
    the cleanup hook to a no-op so the persistence release path can be exercised
    without a CUDA context.
    """
    if not torch.cuda.is_available():
        monkeypatch.setattr(blocks_module, "cleanup_memory", lambda: None)


class _DummyTransformer(torch.nn.Module):
    """Minimal stand-in for X0Model.

    Implements ``.to("meta")`` so ``_release_cached_transformer`` can run
    without a CUDA context; carries a ``tag`` so tests can distinguish
    successive builds.
    """

    def __init__(self, tag: int) -> None:
        super().__init__()
        self.tag = tag
        # Register a trivial parameter so .to("meta") has something to move.
        self.register_parameter("_probe", torch.nn.Parameter(torch.zeros(1)))


def _make_stage(
    *,
    persist: bool = True,
    loras: tuple[LoraPathStrengthAndSDOps, ...] = (),
    torch_compile: bool = False,
) -> tuple[DiffusionStage, list[int]]:
    """Construct a DiffusionStage whose _build_transformer returns a counter.

    Returns the stage and a mutable ``build_log`` list that records one entry
    per call to ``_build_transformer``.
    """
    build_log: list[int] = []

    stage = DiffusionStage(
        checkpoint_path="/nonexistent/fake.safetensors",
        dtype=torch.float32,
        device=torch.device("cpu"),
        loras=loras,
        quantization=None,
        registry=None,
        torch_compile=torch_compile,
        persist_between_calls=persist,
    )

    def _stub_build(**_kwargs: object) -> _DummyTransformer:
        build_log.append(len(build_log))
        return _DummyTransformer(tag=len(build_log) - 1)

    stage._build_transformer = _stub_build  # type: ignore[method-assign]
    return stage, build_log


def test_cache_hit_reuses_same_object() -> None:
    """Two consecutive _transformer_ctx entries return the same object."""
    stage, build_log = _make_stage()

    with stage._transformer_ctx(streaming_prefetch_count=None) as first:
        first_id = id(first)
    # Second entry with the same cache key hits the cache.
    with stage._transformer_ctx(streaming_prefetch_count=None) as second:
        assert id(second) == first_id, "Cache hit should return the same object id"
    assert len(build_log) == 1, f"Expected a single build, got {len(build_log)}"


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="non-persist path goes through gpu_model() which calls torch.cuda.synchronize",
)
def test_disabled_persistence_builds_every_call() -> None:
    stage, build_log = _make_stage(persist=False)
    with stage._transformer_ctx(streaming_prefetch_count=None):
        pass
    with stage._transformer_ctx(streaming_prefetch_count=None):
        pass
    assert len(build_log) == 2, "persist_between_calls=False should rebuild each call"


def test_lora_change_invalidates_cache() -> None:
    """If the LoRA tuple changes between calls, the cache must rebuild."""
    stage, build_log = _make_stage()

    with stage._transformer_ctx(streaming_prefetch_count=None):
        pass
    # Mutate the loras tuple in place (simulates user swapping LoRA between calls).
    stage._loras = (LoraPathStrengthAndSDOps(path="/fake/lora.safetensors", strength=0.7, sd_ops=None),)
    with stage._transformer_ctx(streaming_prefetch_count=None):
        pass
    assert len(build_log) == 2, "Changing LoRAs should force a rebuild"


def test_persist_plus_streaming_raises_value_error() -> None:
    """Plan §P0 hard rule: persist_between_calls + streaming_prefetch_count is invalid."""
    stage, _ = _make_stage()
    noiser = GaussianNoiser(generator=torch.Generator().manual_seed(0))

    def _denoiser(*_args: object, **_kwargs: object) -> None:
        return None

    with pytest.raises(ValueError, match="incompatible"):
        stage(
            denoiser=_denoiser,  # type: ignore[arg-type]
            sigmas=torch.tensor([1.0, 0.0]),
            noiser=noiser,
            width=128,
            height=128,
            frames=1,
            fps=24.0,
            video=None,
            audio=None,
            streaming_prefetch_count=2,
        )


def test_close_releases_cached_transformer() -> None:
    stage, _ = _make_stage()
    with stage._transformer_ctx(streaming_prefetch_count=None):
        pass
    assert stage._cached_transformer is not None
    assert stage._cache_key is not None
    stage.close()
    assert stage._cached_transformer is None
    assert stage._cache_key is None


def test_context_manager_calls_close() -> None:
    stage, _ = _make_stage()
    with stage as s:
        with s._transformer_ctx(streaming_prefetch_count=None):
            pass
        assert s._cached_transformer is not None
    assert stage._cached_transformer is None
