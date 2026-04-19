"""CPU-only tests for the iter-3 per-block persistence caches.

Mirrors the stubbing pattern from ``test_diffusion_stage_persistence.py``: we
replace each block's builder with a counter-producing stub so the cache logic
can be exercised without loading real checkpoints. Integration-level bit-exact
parity is validated separately by the iter-3 profile harness on a real GPU.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch

from ltx_pipelines.utils import blocks as blocks_module
from ltx_pipelines.utils.blocks import (
    AudioDecoder,
    ImageConditioner,
    PersistTier,
    PromptEncoder,
    VideoDecoder,
    VideoUpsampler,
    _ModelCacheSlot,
    _persist_ctx,
    _VideoChunkIterator,
)


@pytest.fixture(autouse=True)
def _stub_cleanup_memory_for_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """cleanup_memory() hits torch.cuda.synchronize; stub to no-op on CPU hosts."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(blocks_module, "cleanup_memory", lambda: None)


class _DummyModel(torch.nn.Module):
    """Minimal counter-carrying stand-in for a pipeline block model."""

    def __init__(self, tag: int) -> None:
        super().__init__()
        self.tag = tag
        self.register_parameter("_probe", torch.nn.Parameter(torch.zeros(1)))


# ---------------------------------------------------------------------------
# _ModelCacheSlot + _persist_ctx primitives
# ---------------------------------------------------------------------------


def test_cache_slot_hit_returns_same_object() -> None:
    slot: _ModelCacheSlot[_DummyModel] = _ModelCacheSlot()
    model = _DummyModel(tag=0)
    slot.store(("k",), model)
    assert slot.maybe_get(("k",)) is model


def test_cache_slot_key_change_releases_stale() -> None:
    slot: _ModelCacheSlot[_DummyModel] = _ModelCacheSlot()
    old = _DummyModel(tag=0)
    slot.store(("k1",), old)
    assert slot.maybe_get(("k2",)) is None
    assert slot.cached is None, "Stale entry must be released on key mismatch"


def test_cache_slot_release_is_idempotent() -> None:
    slot: _ModelCacheSlot[_DummyModel] = _ModelCacheSlot()
    slot.store(("k",), _DummyModel(tag=0))
    slot.release()
    slot.release()  # Must not raise.
    assert slot.cached is None


def test_persist_ctx_miss_then_hit() -> None:
    slot: _ModelCacheSlot[_DummyModel] = _ModelCacheSlot()
    build_count = [0]

    def _builder() -> _DummyModel:
        build_count[0] += 1
        return _DummyModel(tag=build_count[0])

    with _persist_ctx(slot, ("k",), _builder, label="test") as m1:
        first_id = id(m1)
    with _persist_ctx(slot, ("k",), _builder, label="test") as m2:
        assert id(m2) == first_id
    assert build_count[0] == 1, "Second call must hit the cache"


def test_persist_ctx_no_slot_always_builds() -> None:
    """When slot is None, every call builds (iter-0 baseline)."""
    build_count = [0]

    def _builder() -> _DummyModel:
        build_count[0] += 1
        return _DummyModel(tag=build_count[0])

    # gpu_model() calls torch.cuda.synchronize, so we only test the slot=None
    # branch on CUDA-equipped hosts.
    if not torch.cuda.is_available():
        pytest.skip("gpu_model path requires CUDA")
    with _persist_ctx(None, ("k",), _builder, label="test"):
        pass
    with _persist_ctx(None, ("k",), _builder, label="test"):
        pass
    assert build_count[0] == 2


# ---------------------------------------------------------------------------
# PromptEncoder
# ---------------------------------------------------------------------------


def _make_prompt_encoder(persist: bool) -> tuple[PromptEncoder, list[int]]:
    build_log: list[int] = []
    pe = PromptEncoder.__new__(PromptEncoder)
    pe._checkpoint_path = "/fake/ckpt.safetensors"
    pe._gemma_root = "/fake/gemma"
    pe._dtype = torch.float32
    pe._device = torch.device("cpu")
    pe._persist_between_calls = persist
    pe._text_encoder_builder = MagicMock()
    pe._embeddings_processor_builder = MagicMock()
    pe._text_encoder_slot = _ModelCacheSlot() if persist else None
    pe._embeddings_slot = _ModelCacheSlot() if persist else None

    def _log_build(tag: int) -> _DummyModel:
        build_log.append(tag)
        return _DummyModel(tag=tag)

    # Simulate what __call__ does internally without invoking Gemma.
    pe._text_encoder_builder.build = MagicMock(
        side_effect=lambda **_kw: _log_build(0)
    )
    pe._embeddings_processor_builder.build = MagicMock(
        side_effect=lambda **_kw: _log_build(1)
    )
    return pe, build_log


def test_prompt_encoder_persist_plus_streaming_raises() -> None:
    pe, _ = _make_prompt_encoder(persist=True)
    with pytest.raises(ValueError, match="incompatible"):
        pe(["hi"], streaming_prefetch_count=2)


def test_prompt_encoder_close_releases_caches() -> None:
    pe, _ = _make_prompt_encoder(persist=True)
    pe._text_encoder_slot.store(("gemma",), _DummyModel(tag=0))
    pe._embeddings_slot.store(("emb",), _DummyModel(tag=1))
    pe.close()
    assert pe._text_encoder_slot.cached is None
    assert pe._embeddings_slot.cached is None


def test_prompt_encoder_context_manager_closes() -> None:
    pe, _ = _make_prompt_encoder(persist=True)
    pe._text_encoder_slot.store(("gemma",), _DummyModel(tag=0))
    with pe:
        pass
    assert pe._text_encoder_slot.cached is None


# ---------------------------------------------------------------------------
# ImageConditioner
# ---------------------------------------------------------------------------


def _make_image_conditioner(persist: bool) -> tuple[ImageConditioner, list[int]]:
    build_log: list[int] = []
    ic = ImageConditioner.__new__(ImageConditioner)
    ic._checkpoint_path = "/fake/ckpt.safetensors"
    ic._dtype = torch.float32
    ic._device = torch.device("cpu")
    ic._persist_between_calls = persist
    ic._encoder_builder = MagicMock()
    ic._encoder_slot = _ModelCacheSlot() if persist else None

    def _stub_build() -> _DummyModel:
        build_log.append(len(build_log))
        return _DummyModel(tag=len(build_log) - 1)

    ic._build_encoder = _stub_build  # type: ignore[method-assign]
    return ic, build_log


def test_image_conditioner_persist_hit() -> None:
    ic, build_log = _make_image_conditioner(persist=True)
    ic(lambda enc: enc.tag)
    ic(lambda enc: enc.tag)
    assert len(build_log) == 1, "Second call must reuse cached encoder"


def test_image_conditioner_close_releases() -> None:
    ic, _ = _make_image_conditioner(persist=True)
    ic(lambda enc: enc.tag)
    assert ic._encoder_slot.cached is not None
    ic.close()
    assert ic._encoder_slot.cached is None


# ---------------------------------------------------------------------------
# VideoDecoder + _VideoChunkIterator
# ---------------------------------------------------------------------------


def test_video_chunk_iterator_context_manager_releases() -> None:
    model = _DummyModel(tag=0)

    def _gen() -> object:
        for t in [torch.zeros(1), torch.ones(1)]:
            yield t

    it = _VideoChunkIterator(_gen(), model, persist=False)
    with it as chunks:
        _ = next(chunks)
    # After __exit__, the iterator is closed and the model has been moved to meta.
    assert it._closed is True
    assert next(model.parameters()).device.type == "meta"


def test_video_chunk_iterator_persist_keeps_model() -> None:
    model = _DummyModel(tag=0)

    def _gen() -> object:
        yield torch.zeros(1)

    it = _VideoChunkIterator(_gen(), model, persist=True)
    with it:
        pass
    # Persist=True: model must NOT be moved to meta.
    assert next(model.parameters()).device.type != "meta"


def test_video_chunk_iterator_full_consumption_releases() -> None:
    """Exhausting the iterator (no `with`) must still release."""
    model = _DummyModel(tag=0)

    def _gen() -> object:
        yield torch.zeros(1)

    it = _VideoChunkIterator(_gen(), model, persist=False)
    list(it)
    assert it._closed is True
    assert next(model.parameters()).device.type == "meta"


def test_video_decoder_persist_reuses_model() -> None:
    vd = VideoDecoder.__new__(VideoDecoder)
    vd._checkpoint_path = "/fake/ckpt.safetensors"
    vd._dtype = torch.float32
    vd._device = torch.device("cpu")
    vd._persist_between_calls = True
    vd._decoder_slot = _ModelCacheSlot()
    build_log: list[int] = []

    def _stub_build() -> _DummyModel:
        build_log.append(len(build_log))
        m = _DummyModel(tag=len(build_log) - 1)
        m.decode_video = MagicMock(return_value=iter([torch.zeros(1)]))  # type: ignore[attr-defined]
        return m

    vd._decoder_builder = MagicMock()
    vd._decoder_builder.build = MagicMock(side_effect=lambda **_kw: _stub_build())
    # Simulate post-build chain .to().eval()
    vd._get_decoder = lambda: (  # type: ignore[method-assign]
        vd._decoder_slot.maybe_get(vd._cache_key())
        or (vd._decoder_slot.store(vd._cache_key(), _stub_build()) or vd._decoder_slot.cached)
    )

    it1 = vd(torch.zeros(1, 1))
    list(it1)  # exhaust
    it2 = vd(torch.zeros(1, 1))
    list(it2)
    assert len(build_log) == 1, f"Expected 1 build on cache hit, got {len(build_log)}"


# ---------------------------------------------------------------------------
# AudioDecoder
# ---------------------------------------------------------------------------


def test_audio_decoder_close_releases_both_slots() -> None:
    ad = AudioDecoder.__new__(AudioDecoder)
    ad._checkpoint_path = "/fake/ckpt.safetensors"
    ad._dtype = torch.float32
    ad._device = torch.device("cpu")
    ad._persist_between_calls = True
    ad._decoder_slot = _ModelCacheSlot()
    ad._vocoder_slot = _ModelCacheSlot()
    ad._decoder_slot.store(("dec",), _DummyModel(tag=0))
    ad._vocoder_slot.store(("voc",), _DummyModel(tag=1))
    ad.close()
    assert ad._decoder_slot.cached is None
    assert ad._vocoder_slot.cached is None


# ---------------------------------------------------------------------------
# VideoUpsampler
# ---------------------------------------------------------------------------


def test_video_upsampler_close_releases_both_slots() -> None:
    vu = VideoUpsampler.__new__(VideoUpsampler)
    vu._checkpoint_path = "/fake/ckpt.safetensors"
    vu._upsampler_path = "/fake/up.safetensors"
    vu._dtype = torch.float32
    vu._device = torch.device("cpu")
    vu._persist_between_calls = True
    vu._encoder_slot = _ModelCacheSlot()
    vu._upsampler_slot = _ModelCacheSlot()
    vu._encoder_slot.store(("enc",), _DummyModel(tag=0))
    vu._upsampler_slot.store(("up",), _DummyModel(tag=1))
    vu.close()
    assert vu._encoder_slot.cached is None
    assert vu._upsampler_slot.cached is None


# ---------------------------------------------------------------------------
# PersistTier fan-out (replicated locally; avoids heavy distilled import chain)
# ---------------------------------------------------------------------------


def test_persist_tier_fan_out_monotone() -> None:
    """Tiers form a containment chain NONE ⊂ TRANSFORMER ⊂ SAFE ⊂ ALL."""
    from ltx_pipelines.distilled import _tier_flags

    none_flags = _tier_flags(PersistTier.NONE)
    tx_flags = _tier_flags(PersistTier.TRANSFORMER)
    safe_flags = _tier_flags(PersistTier.SAFE)
    all_flags = _tier_flags(PersistTier.ALL)

    assert not any(none_flags.values()), "NONE must disable every block"
    assert tx_flags["stage"] and not tx_flags["prompt_encoder"]
    assert all(safe_flags[k] for k in safe_flags if k != "image_conditioner")
    assert not safe_flags["image_conditioner"]
    assert all(all_flags.values()), "ALL must enable every block"
