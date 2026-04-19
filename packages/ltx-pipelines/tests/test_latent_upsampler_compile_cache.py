"""CPU-mockable unit tests for the PR-2 LatentUpsampler compile cache wiring.

These tests verify the cache-key and compile-gate contract of
:class:`VideoUpsampler` without loading a real checkpoint or requiring a GPU.
``torch.compile`` is replaced by ``unittest.mock.MagicMock`` so the test can
assert call counts deterministically.

Covered invariants
------------------
* Identical ``(torch_compile, dtype, device, upsampler_path)`` constructions
  produce identical ``_upsampler_key()`` tuples — cache-hit contract.
* Distinct ``torch_compile`` values produce distinct cache keys — compile vs
  eager cohabit safely.
* ``torch.compile`` is called exactly once when ``torch_compile=True`` AND
  ``persist_between_calls=True``.
* ``torch.compile`` is NOT called when ``torch_compile=True`` but
  ``persist_between_calls=False`` (no amortization path).
* ``torch.compile`` is NOT called when ``torch_compile=False`` regardless of
  persistence.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch

from ltx_pipelines.utils import blocks as blocks_module
from ltx_pipelines.utils.blocks import VideoUpsampler


@pytest.fixture(autouse=True)
def _stub_cleanup_memory_for_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """cleanup_memory() hits torch.cuda.synchronize; stub to no-op on CPU hosts."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(blocks_module, "cleanup_memory", lambda: None)


def _make_upsampler(
    *,
    torch_compile: bool,
    persist: bool,
    upsampler_path: str = "/fake/up.safetensors",
    checkpoint_path: str = "/fake/ckpt.safetensors",
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> VideoUpsampler:
    """Construct a VideoUpsampler. Builders are replaced post-hoc by callers."""
    return VideoUpsampler(
        checkpoint_path=checkpoint_path,
        upsampler_path=upsampler_path,
        dtype=dtype,
        device=device or torch.device("cpu"),
        registry=None,
        persist_between_calls=persist,
        torch_compile=torch_compile,
    )


# ---------------------------------------------------------------------------
# _upsampler_key() invariance + compile-dim discrimination
# ---------------------------------------------------------------------------


def test_upsampler_key_is_invariant_under_identical_config() -> None:
    """Two constructions with matching config produce the same cache key."""
    a = _make_upsampler(torch_compile=True, persist=True)
    b = _make_upsampler(torch_compile=True, persist=True)
    assert a._upsampler_key() == b._upsampler_key()


def test_upsampler_key_discriminates_on_torch_compile() -> None:
    """torch_compile bool is part of the cache key — compiled and eager never collide."""
    compiled = _make_upsampler(torch_compile=True, persist=True)
    eager = _make_upsampler(torch_compile=False, persist=True)
    assert compiled._upsampler_key() != eager._upsampler_key()


def test_upsampler_key_discriminates_on_dtype() -> None:
    a = _make_upsampler(torch_compile=True, persist=True, dtype=torch.float32)
    b = _make_upsampler(torch_compile=True, persist=True, dtype=torch.bfloat16)
    assert a._upsampler_key() != b._upsampler_key()


def test_upsampler_key_discriminates_on_path() -> None:
    a = _make_upsampler(torch_compile=True, persist=True, upsampler_path="/fake/a.safetensors")
    b = _make_upsampler(torch_compile=True, persist=True, upsampler_path="/fake/b.safetensors")
    assert a._upsampler_key() != b._upsampler_key()


def test_encoder_key_does_not_collide_with_upsampler_key() -> None:
    """The two per-instance slots must never share a cache key."""
    vu = _make_upsampler(torch_compile=True, persist=True)
    assert vu._encoder_key() != vu._upsampler_key()


# ---------------------------------------------------------------------------
# torch.compile gate: torch_compile AND persist_between_calls
# ---------------------------------------------------------------------------


class _DummyUpsampler(torch.nn.Module):
    """Minimal stand-in for a built ``LatentUpsampler`` instance."""

    def __init__(self) -> None:
        super().__init__()
        self.register_parameter("_probe", torch.nn.Parameter(torch.zeros(1)))


def _install_fake_builder(vu: VideoUpsampler, model_factory: MagicMock) -> None:
    """Replace the upsampler builder so ``_build_upsampler()`` yields ``model_factory()``."""
    fake_builder = MagicMock()
    build_step = MagicMock()
    # Chain: builder.build(...).to(...).eval() → model_factory()
    fake_builder.build.return_value = build_step
    build_step.to.return_value = build_step
    build_step.eval.side_effect = model_factory
    vu._upsampler_builder = fake_builder  # type: ignore[assignment]


def test_compile_called_once_when_compile_and_persist(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch_compile=True AND persist=True → torch.compile is invoked exactly once."""
    vu = _make_upsampler(torch_compile=True, persist=True)
    model_instance = _DummyUpsampler()
    model_factory = MagicMock(return_value=model_instance)
    _install_fake_builder(vu, model_factory)

    compile_mock = MagicMock(return_value=model_instance)
    monkeypatch.setattr(torch, "compile", compile_mock)

    built = vu._build_upsampler()
    assert built is model_instance
    assert compile_mock.call_count == 1, "torch.compile must be invoked once under (compile=T, persist=T)"
    # Mode + dynamic kwargs are load-bearing for the numerics contract
    # (Inductor-deterministic with dynamic=False).
    _, kwargs = compile_mock.call_args
    assert kwargs.get("mode") == "max-autotune-no-cudagraphs"
    assert kwargs.get("dynamic") is False


def test_compile_not_called_when_compile_but_not_persist(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch_compile=True AND persist=False → torch.compile NOT invoked (no amortization)."""
    vu = _make_upsampler(torch_compile=True, persist=False)
    model_instance = _DummyUpsampler()
    model_factory = MagicMock(return_value=model_instance)
    _install_fake_builder(vu, model_factory)

    compile_mock = MagicMock(return_value=model_instance)
    monkeypatch.setattr(torch, "compile", compile_mock)

    built = vu._build_upsampler()
    assert built is model_instance
    assert compile_mock.call_count == 0, (
        "torch.compile must NOT be invoked when persist=False (cold cost would regress wall-clock)"
    )


def test_compile_not_called_when_not_torch_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch_compile=False → torch.compile NEVER invoked regardless of persist."""
    for persist in (False, True):
        vu = _make_upsampler(torch_compile=False, persist=persist)
        model_instance = _DummyUpsampler()
        model_factory = MagicMock(return_value=model_instance)
        _install_fake_builder(vu, model_factory)

        compile_mock = MagicMock(return_value=model_instance)
        monkeypatch.setattr(torch, "compile", compile_mock)

        built = vu._build_upsampler()
        assert built is model_instance
        assert compile_mock.call_count == 0, (
            f"torch.compile must NOT be invoked when torch_compile=False (persist={persist})"
        )


def test_should_compile_gate_matrix() -> None:
    """Truth table: compile fires iff BOTH torch_compile AND persist_between_calls."""
    for tc in (False, True):
        for persist in (False, True):
            vu = _make_upsampler(torch_compile=tc, persist=persist)
            expected = tc and persist
            assert vu._should_compile_upsampler() is expected, (
                f"gate mismatch: torch_compile={tc}, persist={persist}"
            )
