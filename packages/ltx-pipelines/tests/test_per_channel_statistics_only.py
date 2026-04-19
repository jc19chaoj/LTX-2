"""CPU-only parity tests for :class:`PerChannelStatisticsOnly` (PR-1b).

These tests verify that the tiny helper produces bit-exact (``torch.allclose`` with
``rtol=1e-6``) normalize/un_normalize output vs a reference
:class:`PerChannelStatistics` module with the same buffers, and that its state_dict
keys are a subset of those produced by :class:`VideoEncoder` under the
``per_channel_statistics.`` prefix.

No real checkpoint or GPU is required; we hand-construct statistics buffers and
default-constructed modules.
"""

from __future__ import annotations

import pytest
import torch

from ltx_core.model.video_vae import PerChannelStatisticsOnly
from ltx_core.model.video_vae.ops import PerChannelStatistics

_LATENT_CHANNELS = 128
_SHAPES: tuple[tuple[int, int, int, int, int], ...] = (
    (1, _LATENT_CHANNELS, 3, 32, 32),
    (1, _LATENT_CHANNELS, 9, 64, 64),
    (1, _LATENT_CHANNELS, 17, 16, 16),
)
_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16, torch.float32)


def _make_reference_stats(latent_channels: int) -> PerChannelStatistics:
    """Build a reference :class:`PerChannelStatistics` with deterministic buffers."""
    ref = PerChannelStatistics(latent_channels=latent_channels)
    gen = torch.Generator(device="cpu").manual_seed(42)
    # Plausible LTX-2 per-channel statistics ranges (std > 0).
    mean = torch.randn(latent_channels, generator=gen)
    std = torch.rand(latent_channels, generator=gen) + 0.5
    # Buffer names use dashes, matching the `register_buffer` calls in ops.py.
    ref.get_buffer("mean-of-means").copy_(mean)
    ref.get_buffer("std-of-means").copy_(std)
    return ref


def _copy_stats_buffers(source: PerChannelStatistics, target: PerChannelStatistics) -> None:
    target.get_buffer("mean-of-means").copy_(source.get_buffer("mean-of-means"))
    target.get_buffer("std-of-means").copy_(source.get_buffer("std-of-means"))


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_per_channel_statistics_only_parity_bf16_128ch(
    shape: tuple[int, int, int, int, int],
    dtype: torch.dtype,
) -> None:
    """``PerChannelStatisticsOnly`` must produce bit-identical normalize/un_normalize
    to a reference ``PerChannelStatistics`` with matching buffers, across shapes and dtypes."""
    reference = _make_reference_stats(_LATENT_CHANNELS)
    helper = PerChannelStatisticsOnly(latent_channels=_LATENT_CHANNELS)
    _copy_stats_buffers(reference, helper.per_channel_statistics)

    gen = torch.Generator(device="cpu").manual_seed(123)
    x = torch.randn(*shape, generator=gen).to(dtype)

    # Forward parity: un_normalize.
    ref_un = reference.un_normalize(x)
    helper_un = helper.per_channel_statistics.un_normalize(x)
    assert ref_un.shape == helper_un.shape
    assert ref_un.dtype == helper_un.dtype
    assert torch.allclose(ref_un, helper_un, rtol=1e-6, atol=0.0), (
        f"un_normalize mismatch for shape={shape}, dtype={dtype}"
    )

    # Round-trip parity: normalize.
    ref_norm = reference.normalize(x)
    helper_norm = helper.per_channel_statistics.normalize(x)
    assert ref_norm.shape == helper_norm.shape
    assert ref_norm.dtype == helper_norm.dtype
    assert torch.allclose(ref_norm, helper_norm, rtol=1e-6, atol=0.0), (
        f"normalize mismatch for shape={shape}, dtype={dtype}"
    )


def test_state_dict_keys_are_subset_of_full_encoder() -> None:
    """State_dict keys of ``PerChannelStatisticsOnly`` must be a subset of the
    ``per_channel_statistics.*`` keys a full ``VideoEncoder`` would expose.

    We avoid constructing a real ``VideoEncoder`` (heavy; requires the full config
    and would force building every conv layer on meta). Instead, we rely on the
    invariant that ``VideoEncoder.per_channel_statistics`` is a sub-module of type
    ``PerChannelStatistics`` — so for the ``per_channel_statistics.`` prefix, the
    expected keys are exactly those produced by a default ``PerChannelStatistics``
    at that prefix, which is identical to what ``PerChannelStatisticsOnly`` produces.
    """
    helper = PerChannelStatisticsOnly(latent_channels=_LATENT_CHANNELS)
    helper_keys = set(helper.state_dict().keys())

    # Synthesize the expected key set a full ``VideoEncoder`` would produce under
    # the ``per_channel_statistics.`` prefix.
    reference_stats = PerChannelStatistics(latent_channels=_LATENT_CHANNELS)
    expected_video_encoder_subset = {f"per_channel_statistics.{k}" for k in reference_stats.state_dict()}

    assert helper_keys.issubset(expected_video_encoder_subset), (
        f"helper keys {helper_keys} are not a subset of VideoEncoder's "
        f"per_channel_statistics.* keys {expected_video_encoder_subset}"
    )
    # Also confirm the helper actually loads the canonical stats keys (no empty set).
    assert "per_channel_statistics.mean-of-means" in helper_keys
    assert "per_channel_statistics.std-of-means" in helper_keys


def test_per_channel_statistics_only_default_latent_channels() -> None:
    """Default constructor produces the expected 128-channel buffers."""
    helper = PerChannelStatisticsOnly()
    assert helper.per_channel_statistics.get_buffer("mean-of-means").shape == (128,)
    assert helper.per_channel_statistics.get_buffer("std-of-means").shape == (128,)
