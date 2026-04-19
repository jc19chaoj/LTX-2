"""Protocol definitions for the upsampler module."""

from typing import Protocol

from ltx_core.model.video_vae.ops import PerChannelStatistics


class HasPerChannelStatistics(Protocol):
    """Structural type for any module that exposes ``per_channel_statistics``.

    :func:`upsample_video` only needs access to ``per_channel_statistics.normalize`` and
    ``.un_normalize``. Accepting this Protocol instead of the concrete ``VideoEncoder``
    lets callers pass a lightweight :class:`PerChannelStatisticsOnly` helper and avoid
    loading the full ``VideoEncoder`` conv weights (~11 GiB).

    Any ``torch.nn.Module`` subclass with a ``per_channel_statistics: PerChannelStatistics``
    attribute satisfies this Protocol structurally. This Protocol is intentionally
    **not** ``@runtime_checkable``: :func:`typing.runtime_checkable` only validates
    method members, not data-attribute annotations, so a runtime check would be
    misleading. Static type checkers (mypy, pyright) enforce the contract correctly.
    """

    per_channel_statistics: PerChannelStatistics
