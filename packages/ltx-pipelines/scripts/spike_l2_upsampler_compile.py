#!/usr/bin/env python
# ruff: noqa: T201
"""Iter-5 PR-2 Spike-L2 — ``LatentUpsampler`` compile recompile-explosion probe.

Pre-authorship harness for PR-2's ``torch.compile(dynamic=False)`` on
:class:`LatentUpsampler` inside :class:`VideoUpsampler`. Addresses the pre-mortem
scenario 2 (Dynamo guard explosion at 1024x1024): ``LatentUpsampler.forward()``
unpacks ``b, _, f, _, _ = latent.shape`` and runs several ``rearrange`` calls; if
the 3-tile temporal decomposition at 1024x1024x20s yields distinct ``f`` per tile,
``dynamic=False`` retraces the full graph for each distinct ``f``, hitting
Inductor's ``FxGraphCache`` with up to 3 new artifacts per generation.

What this script does
---------------------
1. Builds a standalone :class:`LatentUpsampler` from a real spatial-upsampler
   checkpoint (``--spatial-upsampler-path``).
2. Wraps it with ``torch.compile(mode="max-autotune-no-cudagraphs", dynamic=False)``.
3. Feeds it 3 synthetic bf16 latents matching the 3 temporal-tile shapes of a
   1024x1024x20s distilled run. Default shape is ``(1, 128, f_tile, 32, 32)`` per
   tile — the latent-space shape after Stage-1 (32x spatial, 8x temporal VAE
   compression). ``--varying-f`` toggles between a single-shape repeat (measures
   single-shape compile behavior) and 3 distinct ``f`` values (measures dynamic
   guard explosion).
4. Records ``torch._dynamo.utils.compile_times()`` and
   ``len(torch._inductor.codecache.FxGraphCache._cache)`` before and after each
   tile, emits an outcome classifier (A / b1 / b2 / skip-L2) per pre-mortem S2,
   and writes ``.omc/artifacts/profile/iter5/spike_l2_outcome.json``.

Outcome semantics
-----------------
* **A** — 1 compile artifact for all 3 tiles. ``dynamic=False`` is safe; proceed
  with PR-2 as designed.
* **b1** — >1 compile artifact but all distinct ``f`` tiles. Escalate: pad tiles
  to common ``f`` before feeding upsampler.
* **b2** — >1 artifact even with identical shapes. Escalate: try ``dynamic=True``
  with a fresh profile round.
* **skip** — compile cost > tolerance OR outcome ambiguous. Fall back to L1-only.

Usage
-----
.. code-block:: bash

    python packages/ltx-pipelines/scripts/spike_l2_upsampler_compile.py \\
        --spatial-upsampler-path ~/models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors \\
        --varying-f

Note
----
This spike requires a real ``LatentUpsampler`` checkpoint AND a CUDA GPU. The
outcome JSON is a pre-merge gate for PR-2: run this once before merging PR-2 and
record the outcome so the ``dynamic`` kwarg can be adjusted if needed. Without
GPU/checkpoint, the script exits with a clear diagnostic and does NOT write the
outcome file.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import sys
import time
from pathlib import Path

import torch

from ltx_core.loader.registry import DummyRegistry
from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder as Builder
from ltx_core.model.upsampler import LatentUpsamplerConfigurator

logger = logging.getLogger(__name__)


# Plan iter-5 PR-2 Spike-L2 — 3 temporal tiles for 1024x1024x20s distilled run.
# Default assumes the Stage-1 latent has (f = 7) frames per tile with 2-frame
# overlap — this is a **baseline guess** pending the real-run measurement. The
# script emits whatever `(b, c, f, h, w)` it actually fed the upsampler into
# `spike_l2_outcome.json:tiles_shapes` so the reader can verify.
_DEFAULT_LATENT_CHANNELS = 128
_DEFAULT_H = 32  # stage-1 latent H at 1024//2/32 (post-Stage1 pre-upsampler)
_DEFAULT_W = 32
_SINGLE_SHAPE_F = 7
_VARYING_F_VALUES: tuple[int, int, int] = (7, 9, 11)

_ARTIFACT_DIR = Path(__file__).resolve().parents[3] / ".omc" / "artifacts" / "profile" / "iter5"
_OUTCOME_FILENAME = "spike_l2_outcome.json"


def _build_upsampler(
    spatial_upsampler_path: str,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.nn.Module:
    """Construct a standalone ``LatentUpsampler`` from a real checkpoint."""
    builder = Builder(
        model_path=spatial_upsampler_path,
        model_class_configurator=LatentUpsamplerConfigurator,
        registry=DummyRegistry(),
    )
    return builder.build(device=device, dtype=dtype).to(device).eval()


def _snapshot_fxcache_size() -> int:
    """Best-effort ``FxGraphCache`` size probe. Returns 0 if the private API moves."""
    try:
        # torch._inductor.codecache.FxGraphCache._cache is dict-like keyed on graph hash.
        cache = torch._inductor.codecache.FxGraphCache._cache  # type: ignore[attr-defined]
        return len(cache)
    except Exception:
        logger.warning("FxGraphCache._cache unavailable; reporting 0.", exc_info=True)
        return 0


def _snapshot_compile_time_s() -> float:
    """Aggregate compile time (s) across all phases. Returns 0 if API moves."""
    try:
        # torch._dynamo.utils.compile_times() returns a list of
        # (phase_name, durations_list_s) tuples.
        phases = torch._dynamo.utils.compile_times()  # type: ignore[attr-defined]
        total = 0.0
        for _phase, durs in phases:
            total += float(sum(durs))
        return total
    except Exception:
        logger.warning("dynamo compile_times() unavailable; reporting 0.", exc_info=True)
        return 0.0


def _classify_outcome(
    cache_before: int,
    cache_after: int,
    tile_fs: tuple[int, ...],
    compile_time_s: float,
    cold_compile_budget_s: float,
) -> tuple[str, str]:
    """Map observed compile-cache behavior to PR-2 pre-mortem outcome codes.

    Returns (outcome, notes).
    """
    delta = cache_after - cache_before
    unique_fs = len(set(tile_fs))

    if compile_time_s > cold_compile_budget_s:
        return (
            "skip",
            f"cold compile cost {compile_time_s:.1f}s > budget {cold_compile_budget_s:.1f}s — "
            "skip L2 and attribute upsampler savings to L1 + later levers.",
        )
    if delta <= 1:
        return (
            "A",
            f"1 compile artifact for {len(tile_fs)} tiles (f={tile_fs}). dynamic=False is safe.",
        )
    # delta >= 2. Distinguish b1 (varying f) from b2 (same f).
    if unique_fs > 1:
        return (
            "b1",
            f"{delta} distinct compile artifacts for {unique_fs} distinct f values {tile_fs}. "
            "Escalate: pad temporal tiles to a common f before upsampler, OR try dynamic=True.",
        )
    return (
        "b2",
        f"{delta} compile artifacts despite identical shapes {tile_fs}. "
        "Escalate: dynamic=True profile round OR skip L2.",
    )


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--spatial-upsampler-path",
        type=str,
        required=True,
        help="Path to the spatial upsampler safetensors checkpoint.",
    )
    parser.add_argument(
        "--varying-f",
        action="store_true",
        help=(
            "Feed 3 tiles with distinct f values (7/9/11) to probe dynamic-guard "
            "explosion. Default: same shape repeated 3x (baseline single-shape test)."
        ),
    )
    parser.add_argument(
        "--latent-channels",
        type=int,
        default=_DEFAULT_LATENT_CHANNELS,
        help=f"Latent channel count (default: {_DEFAULT_LATENT_CHANNELS}).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=_DEFAULT_H,
        help=f"Latent spatial height (default: {_DEFAULT_H}, matches 1024/2/32 Stage-1).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=_DEFAULT_W,
        help=f"Latent spatial width (default: {_DEFAULT_W}, matches 1024/2/32 Stage-1).",
    )
    parser.add_argument(
        "--cold-compile-budget-s",
        type=float,
        default=90.0,
        help="Outcome is 'skip' if compile time exceeds this (s). Default: 90s.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(_ARTIFACT_DIR),
        help="Directory to write spike_l2_outcome.json.",
    )
    return parser


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _make_parser().parse_args()

    if not torch.cuda.is_available():
        print(
            "[spike_l2] CUDA not available — this spike requires a GPU and a real "
            "LatentUpsampler checkpoint. Not writing outcome file. "
            "TODO for user: run this on a GPU host before merging PR-2.",
            file=sys.stderr,
        )
        return 2

    ckpt = Path(args.spatial_upsampler_path).expanduser()
    if not ckpt.exists():
        print(f"[spike_l2] checkpoint missing: {ckpt}", file=sys.stderr)
        return 2

    device = torch.device("cuda")
    dtype = torch.bfloat16

    tile_fs: tuple[int, ...] = _VARYING_F_VALUES if args.varying_f else (_SINGLE_SHAPE_F,) * 3
    tiles_shapes: list[list[int]] = [
        [1, args.latent_channels, f, args.height, args.width] for f in tile_fs
    ]

    print(f"[spike_l2] building LatentUpsampler from {ckpt}")
    upsampler = _build_upsampler(str(ckpt), device, dtype)

    print("[spike_l2] applying torch.compile(mode=max-autotune-no-cudagraphs, dynamic=False)")
    compiled = torch.compile(upsampler, mode="max-autotune-no-cudagraphs", dynamic=False)

    cache_before = _snapshot_fxcache_size()
    compile_time_before = _snapshot_compile_time_s()
    print(f"[spike_l2] FxGraphCache size before: {cache_before}")
    print(f"[spike_l2] dynamo compile_times before: {compile_time_before:.3f}s")

    wall_clocks: list[float] = []
    per_tile_cache_after: list[int] = []
    with torch.inference_mode():
        for idx, shape in enumerate(tiles_shapes):
            b, c, f, h, w = shape
            latent = torch.randn(b, c, f, h, w, device=device, dtype=dtype)
            torch.cuda.synchronize(device=device)
            t0 = time.perf_counter()
            out = compiled(latent)
            torch.cuda.synchronize(device=device)
            t1 = time.perf_counter()
            wall_clocks.append(t1 - t0)
            size = _snapshot_fxcache_size()
            per_tile_cache_after.append(size)
            print(
                f"[spike_l2] tile {idx} shape={tuple(shape)} "
                f"wall={t1 - t0:.2f}s FxGraphCache={size} out_shape={tuple(out.shape)}"
            )

    cache_after = _snapshot_fxcache_size()
    compile_time_after = _snapshot_compile_time_s()
    compile_cost_s = compile_time_after - compile_time_before
    print(f"[spike_l2] FxGraphCache size after: {cache_after} (delta={cache_after - cache_before})")
    print(f"[spike_l2] dynamo compile_times delta: {compile_cost_s:.3f}s")

    outcome, notes = _classify_outcome(
        cache_before=cache_before,
        cache_after=cache_after,
        tile_fs=tile_fs,
        compile_time_s=compile_cost_s,
        cold_compile_budget_s=args.cold_compile_budget_s,
    )
    print(f"[spike_l2] outcome: {outcome} — {notes}")

    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / _OUTCOME_FILENAME
    payload = {
        "outcome": outcome,
        "compile_times_s": compile_cost_s,
        "cache_size_before": cache_before,
        "cache_size_after": cache_after,
        "per_tile_cache_after": per_tile_cache_after,
        "per_tile_wall_clock_s": wall_clocks,
        "tiles_shapes": tiles_shapes,
        "varying_f": bool(args.varying_f),
        "cold_compile_budget_s": args.cold_compile_budget_s,
        "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "notes": notes,
    }
    with out_path.open("w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[spike_l2] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
