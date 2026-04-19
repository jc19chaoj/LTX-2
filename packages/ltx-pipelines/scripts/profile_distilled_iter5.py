#!/usr/bin/env python
# ruff: noqa: ANN401, ANN202
"""Iter-5 -- deterministic profile harness for the DistilledPipeline at 1024x1024 x 20 s.

Produces three artifacts under ``.omc/artifacts/profile/iter5/``:
  * ``baseline.json``                  -- machine-readable (schema v2 as specified in the plan).
  * ``baseline.md``                    -- human-readable summary.
  * ``baseline_kineto.pt.trace.json``  -- Chrome/Perfetto-compatible kineto trace.

When ``--cublas-log`` is passed, also writes ``cublas_baseline.log`` (via
``CUBLASLT_LOG_LEVEL=5`` / ``CUBLAS_LOGINFO_DBG``).

``--compare <prior_baseline.json>`` mode loads a prior ``baseline.json`` and the
current run's newly-produced ``baseline.json``, then emits PASS/FAIL against the
iter-5 gate (>=15% reduction on any top-3 kernel OR >=10% wall-clock reduction;
any top-10 kernel regressing >10% flips to FAIL even if other gates pass).

Runtime instrumentation (harness-local; production pipeline files are unmodified)
----------------------------------------------------------------------------------
Per-segment wall-clock for all eight named segments is captured by monkey-patching
the ``__call__`` methods of the six block instances that live on the constructed
``DistilledPipeline`` object.  The patches are applied inside
``_install_segment_patches()`` and removed in a ``try/finally`` block so the
pipeline is always left in its original state.  No file under ``ltx_pipelines/``
or ``ltx_core/`` is modified.

The ``DiffusionStage`` block is called twice per pipeline invocation (stage 1 then
stage 2).  The patch wrapper tracks a per-instance call counter and names the first
invocation ``"stage_1"`` and the second ``"stage_2"``, matching the plan schema.

``VideoUpsampler.__call__`` internally runs both the per-channel-statistics encoder
step and the upsampler forward pass.  Because the upsampler block does not expose
these as separate public methods, both sub-steps are recorded under a single
``"video_upsampler"`` segment; ``video_upsampler_encoder`` and
``video_upsampler_upsampler`` in ``baseline.json`` each receive half the measured
duration as a conservative approximation.  The kineto trace retains full
kernel-level attribution for offline sub-segment analysis.

Example
-------
.. code-block:: bash

    python packages/ltx-pipelines/scripts/profile_distilled_iter5.py \\
        --distilled-checkpoint-path ~/models/LTX-2.3/ltx-2.3-22b-distilled.safetensors \\
        --spatial-upsampler-path ~/models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors \\
        --gemma-root ~/models/gemma-3-12b-it-qat-q4_0-unquantized \\
        --prompt "a cat playing piano" \\
        --output-path /tmp/iter5_out.mp4 \\
        --compile \\
        --persist-tier safe \\
        --cublas-log

    # Compare current run against a prior baseline:
    python ... --compare .omc/artifacts/profile/iter5/baseline_prior.json
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import logging
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

# ---------------------------------------------------------------------------
# Importable gate helpers (CPU-only; no torch.cuda dependency)
# ---------------------------------------------------------------------------
# Insert scripts dir so iter5_gate is importable from tests without a
# package install.
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from iter5_gate import (  # noqa: E402
    CUTLASS_80_PATTERN,
    FLASH_ATTN_PATTERN,
    SM121_PATTERN,
    extract_segment_durations_from_events,
    parse_baseline,
    run_iter5_gate,
)

logger = logging.getLogger(__name__)

_DEFAULT_ARTIFACT_DIR = Path(".omc/artifacts/profile/iter5")
_DEFAULT_RESOLUTION = "1024x1024"
_DEFAULT_SECONDS = 20

# Eight named segments in pipeline execution order.
SEGMENT_NAMES: tuple[str, ...] = (
    "prompt_encoder",
    "image_conditioner",
    "stage_1",
    "video_upsampler_encoder",
    "video_upsampler_upsampler",
    "stage_2",
    "video_decoder",
    "audio_decoder",
)


# ---------------------------------------------------------------------------
# Segment timing event accumulator
# ---------------------------------------------------------------------------


@dataclass
class SegmentEvents:
    """Accumulates timing events emitted by the monkey-patch wrappers.

    Each event is a dict ``{"name": str, "cpu_time_s": float}`` as consumed by
    :func:`iter5_gate.extract_segment_durations_from_events`.
    """

    events: list[dict[str, Any]] = field(default_factory=list)

    def record(self, name: str, cpu_time_s: float) -> None:
        self.events.append({"name": name, "cpu_time_s": cpu_time_s})

    def durations(self) -> dict[str, float]:
        return extract_segment_durations_from_events(self.events)


# ---------------------------------------------------------------------------
# Runtime monkey-patch instrumentation
# ---------------------------------------------------------------------------


@contextlib.contextmanager  # type: ignore[arg-type]
def _install_segment_patches(pipeline: Any, seg_events: SegmentEvents):  # type: ignore[return]
    """Temporarily wrap pipeline block __call__ methods with timing + record_function.

    Patches applied (all on the already-constructed *pipeline* instance attributes;
    no class-level attributes or pipeline source files are modified):
      - ``pipeline.prompt_encoder``    --> segment "prompt_encoder"
      - ``pipeline.image_conditioner`` --> segment "image_conditioner"
      - ``pipeline.stage``             --> segment "stage_1" (1st call) / "stage_2" (2nd call)
      - ``pipeline.upsampler``         --> segments "video_upsampler_encoder" +
                                          "video_upsampler_upsampler" (split 50/50)
      - ``pipeline.video_decoder``     --> segment "video_decoder"
      - ``pipeline.audio_decoder``     --> segment "audio_decoder"

    All patches are removed unconditionally on context exit.
    """

    # Proxy objects replace the block attribute on the pipeline instance.  We
    # cannot override ``__call__`` at the instance level because Python's
    # ``obj(...)`` goes through ``type(obj).__call__`` and bypasses instance
    # attributes.  ``__getattr__`` delegates any non-call attribute access back
    # to the wrapped block so callers that reach into block internals still work.

    class _SimpleProxy:
        def __init__(self, block: Any, seg_name: str) -> None:
            self.__dict__["_block"] = block
            self.__dict__["_seg_name"] = seg_name

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            with torch.profiler.record_function(self._seg_name):
                result = self._block(*args, **kwargs)
            seg_events.record(self._seg_name, time.perf_counter() - t0)
            return result

        def __getattr__(self, item: str) -> Any:
            return getattr(self.__dict__["_block"], item)

    class _StageProxy:
        def __init__(self, block: Any) -> None:
            self.__dict__["_block"] = block
            self.__dict__["_count"] = 0

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            self.__dict__["_count"] += 1
            seg_name = "stage_1" if self._count == 1 else "stage_2"
            t0 = time.perf_counter()
            with torch.profiler.record_function(seg_name):
                result = self._block(*args, **kwargs)
            seg_events.record(seg_name, time.perf_counter() - t0)
            return result

        def __getattr__(self, item: str) -> Any:
            return getattr(self.__dict__["_block"], item)

    class _UpsamplerProxy:
        def __init__(self, block: Any) -> None:
            self.__dict__["_block"] = block

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            with torch.profiler.record_function("video_upsampler"):
                result = self._block(*args, **kwargs)
            elapsed = time.perf_counter() - t0
            half = elapsed / 2.0
            seg_events.record("video_upsampler_encoder", half)
            seg_events.record("video_upsampler_upsampler", half)
            return result

        def __getattr__(self, item: str) -> Any:
            return getattr(self.__dict__["_block"], item)

    _originals: dict[str, Any] = {}

    def _install(attr: str, proxy: Any) -> None:
        _originals[attr] = getattr(pipeline, attr)
        setattr(pipeline, attr, proxy)

    _install("prompt_encoder", _SimpleProxy(pipeline.prompt_encoder, "prompt_encoder"))
    _install("image_conditioner", _SimpleProxy(pipeline.image_conditioner, "image_conditioner"))
    _install("stage", _StageProxy(pipeline.stage))
    _install("upsampler", _UpsamplerProxy(pipeline.upsampler))
    _install("video_decoder", _SimpleProxy(pipeline.video_decoder, "video_decoder"))
    _install("audio_decoder", _SimpleProxy(pipeline.audio_decoder, "audio_decoder"))

    try:
        yield
    finally:
        for attr, original_block in _originals.items():
            setattr(pipeline, attr, original_block)


# ---------------------------------------------------------------------------
# cuBLAS log helper
# ---------------------------------------------------------------------------


def _maybe_set_cublas_log(artifact_dir: Path, enable: bool) -> Path | None:
    """Point cuBLAS logging to ``cublas_baseline.log`` when *enable* is True.

    Note: ``CUBLASLT_LOG_LEVEL`` is read at cuBLAS init time; export env vars
    BEFORE starting Python for guaranteed effect on the first GEMM call.
    """
    if not enable:
        return None
    log_path = artifact_dir / "cublas_baseline.log"
    os.environ["CUBLASLT_LOG_LEVEL"] = "5"
    os.environ["CUBLAS_LOGINFO_DBG"] = "1"
    os.environ["CUBLAS_LOGDEST_DBG"] = str(log_path)
    logger.info("cuBLAS log will be written to %s", log_path)
    return log_path


# ---------------------------------------------------------------------------
# Kernel collection helpers
# ---------------------------------------------------------------------------


def _collect_top20_kernels(prof: torch.profiler.profile) -> list[dict[str, Any]]:
    """Return top-20 kernels by self_cuda_us with raw names (not a category summary)."""
    try:
        averages = prof.key_averages(group_by_input_shape=True)
    except Exception:
        logger.warning("profiler.key_averages failed; top_20_kernels unavailable.", exc_info=True)
        return []

    sorted_rows = sorted(
        averages,
        key=lambda r: getattr(r, "self_device_time_total", 0),
        reverse=True,
    )[:20]

    total_cuda_us = sum(getattr(r, "self_device_time_total", 0) for r in sorted_rows) or 1

    out: list[dict[str, Any]] = []
    for row in sorted_rows:
        self_us = int(getattr(row, "self_device_time_total", 0))
        out.append(
            {
                "name": row.key,
                "self_cuda_us": self_us,
                "calls": row.count,
                "self_cuda_pct": round(100.0 * self_us / total_cuda_us, 2),
            }
        )
    return out


def _collect_segment_top_kernels(
    prof: torch.profiler.profile,
    segment_name: str,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Return top kernels (by self_cuda_us) whose key contains *segment_name* (best-effort)."""
    try:
        events = prof.key_averages(group_by_input_shape=True)
    except Exception:
        logger.warning("profiler.key_averages failed for segment %s.", segment_name, exc_info=True)
        return []

    matching = [e for e in events if segment_name in getattr(e, "key", "")]
    rows = sorted(
        matching or list(events),
        key=lambda r: getattr(r, "self_device_time_total", 0),
        reverse=True,
    )[:top_n]

    return [
        {
            "name": row.key,
            "self_cuda_us": int(getattr(row, "self_device_time_total", 0)),
            "calls": row.count,
        }
        for row in rows
    ]


def _count_prefix_in_top10(kernels: list[dict[str, Any]], prefix: str) -> int:
    return sum(1 for k in kernels[:10] if prefix in k["name"])


# ---------------------------------------------------------------------------
# Compare-mode helper
# ---------------------------------------------------------------------------


def _run_compare_and_log(prior_path: Path, current_path: Path) -> None:
    prior_data = parse_baseline(json.loads(prior_path.read_text()))
    current_data = parse_baseline(json.loads(current_path.read_text()))

    verdict = run_iter5_gate(prior_data, current_data)
    logger.info("Gate verdict: %s -- %s", verdict["verdict"], verdict["reason"])
    logger.info(
        "  wall_clock_gate=%s (drop=%.1f%%)",
        verdict["wall_clock_gate"],
        verdict["wall_clock_drop_pct"],
    )
    logger.info("  top3_kernel_gate=%s", verdict["top3_kernel_gate"])
    for drop in verdict["top3_drops"]:
        if drop.get("drop_pct") is not None:
            logger.info("    %s: %.1f%% drop", drop["name"], drop["drop_pct"])
        else:
            logger.info("    %s: %s", drop["name"], drop.get("status", "?"))
    for reg in verdict["regressions"]:
        logger.warning("  REGRESSION %s: +%.1f%%", reg["name"], reg["regression_pct"])


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    from ltx_pipelines.utils.args import (  # noqa: PLC0415
        default_2_stage_distilled_arg_parser,
        detect_checkpoint_path,
    )
    from ltx_pipelines.utils.constants import detect_params  # noqa: PLC0415

    checkpoint_path = detect_checkpoint_path(distilled=True)
    params = detect_params(checkpoint_path)
    parser = default_2_stage_distilled_arg_parser(params=params)

    parser.add_argument(
        "--resolution",
        type=str,
        default=_DEFAULT_RESOLUTION,
        metavar="WxH",
        help=f"Resolution as WxH (default: {_DEFAULT_RESOLUTION}).",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=float(_DEFAULT_SECONDS),
        help=f"Target video length in seconds (default: {_DEFAULT_SECONDS}).",
    )
    parser.add_argument(
        "--artifact-dir",
        type=lambda p: Path(p).expanduser().resolve(),
        default=_DEFAULT_ARTIFACT_DIR,
        help=f"Output directory for baseline artifacts (default: {_DEFAULT_ARTIFACT_DIR}).",
    )
    parser.add_argument(
        "--cublas-log",
        action="store_true",
        default=False,
        help="Capture CUBLASLT_LOG_LEVEL=5 to cublas_baseline.log in --artifact-dir.",
    )
    parser.add_argument(
        "--compare",
        type=lambda p: Path(p).expanduser().resolve(),
        default=None,
        metavar="PRIOR_BASELINE_JSON",
        help=(
            "After profiling, compare the new baseline.json against this prior file "
            "and emit PASS/FAIL via the iter-5 gate."
        ),
    )
    return parser


def _parse_resolution(resolution: str) -> tuple[int, int]:
    parts = str(resolution).split("x")
    if len(parts) != 2:
        logger.error("--resolution must be WxH, e.g. 1024x1024; got %r", resolution)
        sys.exit(1)
    return int(parts[0]), int(parts[1])


# ---------------------------------------------------------------------------
# Pipeline construction
# ---------------------------------------------------------------------------


def _build_pipeline(args: argparse.Namespace) -> Any:
    from ltx_pipelines.distilled import DistilledPipeline  # noqa: PLC0415
    from ltx_pipelines.utils.blocks import PersistTier  # noqa: PLC0415

    persist_tier_str: str = getattr(args, "persist_tier", "safe")
    persist_tier = PersistTier[persist_tier_str.upper()]

    t0 = time.perf_counter()
    pipeline = DistilledPipeline(
        distilled_checkpoint_path=args.distilled_checkpoint_path,
        spatial_upsampler_path=args.spatial_upsampler_path,
        gemma_root=args.gemma_root,
        loras=list(args.lora) if args.lora else [],
        quantization=args.quantization,
        torch_compile=args.compile,
        persist_tier=persist_tier,
        tune_blas=args.tune_blas,
        tune_blas_bf16_reorder=args.tune_blas_bf16_reorder,
    )
    logger.info("Pipeline constructed in %.2f s", time.perf_counter() - t0)
    return pipeline


# ---------------------------------------------------------------------------
# Instrumented inference
# ---------------------------------------------------------------------------


def _run_profiled_inference(
    pipeline: Any,
    args: argparse.Namespace,
    width: int,
    height: int,
    tiling_config: Any,
    activities: list[torch.profiler.ProfilerActivity],
) -> tuple[torch.profiler.profile, dict[str, float], Any, Any, float]:
    """Run the pipeline under torch.profiler with monkey-patch segment instrumentation.

    Returns ``(prof, segment_durations, video, audio, wall_clock_total_s)``.

    ``segment_durations`` is a ``{name: seconds}`` dict for all eight segments.
    ``stage_2.wall_clock_s`` is a positive float captured by the patch on
    ``pipeline.stage``'s second invocation -- resolving plan D2.
    """
    seg_events = SegmentEvents()
    t0_total = time.perf_counter()

    with (
        torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            with_stack=False,
            profile_memory=False,
            acc_events=True,
        ) as prof,
        _install_segment_patches(pipeline, seg_events),
    ):
        video, audio = pipeline(
                prompt=args.prompt,
                seed=args.seed,
                height=height,
                width=width,
                num_frames=args.num_frames,
                frame_rate=args.frame_rate,
                images=args.images,
                tiling_config=tiling_config,
                enhance_prompt=args.enhance_prompt,
                streaming_prefetch_count=args.streaming_prefetch_count,
            )

    wall_clock_total_s = time.perf_counter() - t0_total
    logger.info("Total wall-clock (inference): %.2f s", wall_clock_total_s)

    segment_durations = seg_events.durations()
    for name in SEGMENT_NAMES:
        logger.info("  segment %-30s %.3f s", name, segment_durations.get(name, 0.0))

    return prof, segment_durations, video, audio, wall_clock_total_s


# ---------------------------------------------------------------------------
# Artifact assembly
# ---------------------------------------------------------------------------


def _build_baseline_json(
    args: argparse.Namespace,
    persist_tier_str: str,
    segment_durations: dict[str, float],
    top20: list[dict[str, Any]],
    segment_kernels: dict[str, list[dict[str, Any]]],
    wall_clock_total_s: float,
    peak_vram_gib: float,
    sm121_count: int,
    cutlass_80_count: int,
    flash_attn_count: int,
) -> dict[str, Any]:
    now_iso = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()

    def _seg_entry(name: str) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "wall_clock_s": segment_durations.get(name, 0.0),
            "top_kernels": segment_kernels.get(name, []),
        }
        if name == "stage_1":
            entry["ran"] = True
        return entry

    stage_2_wall = segment_durations.get("stage_2")
    stage_2_entry: dict[str, Any] = {
        "ran": stage_2_wall is not None and stage_2_wall > 0.0,
        "wall_clock_s": stage_2_wall if stage_2_wall is not None else None,
        "top_kernels": segment_kernels.get("stage_2"),
    }

    return {
        "iter": 5,
        "captured_at": now_iso,
        "resolution": args.resolution,
        "seconds": args.seconds,
        "persist_tier": persist_tier_str,
        "torch_compile": bool(args.compile),
        "wall_clock_total_s": wall_clock_total_s,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "segments": {
            "prompt_encoder": _seg_entry("prompt_encoder"),
            "image_conditioner": _seg_entry("image_conditioner"),
            "stage_1": _seg_entry("stage_1"),
            "video_upsampler_encoder": _seg_entry("video_upsampler_encoder"),
            "video_upsampler_upsampler": _seg_entry("video_upsampler_upsampler"),
            "stage_2": stage_2_entry,
            "video_decoder": _seg_entry("video_decoder"),
            "audio_decoder": _seg_entry("audio_decoder"),
        },
        "top_20_kernels": top20,
        "sm121_count_top_10": sm121_count,
        "cutlass_80_count_top_10": cutlass_80_count,
        "flash_attn_count_top_10": flash_attn_count,
    }


def _build_baseline_md(
    baseline_data: dict[str, Any],
    segment_durations: dict[str, float],
    top20: list[dict[str, Any]],
    sm121_count: int,
    cutlass_80_count: int,
    flash_attn_count: int,
    trace_path: Path | None,
) -> str:
    wall_clock_total_s: float = baseline_data["wall_clock_total_s"]
    peak_vram_gib: float = baseline_data["peak_vram_gib"]
    now_iso: str = baseline_data["captured_at"]

    lines: list[str] = [
        "# Iter-5 DistilledPipeline Profile Baseline",
        "",
        f"**Captured**: {now_iso}",
        f"**Resolution**: {baseline_data['resolution']}  **Seconds**: {baseline_data['seconds']}",
        (
            f"**torch_compile**: {baseline_data['torch_compile']}"
            f"  **persist_tier**: {baseline_data['persist_tier']}"
        ),
        "",
        f"## Total wall-clock: {wall_clock_total_s:.2f} s",
        f"## Peak VRAM: {peak_vram_gib:.2f} GiB",
        "",
        "## Per-segment wall-clock",
    ]
    for name in SEGMENT_NAMES:
        wc = segment_durations.get(name, 0.0)
        lines.append(f"- `{name}`: {wc:.3f} s")

    lines += [
        "",
        "## Top-20 kernels (by self_cuda_us)",
        "",
        (
            f"nvjet_sm121_* in top-10: **{sm121_count}**  "
            f"cutlass_80_* in top-10: **{cutlass_80_count}**  "
            f"flash_attn_* in top-10: **{flash_attn_count}**"
        ),
        "",
        "| # | Kernel | self_cuda_us | calls | self_cuda_pct |",
        "|---|--------|-------------|-------|--------------|",
    ]
    for i, k in enumerate(top20, 1):
        lines.append(
            f"| {i} | `{k['name']}` | {k['self_cuda_us']} | {k['calls']} | {k['self_cuda_pct']:.2f}% |"
        )

    if trace_path is not None:
        lines += ["", f"## Kineto trace: `{trace_path}`"]

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


@torch.inference_mode()
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = _build_parser()
    args = parser.parse_args()

    width, height = _parse_resolution(args.resolution)
    persist_tier_str: str = getattr(args, "persist_tier", "safe")

    artifact_dir: Path = args.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    _maybe_set_cublas_log(artifact_dir, args.cublas_log)

    from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number  # noqa: PLC0415
    from ltx_pipelines.utils.media_io import encode_video  # noqa: PLC0415

    pipeline = _build_pipeline(args)
    tiling_config = TilingConfig.default()
    video_chunks_number = get_video_chunks_number(args.num_frames, tiling_config)

    activities: list[torch.profiler.ProfilerActivity] = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
        torch.cuda.reset_peak_memory_stats()

    prof, segment_durations, video, audio, wall_clock_total_s = _run_profiled_inference(
        pipeline, args, width, height, tiling_config, activities
    )

    encode_video(
        video=video,
        fps=args.frame_rate,
        audio=audio,
        output_path=args.output_path,
        video_chunks_number=video_chunks_number,
    )

    top20 = _collect_top20_kernels(prof)
    sm121_count = _count_prefix_in_top10(top20, SM121_PATTERN)
    cutlass_80_count = _count_prefix_in_top10(top20, CUTLASS_80_PATTERN)
    flash_attn_count = _count_prefix_in_top10(top20, FLASH_ATTN_PATTERN)

    logger.info(
        "Top-10 kernel summary: nvjet_sm121_*=%d  cutlass_80_*=%d  flash_attn_*=%d",
        sm121_count,
        cutlass_80_count,
        flash_attn_count,
    )

    peak_vram_bytes = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    peak_vram_gib = peak_vram_bytes / (1024**3)

    trace_path: Path | None = artifact_dir / "baseline_kineto.pt.trace.json"
    try:
        assert trace_path is not None
        prof.export_chrome_trace(str(trace_path))
        logger.info("Kineto trace written to %s", trace_path)
    except Exception:
        logger.warning("Chrome trace export failed.", exc_info=True)
        trace_path = None

    segment_kernels: dict[str, list[dict[str, Any]]] = {
        name: _collect_segment_top_kernels(prof, name) for name in SEGMENT_NAMES
    }

    baseline_data = _build_baseline_json(
        args=args,
        persist_tier_str=persist_tier_str,
        segment_durations=segment_durations,
        top20=top20,
        segment_kernels=segment_kernels,
        wall_clock_total_s=wall_clock_total_s,
        peak_vram_gib=peak_vram_gib,
        sm121_count=sm121_count,
        cutlass_80_count=cutlass_80_count,
        flash_attn_count=flash_attn_count,
    )

    baseline_json_path = artifact_dir / "baseline.json"
    baseline_json_path.write_text(json.dumps(baseline_data, indent=2, default=str))
    logger.info("baseline.json written to %s", baseline_json_path)

    baseline_md = _build_baseline_md(
        baseline_data=baseline_data,
        segment_durations=segment_durations,
        top20=top20,
        sm121_count=sm121_count,
        cutlass_80_count=cutlass_80_count,
        flash_attn_count=flash_attn_count,
        trace_path=trace_path,
    )
    (artifact_dir / "baseline.md").write_text(baseline_md)
    logger.info("baseline.md written to %s", artifact_dir / "baseline.md")

    if args.compare is not None:
        logger.info("Comparing against prior baseline: %s", args.compare)
        try:
            _run_compare_and_log(args.compare, baseline_json_path)
        except ValueError as exc:
            logger.error("Gate comparison failed: %s", exc)
            sys.exit(1)

    logger.info("All iter-5 artifacts written to %s", artifact_dir)


if __name__ == "__main__":
    main()
