#!/usr/bin/env python
"""Plan §PR-1 / §PR-4 — deterministic profile harness for the distilled pipeline.

Runs ``DistilledPipeline`` end-to-end under ``torch.profiler`` with
``record_shapes=True`` and writes two artifacts next to ``--output-path``:

* ``REPORT.md`` — human-readable summary (wall time per phase, peak VRAM,
  top-20 kernels grouped by input shape, compile-times dump).
* ``report.json`` — machine-readable with the same content, plus a
  ``config`` block capturing every flag and an optional
  ``cublas_log_path`` when ``--cublas-log`` was set.

Compile-artifact accounting (plan §P3 mental model)
---------------------------------------------------
When ``--compile`` is set, ``compiling.py`` compiles each of the 48
transformer blocks individually. With persistence (``--persist-transformer``
default on), the same module serves Stage-1 half-res and Stage-2 full-res,
producing up to **48 blocks x 2 distinct shapes = 96 Inductor artifacts**.
Inductor ``cache_size_limit=256`` (``compiling.py:15``) leaves comfortable
headroom. This harness dumps ``torch._dynamo.utils.compile_times()`` and
``len(FxGraphCache._cache)`` so the ≤96+ε assertion can be verified post-hoc.

Example
-------
.. code-block:: bash

    python -m ltx_pipelines.scripts.profile_distilled \\
        --distilled-checkpoint-path ~/models/LTX-2.3/ltx-2.3-22b-distilled.safetensors \\
        --spatial-upsampler-path ~/models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors \\
        --gemma-root ~/models/gemma-3-12b-it-qat-q4_0-unquantized \\
        --prompt "a cat playing piano" \\
        --output-path /tmp/profile_out.mp4 \\
        --report-dir /tmp/profile_report \\
        --cublas-log
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch._dynamo.utils import compile_times
from torch._inductor.codecache import FxGraphCache

from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.utils.args import (
    default_2_stage_distilled_arg_parser,
    detect_checkpoint_path,
)
from ltx_pipelines.utils.constants import detect_params
from ltx_pipelines.utils.media_io import encode_video

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Phase timing
# ---------------------------------------------------------------------------


@dataclass
class PhaseTimings:
    """Accumulates wall-clock per phase."""

    phases: dict[str, float] = field(default_factory=dict)
    _stack: list[tuple[str, float]] = field(default_factory=list)

    def start(self, name: str) -> None:
        self._stack.append((name, time.perf_counter()))

    def stop(self, name: str) -> None:
        top_name, t0 = self._stack.pop()
        if top_name != name:
            raise RuntimeError(f"Phase stack mismatch: expected {top_name}, got {name}")
        self.phases[name] = time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _maybe_set_cublas_log(report_dir: Path, enable: bool) -> str | None:
    """Point CUBLAS logging at a file under ``report_dir`` when enabled.

    Note: cuBLAS reads these env vars at init time. To take effect, export
    them BEFORE starting Python. We still set them here so downstream
    cuBLASLt init (if any) can pick them up.
    """
    if not enable:
        return None
    log_path = report_dir / "cublas.log"
    os.environ["CUBLAS_LOGINFO_DBG"] = "1"
    os.environ["CUBLAS_LOGDEST_DBG"] = str(log_path)
    return str(log_path)


def _parse_args() -> tuple[Any, Path, bool]:
    checkpoint_path = detect_checkpoint_path(distilled=True)
    params = detect_params(checkpoint_path)
    parser = default_2_stage_distilled_arg_parser(params=params)
    parser.add_argument(
        "--report-dir",
        type=lambda p: Path(p).expanduser().resolve(),
        default=Path("./profile_report"),
        help="Directory where REPORT.md + report.json land.",
    )
    parser.add_argument(
        "--cublas-log",
        action="store_true",
        default=False,
        help="Set CUBLAS_LOGINFO_DBG/CUBLAS_LOGDEST_DBG to capture cuBLAS kernel dispatch to a file.",
    )
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
        default="reduce-overhead",
        help=(
            "Passthrough for torch.compile mode. Informational here; "
            "compiling.py currently wraps each block with defaults. Plan §P3 "
            "documents this as a follow-up to propagate through."
        ),
    )
    args = parser.parse_args()
    return args, args.report_dir, args.cublas_log


def _collect_top20_kernels(prof: torch.profiler.profile) -> list[dict[str, Any]]:
    """Aggregate top-20 kernels grouped by input shape, sorted by CUDA self time."""
    try:
        averages = prof.key_averages(group_by_input_shape=True)
    except Exception:
        logger.warning("profiler.key_averages failed; top20 kernels unavailable.", exc_info=True)
        return []

    # Sort by CUDA self time (device time), take top 20.
    sorted_rows = sorted(averages, key=lambda r: getattr(r, "self_cuda_time_total", 0), reverse=True)[:20]
    out: list[dict[str, Any]] = []
    for row in sorted_rows:
        out.append(
            {
                "name": row.key,
                "self_cuda_time_us": getattr(row, "self_cuda_time_total", 0),
                "cuda_time_us": getattr(row, "cuda_time_total", 0),
                "count": row.count,
                "input_shapes": [list(s) for s in getattr(row, "input_shapes", [])][:4],
            },
        )
    return out


def _compile_times_dump(compile_enabled: bool) -> tuple[Any, int | None]:
    """Return (compile_times_result, fx_cache_len) or (None, None) when --compile off."""
    if not compile_enabled:
        return None, None
    try:
        times_result = compile_times(repr="str", aggregate=True)
    except Exception:
        logger.warning("compile_times() unavailable.", exc_info=True)
        times_result = None

    fx_len: int | None = None
    try:
        cache = getattr(FxGraphCache, "_cache", None)
        if cache is not None:
            fx_len = len(cache)
    except Exception:
        logger.warning("FxGraphCache introspection failed.", exc_info=True)

    return times_result, fx_len


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


@torch.inference_mode()
def main() -> None:
    logging.getLogger().setLevel(logging.INFO)
    args, report_dir, cublas_log = _parse_args()
    report_dir.mkdir(parents=True, exist_ok=True)
    cublas_log_path = _maybe_set_cublas_log(report_dir, cublas_log)

    timings = PhaseTimings()

    timings.start("construct_pipeline")
    pipeline = DistilledPipeline(
        distilled_checkpoint_path=args.distilled_checkpoint_path,
        spatial_upsampler_path=args.spatial_upsampler_path,
        gemma_root=args.gemma_root,
        loras=tuple(args.lora) if args.lora else (),
        quantization=args.quantization,
        torch_compile=args.compile,
        persist_between_stages=args.persist_transformer,
        tune_blas=args.tune_blas,
        tune_blas_bf16_reorder=args.tune_blas_bf16_reorder,
    )
    timings.stop("construct_pipeline")

    tiling_config = TilingConfig.default()
    video_chunks_number = get_video_chunks_number(args.num_frames, tiling_config)

    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
        torch.cuda.reset_peak_memory_stats()

    timings.start("inference")
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        with_stack=False,
        profile_memory=False,
    ) as prof:
        video, audio = pipeline(
            prompt=args.prompt,
            seed=args.seed,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            frame_rate=args.frame_rate,
            images=args.images,
            tiling_config=tiling_config,
            enhance_prompt=args.enhance_prompt,
            streaming_prefetch_count=args.streaming_prefetch_count,
        )

        timings.start("encode_video")
        encode_video(
            video=video,
            fps=args.frame_rate,
            audio=audio,
            output_path=args.output_path,
            video_chunks_number=video_chunks_number,
        )
        timings.stop("encode_video")
    timings.stop("inference")

    # --------------------------
    # Collect profile artifacts
    # --------------------------
    top20 = _collect_top20_kernels(prof)
    compile_times_result, fx_cache_len = _compile_times_dump(args.compile)
    peak_vram = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0

    # Dump trace for external tools.
    trace_path = report_dir / "trace.json"
    try:
        prof.export_chrome_trace(str(trace_path))
    except Exception:
        logger.warning("chrome trace export failed.", exc_info=True)
        trace_path = None  # type: ignore[assignment]

    report: dict[str, Any] = {
        "config": {
            "prompt": args.prompt,
            "seed": args.seed,
            "height": args.height,
            "width": args.width,
            "num_frames": args.num_frames,
            "frame_rate": args.frame_rate,
            "compile": bool(args.compile),
            "compile_mode": args.compile_mode,
            "persist_transformer": bool(args.persist_transformer),
            "tune_blas": bool(args.tune_blas),
            "tune_blas_bf16_reorder": bool(args.tune_blas_bf16_reorder),
            "streaming_prefetch_count": args.streaming_prefetch_count,
            "quantization": None if args.quantization is None else args.quantization.sd_ops.name,
        },
        "wall_time_per_phase": timings.phases,
        "peak_vram_bytes": peak_vram,
        "top20_kernels": top20,
        "compile_times": compile_times_result,
        "fx_cache_len": fx_cache_len,
        "cublas_log_path": cublas_log_path,
        "trace_path": str(trace_path) if trace_path else None,
    }

    report_json_path = report_dir / "report.json"
    report_json_path.write_text(json.dumps(report, indent=2, default=str))

    lines: list[str] = [
        "# Distilled Pipeline Profile Report",
        "",
        "## Config",
        "```json",
        json.dumps(report["config"], indent=2),
        "```",
        "",
        "## Wall-time per phase (seconds)",
    ]
    for name, secs in timings.phases.items():
        lines.append(f"- `{name}`: {secs:.3f} s")
    lines += [
        "",
        f"## Peak VRAM: {peak_vram / (1024**3):.2f} GiB",
        "",
        "## Compile artifacts (plan §P3: expected ≤ 96 + ε when --compile + --persist-transformer)",
        f"- `compile_times`: `{compile_times_result}`",
        f"- `fx_cache_len`: {fx_cache_len}",
        "",
        "## Top-20 kernels (by self CUDA time)",
        "",
        "| # | Kernel | self_cuda_us | count | shapes |",
        "|---|--------|--------------|-------|--------|",
    ]
    for i, k in enumerate(top20, 1):
        lines.append(
            f"| {i} | `{k['name']}` | {k['self_cuda_time_us']} | {k['count']} | `{k['input_shapes']}` |",
        )
    if cublas_log_path:
        lines += ["", f"## cuBLAS log: `{cublas_log_path}`"]
    (report_dir / "REPORT.md").write_text("\n".join(lines) + "\n")

    logger.info("Profile report written to %s", report_dir)


if __name__ == "__main__":
    main()
