"""Iter-2 profile: distilled pipeline WITH P0 persist + P1a BLAS tuning + optional P3 compile.

Derived from ``scripts/profile_distilled.py`` (baseline harness). Key differences:
  - Constructs ``DistilledPipeline`` with ``persist_between_stages=True`` and
    ``tune_blas=True`` by default (matches the shipping CLI defaults).
  - Records two **warm** denoise runs through the same pipeline instance so
    the second run sees zero weight-load / zero build-transformer cost. This
    is the regime the P0/P1a speed-ups actually target.
  - Writes outputs under ``.omc/artifacts/profile/iter2/`` so baseline files
    are preserved.

Outputs (per run):
  trace.json.gz
  key_averages_cuda.txt / key_averages_cpu.txt
  events_summary.json     (phase -> kernel rows)
  meta.json               (config + phase totals)

Plus ``summary.json`` combining the cold+warm runs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.utils.constants import DISTILLED_SIGMAS, STAGE_2_DISTILLED_SIGMAS

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
log = logging.getLogger("profile_iter2")

PHASES = (
    "prompt_encode",
    "image_cond_s1",
    "stage1",
    "upsample",
    "image_cond_s2",
    "stage2",
    "video_decode",
    "audio_decode",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--distilled-checkpoint-path", required=True)
    p.add_argument("--spatial-upsampler-path", required=True)
    p.add_argument("--gemma-root", required=True)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--num-frames", type=int, default=25)
    p.add_argument("--frame-rate", type=float, default=24.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt", default="A cat walking across a sunlit kitchen, cinematic lighting, 4k")
    p.add_argument("--out-dir", default="/work/.omc/artifacts/profile/iter2")
    p.add_argument("--persist", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tune-blas", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tune-blas-bf16-reorder", action="store_true", default=False)
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument(
        "--runs",
        type=int,
        default=2,
        help="Run pipeline this many times inside profiler. Run 2+ demonstrates warm path with P0.",
    )
    return p.parse_args()


class _PhaseWrapper:
    def __init__(self, inner: Any, tag_fn: Any) -> None:
        self._inner = inner
        self._tag_fn = tag_fn

    def __call__(self, *a: Any, **kw: Any) -> Any:
        tag = self._tag_fn()
        with record_function(tag):
            return self._inner(*a, **kw)


def patch_pipeline_with_markers(pipeline: DistilledPipeline, run_idx: int) -> None:
    """Attach phase:* record_function markers. Tags are namespaced by run_idx so each
    run's events can be separated in analysis (stage1_r0, stage1_r1, ...).
    """
    stage_counter = {"n": 0}
    img_counter = {"n": 0}
    prefix = f"r{run_idx}"

    def next_stage_tag() -> str:
        stage_counter["n"] += 1
        return f"phase:{prefix}_stage{stage_counter['n']}"

    def next_img_tag() -> str:
        img_counter["n"] += 1
        return f"phase:{prefix}_image_cond_s{img_counter['n']}"

    pipeline.prompt_encoder = _PhaseWrapper(pipeline.prompt_encoder, lambda: f"phase:{prefix}_prompt_encode")  # type: ignore[assignment]
    pipeline.image_conditioner = _PhaseWrapper(pipeline.image_conditioner, next_img_tag)  # type: ignore[assignment]
    pipeline.stage = _PhaseWrapper(pipeline.stage, next_stage_tag)  # type: ignore[assignment]
    pipeline.upsampler = _PhaseWrapper(pipeline.upsampler, lambda: f"phase:{prefix}_upsample")  # type: ignore[assignment]

    orig_vdec = pipeline.video_decoder

    class _VideoDecWrapper:
        def __call__(self, *a: Any, **kw: Any) -> Any:
            with record_function(f"phase:{prefix}_video_decode"):
                it = orig_vdec(*a, **kw)
                chunks = list(it)
            return iter(chunks)

    pipeline.video_decoder = _VideoDecWrapper()  # type: ignore[assignment]
    pipeline.audio_decoder = _PhaseWrapper(pipeline.audio_decoder, lambda: f"phase:{prefix}_audio_decode")  # type: ignore[assignment]


def classify(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("flash_fwd", "flash_bwd", "pytorch_flash", "fmha_", "memefficient", "attentionkernel", "sdpa", "scaled_dot_product")):
        return "attention"
    if "cutlass" in n or "gemm" in n or "ampere_" in n or "sm80_" in n or "sm90_" in n or "sm100_" in n or "sm120_" in n or "sm121_" in n or "tensorop" in n or "matmul" in n or "nvjet" in n:
        return "GEMM"
    if "softmax" in n:
        return "softmax"
    if "layer_norm" in n or "layernorm" in n or "rms_norm" in n or "rmsnorm" in n:
        return "norm"
    if "memcpy" in n or "memset" in n:
        return "memory"
    if any(k in n for k in ("gather", "scatter", "index", "cat_", "split", "permute", "transpose", "clone", "contiguous", "copy_")):
        return "reshape/copy"
    if any(k in n for k in ("elementwise", "vectorized", "binaryfunctor", "unaryfunctor", "cunn_", "gelu", "silu", "swish", "cast", "to_copy", "activation")):
        return "elementwise"
    if "conv" in n or "cudnn" in n:
        return "conv"
    return "other"


def aggregate_events_by_phase(trace_path: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float]]:
    with gzip.open(trace_path, "rt") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])

    windows: list[tuple[str, float, float, str]] = []
    cpu_wall_ms: dict[str, float] = {}
    for e in events:
        name = e.get("name")
        if isinstance(name, str) and name.startswith("phase:") and "dur" in e:
            ts = float(e["ts"])
            dur = float(e["dur"])
            src = "gpu" if e.get("cat") == "gpu_user_annotation" else "cpu"
            windows.append((name.split(":", 1)[1], ts, ts + dur, src))
            if src == "cpu":
                cpu_wall_ms[name.split(":", 1)[1]] = dur / 1000.0

    windows.sort(key=lambda w: w[2] - w[1])  # innermost first

    def assign(ts: float) -> str:
        for nm, t0, t1, _src in windows:
            if t0 <= ts <= t1 and nm != "pipeline_total":
                return nm
        return "pipeline_total"

    per_phase: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(lambda: {"count": 0, "us": 0.0}))
    phase_total_us: dict[str, float] = defaultdict(float)

    for e in events:
        cat = e.get("cat")
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        name = str(e.get("name", "?"))
        ts = float(e.get("ts", 0))
        dur = float(e.get("dur", 0))
        phase = assign(ts)
        slot = per_phase[phase][name]
        slot["count"] += 1
        slot["us"] += dur
        phase_total_us[phase] += dur

    out: dict[str, list[dict[str, Any]]] = {}
    for phase, kernels in per_phase.items():
        total = phase_total_us[phase] or 1.0
        rows = [
            {
                "name": nm,
                "type": classify(nm),
                "count": v["count"],
                "us_total": round(v["us"], 2),
                "us_avg": round(v["us"] / max(v["count"], 1), 3),
                "pct_of_phase": round(100.0 * v["us"] / total, 3),
            }
            for nm, v in kernels.items()
        ]
        rows.sort(key=lambda r: r["us_total"], reverse=True)
        out[phase] = rows

    out["__cpu_wall_ms"] = cpu_wall_ms  # type: ignore[assignment]
    return out, dict(phase_total_us)


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    log.info(
        "Config: persist=%s tune_blas=%s bf16_reorder=%s compile=%s runs=%d h=%d w=%d frames=%d",
        args.persist, args.tune_blas, args.tune_blas_bf16_reorder, args.compile, args.runs,
        args.height, args.width, args.num_frames,
    )
    log.info("CUBLAS_LOGINFO_DBG=%s CUBLAS_LOGDEST_DBG=%s", os.environ.get("CUBLAS_LOGINFO_DBG"), os.environ.get("CUBLAS_LOGDEST_DBG"))

    log.info("Building DistilledPipeline ...")
    t0 = time.time()
    pipeline = DistilledPipeline(
        distilled_checkpoint_path=args.distilled_checkpoint_path,
        spatial_upsampler_path=args.spatial_upsampler_path,
        gemma_root=args.gemma_root,
        loras=[],
        quantization=None,
        torch_compile=args.compile,
        persist_between_stages=args.persist,
        tune_blas=args.tune_blas,
        tune_blas_bf16_reorder=args.tune_blas_bf16_reorder,
    )
    ctor_secs = time.time() - t0
    log.info("Pipeline constructed in %.1fs (weight load is lazy inside DiffusionStage)", ctor_secs)

    tiling_config = TilingConfig.default()
    video_chunks_number = get_video_chunks_number(args.num_frames, tiling_config)
    log.info("video_chunks_number=%d", video_chunks_number)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    per_run_wall: list[float] = []
    with torch.inference_mode(), profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=False,
        profile_memory=False,
    ) as prof:
        for i in range(args.runs):
            patch_pipeline_with_markers(pipeline, run_idx=i)
            run_tag = f"phase:pipeline_total_r{i}"
            log.info("Run %d/%d (%s) ...", i + 1, args.runs, run_tag)
            torch.cuda.synchronize()
            t_run0 = time.time()
            with record_function(run_tag):
                video_iter, _audio = pipeline(
                    prompt=args.prompt,
                    seed=args.seed + i,
                    height=args.height,
                    width=args.width,
                    num_frames=args.num_frames,
                    frame_rate=args.frame_rate,
                    images=[],
                    tiling_config=tiling_config,
                    enhance_prompt=False,
                    streaming_prefetch_count=None,
                )
                for _ in video_iter:
                    pass
            torch.cuda.synchronize()
            wall = time.time() - t_run0
            per_run_wall.append(wall)
            log.info("Run %d finished in %.1fs", i + 1, wall)

    peak_vram = int(torch.cuda.max_memory_allocated())
    log.info("Profile complete. Exporting outputs ...")

    trace_path = out / "trace.json"
    prof.export_chrome_trace(str(trace_path))
    with open(trace_path, "rb") as fi, gzip.open(str(trace_path) + ".gz", "wb", compresslevel=5) as fo:
        shutil.copyfileobj(fi, fo)
    trace_path.unlink()
    trace_gz = out / "trace.json.gz"

    ka = prof.key_averages()
    (out / "key_averages_cuda.txt").write_text(ka.table(sort_by="cuda_time_total", row_limit=80))
    (out / "key_averages_cpu.txt").write_text(ka.table(sort_by="cpu_time_total", row_limit=40))

    per_phase, phase_totals_us = aggregate_events_by_phase(trace_gz)
    cpu_wall = per_phase.pop("__cpu_wall_ms", {})  # type: ignore[arg-type]
    (out / "events_summary.json").write_text(json.dumps(per_phase, indent=2))

    summary = {
        "config": {
            "persist": args.persist,
            "tune_blas": args.tune_blas,
            "tune_blas_bf16_reorder": args.tune_blas_bf16_reorder,
            "compile": args.compile,
            "runs": args.runs,
            "height": args.height,
            "width": args.width,
            "num_frames": args.num_frames,
            "seed": args.seed,
            "prompt": args.prompt,
        },
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "ctor_secs": round(ctor_secs, 2),
        "per_run_wall_s": [round(w, 2) for w in per_run_wall],
        "peak_vram_bytes": peak_vram,
        "peak_vram_gib": round(peak_vram / (1024**3), 2),
        "stage_1_steps": len(DISTILLED_SIGMAS) - 1,
        "stage_2_steps": len(STAGE_2_DISTILLED_SIGMAS) - 1,
        "phase_wall_ms": cpu_wall,
        "phase_gpu_ms": {k: round(v / 1000.0, 2) for k, v in phase_totals_us.items()},
    }
    (out / "meta.json").write_text(json.dumps(summary, indent=2))

    log.info("Peak VRAM: %.2f GiB", summary["peak_vram_gib"])
    for k, v_ms in sorted(summary["phase_gpu_ms"].items()):
        log.info("  %s: %.1f ms GPU (wall %.1f ms)", k, v_ms, cpu_wall.get(k, 0.0))
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
