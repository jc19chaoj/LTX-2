"""Iter-4 profile: DistilledPipeline GEMM-kernel triage harness.

Extends ``scripts/profile_distilled_iter3.py`` with two iter-4 additions:

  1. **Per-kernel snapshot** (``baseline.json``): name, call count, self-CUDA-µs,
     mean µs per kernel, derived from ``prof.key_averages()``. Enables the
     per-US gate comparison required by PR-2/3/4 (≥20% drop on the top kernel
     OR emergence of ``nvjet_sm121_*`` kernels).

  2. **Gate check** (``--gate-check BASELINE_PATH``): compares the run's
     kernel snapshot against ``BASELINE_PATH`` and reports:
       - top-kernel self-CUDA-µs delta (%),
       - ``nvjet_sm121`` kernel presence/absence,
       - any top-10 kernel that regressed > 10% (pre-mortem S2 guard),
       - PASS / FAIL verdict per US-1's BOTH(≥20% drop, nvjet_sm121>0) gate.

See ``.omc/plans/ltx23-distilled-iter4-gemm.md`` for the PR-1..PR-5 cascade.

The underlying profile loop is unchanged from iter-3; this script adds:
  - ``--baseline-out PATH``      → write per-kernel snapshot (default:
                                   ``<out-dir>/baseline.json``),
  - ``--gate-check BASELINE``    → compare against ``BASELINE`` and exit
                                   non-zero on FAIL,
  - ``--us-label US-1``          → label the generated artifacts for audit
                                   (e.g. ``cascade_results.json`` row key).

``CUBLAS_LOGINFO_DBG`` / ``CUBLAS_LOGDEST_DBG`` must be exported *before* the
Python process starts (cuBLAS reads at init). See ``scripts/with_blas_tuning.sh``
for the shell-exec wrapper that PR-2 US-2 promotes these to.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iter4_gate import SM121_PATTERN, TOP_KERNEL_PATTERN, build_kernel_snapshot, run_gate_check  # noqa: E402

from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number  # noqa: E402
from ltx_pipelines.distilled import DistilledPipeline  # noqa: E402
from ltx_pipelines.utils.blocks import PersistTier  # noqa: E402
from ltx_pipelines.utils.constants import DISTILLED_SIGMAS, STAGE_2_DISTILLED_SIGMAS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
log = logging.getLogger("profile_iter4")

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

_WRAPPED_ATTRS = (
    "prompt_encoder",
    "image_conditioner",
    "stage",
    "upsampler",
    "video_decoder",
    "audio_decoder",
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
    p.add_argument("--out-dir", default="/workspace/.omc/artifacts/profile/iter4")
    p.add_argument(
        "--persist-tier",
        choices=("none", "transformer", "safe", "all"),
        default="safe",
    )
    p.add_argument("--tune-blas", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tune-blas-bf16-reorder", action="store_true", default=False)
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument(
        "--runs",
        type=int,
        default=2,
        help="Run pipeline this many times inside profiler. Run 2+ exercises the warm path.",
    )
    p.add_argument(
        "--baseline-out",
        default=None,
        help="Path to write per-kernel snapshot JSON. Defaults to <out-dir>/baseline.json.",
    )
    p.add_argument(
        "--gate-check",
        default=None,
        help="Path to a baseline JSON to compare the current run's kernel snapshot against.",
    )
    p.add_argument(
        "--us-label",
        default="baseline",
        help="Label (e.g. US-1/US-2/...) stamped into artifacts for audit.",
    )
    return p.parse_args()


class _PhaseWrapper:
    def __init__(self, inner: Any, tag_fn: Any) -> None:
        self._inner = inner
        self._tag_fn = tag_fn

    def __call__(self, *a: Any, **kw: Any) -> Any:
        with record_function(self._tag_fn()):
            return self._inner(*a, **kw)


class _VideoDecWrapper:
    def __init__(self, inner: Any, tag: str) -> None:
        self._inner = inner
        self._tag = tag

    def __call__(self, *a: Any, **kw: Any) -> Any:
        with record_function(self._tag):
            it = self._inner(*a, **kw)
            chunks = list(it)
        return iter(chunks)


def _snapshot_blocks(pipeline: DistilledPipeline) -> dict[str, Any]:
    return {name: getattr(pipeline, name) for name in _WRAPPED_ATTRS}


def apply_markers(pipeline: DistilledPipeline, originals: dict[str, Any], run_idx: int) -> None:
    prefix = f"r{run_idx}"
    stage_counter = {"n": 0}
    img_counter = {"n": 0}

    def next_stage_tag() -> str:
        stage_counter["n"] += 1
        return f"phase:{prefix}_stage{stage_counter['n']}"

    def next_img_tag() -> str:
        img_counter["n"] += 1
        return f"phase:{prefix}_image_cond_s{img_counter['n']}"

    pipeline.prompt_encoder = _PhaseWrapper(  # type: ignore[assignment]
        originals["prompt_encoder"], lambda: f"phase:{prefix}_prompt_encode"
    )
    pipeline.image_conditioner = _PhaseWrapper(  # type: ignore[assignment]
        originals["image_conditioner"], next_img_tag
    )
    pipeline.stage = _PhaseWrapper(  # type: ignore[assignment]
        originals["stage"], next_stage_tag
    )
    pipeline.upsampler = _PhaseWrapper(  # type: ignore[assignment]
        originals["upsampler"], lambda: f"phase:{prefix}_upsample"
    )
    pipeline.video_decoder = _VideoDecWrapper(  # type: ignore[assignment]
        originals["video_decoder"], f"phase:{prefix}_video_decode"
    )
    pipeline.audio_decoder = _PhaseWrapper(  # type: ignore[assignment]
        originals["audio_decoder"], lambda: f"phase:{prefix}_audio_decode"
    )


def classify(name: str) -> str:
    n = name.lower()
    if any(
        k in n
        for k in (
            "flash_fwd",
            "flash_bwd",
            "pytorch_flash",
            "fmha_",
            "memefficient",
            "attentionkernel",
            "sdpa",
            "scaled_dot_product",
        )
    ):
        return "attention"
    if (
        "cutlass" in n
        or "gemm" in n
        or "ampere_" in n
        or "sm80_" in n
        or "sm90_" in n
        or "sm100_" in n
        or "sm120_" in n
        or "sm121_" in n
        or "tensorop" in n
        or "matmul" in n
        or "nvjet" in n
    ):
        return "GEMM"
    if "softmax" in n:
        return "softmax"
    if "layer_norm" in n or "layernorm" in n or "rms_norm" in n or "rmsnorm" in n:
        return "norm"
    if "memcpy" in n or "memset" in n:
        return "memory"
    if any(
        k in n
        for k in (
            "gather",
            "scatter",
            "index",
            "cat_",
            "split",
            "permute",
            "transpose",
            "clone",
            "contiguous",
            "copy_",
        )
    ):
        return "reshape/copy"
    if any(
        k in n
        for k in (
            "elementwise",
            "vectorized",
            "binaryfunctor",
            "unaryfunctor",
            "cunn_",
            "gelu",
            "silu",
            "swish",
            "cast",
            "to_copy",
            "activation",
        )
    ):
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

    windows.sort(key=lambda w: w[2] - w[1])

    def assign(ts: float) -> str:
        for nm, t0, t1, _src in windows:
            if t0 <= ts <= t1 and nm != "pipeline_total":
                return nm
        return "pipeline_total"

    per_phase: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(lambda: {"count": 0, "us": 0.0})
    )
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

    persist_tier = PersistTier(args.persist_tier)

    log.info(
        "Config: persist_tier=%s tune_blas=%s bf16_reorder=%s compile=%s runs=%d h=%d w=%d frames=%d us_label=%s",
        persist_tier.value,
        args.tune_blas,
        args.tune_blas_bf16_reorder,
        args.compile,
        args.runs,
        args.height,
        args.width,
        args.num_frames,
        args.us_label,
    )
    log.info(
        "CUBLAS_LOGINFO_DBG=%s CUBLAS_LOGDEST_DBG=%s TORCH_CUDA_ARCH_LIST=%s",
        os.environ.get("CUBLAS_LOGINFO_DBG"),
        os.environ.get("CUBLAS_LOGDEST_DBG"),
        os.environ.get("TORCH_CUDA_ARCH_LIST"),
    )

    log.info("Building DistilledPipeline (persist_tier=%s) ...", persist_tier.value)
    t0 = time.time()
    with DistilledPipeline(
        distilled_checkpoint_path=args.distilled_checkpoint_path,
        spatial_upsampler_path=args.spatial_upsampler_path,
        gemma_root=args.gemma_root,
        loras=[],
        quantization=None,
        torch_compile=args.compile,
        persist_tier=persist_tier,
        tune_blas=args.tune_blas,
        tune_blas_bf16_reorder=args.tune_blas_bf16_reorder,
    ) as pipeline:
        ctor_secs = time.time() - t0
        log.info("Pipeline constructed in %.1fs", ctor_secs)

        tiling_config = TilingConfig.default()
        video_chunks_number = get_video_chunks_number(args.num_frames, tiling_config)
        log.info("video_chunks_number=%d", video_chunks_number)

        originals = _snapshot_blocks(pipeline)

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
                apply_markers(pipeline, originals, run_idx=i)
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
                    if hasattr(video_iter, "__enter__"):
                        with video_iter as chunks:
                            for _ in chunks:
                                pass
                    else:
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

    kernel_snapshot = build_kernel_snapshot(per_phase)
    snapshot_payload = {
        "us_label": args.us_label,
        "config": {
            "persist_tier": persist_tier.value,
            "tune_blas": args.tune_blas,
            "tune_blas_bf16_reorder": args.tune_blas_bf16_reorder,
            "compile": args.compile,
            "runs": args.runs,
            "height": args.height,
            "width": args.width,
            "num_frames": args.num_frames,
            "seed": args.seed,
        },
        "env": {
            "CUBLAS_LOGINFO_DBG": os.environ.get("CUBLAS_LOGINFO_DBG"),
            "CUBLAS_LOGDEST_DBG": os.environ.get("CUBLAS_LOGDEST_DBG"),
            "TORCH_CUDA_ARCH_LIST": os.environ.get("TORCH_CUDA_ARCH_LIST"),
            "CUDA_MODULE_LOADING": os.environ.get("CUDA_MODULE_LOADING"),
            "CUBLASLT_SPLIT_K_THRESHOLD": os.environ.get("CUBLASLT_SPLIT_K_THRESHOLD"),
        },
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "per_run_wall_s": [round(w, 2) for w in per_run_wall],
        "peak_vram_gib": round(peak_vram / (1024**3), 2),
        "kernels": kernel_snapshot,
    }
    baseline_out_path = Path(args.baseline_out) if args.baseline_out else (out / "baseline.json")
    baseline_out_path.write_text(json.dumps(snapshot_payload, indent=2))
    log.info("Wrote kernel snapshot to %s (%d kernels)", baseline_out_path, len(kernel_snapshot))

    if kernel_snapshot:
        top = kernel_snapshot[0]
        log.info(
            "Top warm-run kernel: %s (%d calls, %.1f ms total)",
            top["name"],
            top["count"],
            top["us_total"] / 1000.0,
        )

    summary = {
        "config": snapshot_payload["config"],
        "us_label": args.us_label,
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
        "kernel_snapshot_path": str(baseline_out_path),
    }
    (out / "meta.json").write_text(json.dumps(summary, indent=2))

    log.info("Peak VRAM: %.2f GiB", summary["peak_vram_gib"])
    for k, v_ms in sorted(summary["phase_gpu_ms"].items()):
        log.info("  %s: %.1f ms GPU (wall %.1f ms)", k, v_ms, cpu_wall.get(k, 0.0))
    log.info("Wrote %s", out)

    gate_exit_code = 0
    if args.gate_check:
        gate_path = Path(args.gate_check)
        if not gate_path.exists():
            log.error("--gate-check baseline not found: %s", gate_path)
            sys.exit(2)
        verdict = run_gate_check(kernel_snapshot, gate_path)
        gate_out = out / f"gate_{args.us_label}.json"
        gate_out.write_text(json.dumps(verdict, indent=2))
        log.info("Gate check vs %s -> %s", gate_path, verdict["verdict"])
        log.info("  top-kernel drop: %s", verdict["top_kernel_drop_gate"])
        log.info("  nvjet_sm121   : %s", verdict["nvjet_sm121_gate"])
        log.info("  regression    : %s", verdict["regression_guard"])
        log.info("Wrote %s", gate_out)
        gate_exit_code = 0 if verdict["verdict"] == "PASS" else 1

    sys.exit(gate_exit_code)


if __name__ == "__main__":
    main()
