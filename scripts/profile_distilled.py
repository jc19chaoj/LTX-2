"""Profile the DistilledPipeline Transformer denoising passes.

Runs DistilledPipeline with torch.profiler enabled. Records CPU+CUDA activities
around the pipeline call, with record_function markers that identify each phase
(prompt_encode / stage1 / upsample / stage2 / video_decode / audio_decode).

Outputs:
  <out_dir>/trace.json.gz         -- Chrome trace
  <out_dir>/key_averages_cuda.txt -- torch.profiler kernel table (sort=cuda_time_total)
  <out_dir>/key_averages_cpu.txt  -- aten op table (sort=cpu_time_total)
  <out_dir>/events_summary.json   -- aggregated kernel stats {phase: [{name,count,cuda_us_total,avg_us,pct}]}
  <out_dir>/meta.json             -- config used

Intended for small representative config: --height 768 --width 512 --num-frames 25.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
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
log = logging.getLogger("profile")

PHASES = ("prompt_encode", "image_cond_s1", "stage1", "upsample", "image_cond_s2", "stage2", "video_decode", "audio_decode")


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
    p.add_argument("--out-dir", default="/work/.omc/artifacts/profile")
    p.add_argument("--record-shapes", action="store_true", default=True)
    p.add_argument("--with-stack", action="store_true", default=False, help="Expensive: capture Python stacks")
    return p.parse_args()


class _PhaseWrapper:
    """Callable that wraps another callable inside a record_function window.

    Wraps the *instance* so that `pipeline.stage(...)` dispatches through us.
    Note: Python looks up dunder methods like __call__ on the type, not instance,
    so we replace the attribute on the pipeline object itself (not on __call__).
    """

    def __init__(self, inner: Any, tag_fn: Any) -> None:
        self._inner = inner
        self._tag_fn = tag_fn

    def __call__(self, *a: Any, **kw: Any) -> Any:
        tag = self._tag_fn()
        with record_function(tag):
            return self._inner(*a, **kw)


def patch_pipeline_with_markers(pipeline: DistilledPipeline) -> None:
    stage_counter = {"n": 0}
    img_counter = {"n": 0}

    def next_stage_tag() -> str:
        stage_counter["n"] += 1
        return f"phase:stage{stage_counter['n']}"

    def next_img_tag() -> str:
        img_counter["n"] += 1
        return f"phase:image_cond_s{img_counter['n']}"

    # Replace each subcomponent instance with a callable wrapper. Works because
    # DistilledPipeline only ever calls them as `self.prompt_encoder(...)`, not
    # via attribute access to specific methods.
    pipeline.prompt_encoder = _PhaseWrapper(pipeline.prompt_encoder, lambda: "phase:prompt_encode")  # type: ignore[assignment]
    pipeline.image_conditioner = _PhaseWrapper(pipeline.image_conditioner, next_img_tag)  # type: ignore[assignment]
    pipeline.stage = _PhaseWrapper(pipeline.stage, next_stage_tag)  # type: ignore[assignment]
    pipeline.upsampler = _PhaseWrapper(pipeline.upsampler, lambda: "phase:upsample")  # type: ignore[assignment]

    orig_vdec = pipeline.video_decoder

    class _VideoDecWrapper:
        def __call__(self, *a: Any, **kw: Any) -> Any:
            with record_function("phase:video_decode"):
                it = orig_vdec(*a, **kw)
                chunks = list(it)
            return iter(chunks)

    pipeline.video_decoder = _VideoDecWrapper()  # type: ignore[assignment]
    pipeline.audio_decoder = _PhaseWrapper(pipeline.audio_decoder, lambda: "phase:audio_decode")  # type: ignore[assignment]


def classify_kernel(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("gemm", "cutlass", "cublas", "ampere_", "hopper_", "sm80_", "sm90_", "wgmma", "matmul")):
        return "GEMM"
    if any(k in n for k in ("flash", "attn", "attention", "sdp", "mha")):
        return "attention"
    if any(k in n for k in ("softmax", "reduce", "sum", "mean", "norm", "layernorm", "rmsnorm")):
        return "reduction/norm"
    if any(k in n for k in ("elementwise", "vectorized_elementwise", "functor", "cunn", "binary", "unary", "cast", "convert", "copy", "add", "mul", "gelu", "silu")):
        return "elementwise"
    if any(k in n for k in ("memcpy", "memset", "indexselect", "gather", "scatter", "slice", "cat")):
        return "memory"
    if any(k in n for k in ("conv", "cudnn")):
        return "conv"
    return "other"


def aggregate_events_by_phase(trace_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Parse a chrome trace json and group GPU (kernel) events by enclosing phase:* record_function window."""
    log.info("Parsing chrome trace %s ...", trace_path)
    with gzip.open(trace_path, "rt") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])

    phase_windows: list[tuple[str, float, float]] = []
    for e in events:
        if e.get("ph") == "X" and isinstance(e.get("name"), str) and e["name"].startswith("phase:"):
            ts = float(e["ts"])
            dur = float(e.get("dur", 0))
            phase_windows.append((e["name"].split(":", 1)[1], ts, ts + dur))
    phase_windows.sort(key=lambda w: w[1])

    def find_phase(ts: float) -> str:
        for name, t0, t1 in phase_windows:
            if t0 <= ts <= t1:
                return name
        return "other"

    per_phase: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(lambda: {"count": 0, "us": 0.0}))
    # GPU/kernel events: category "kernel" or cat containing "gpu"
    for e in events:
        cat = str(e.get("cat", "")).lower()
        if "kernel" not in cat and "gpu_memcpy" not in cat and "gpu_memset" not in cat:
            continue
        name = str(e.get("name", "?"))
        ts = float(e.get("ts", 0))
        dur = float(e.get("dur", 0))
        phase = find_phase(ts)
        slot = per_phase[phase][name]
        slot["count"] += 1
        slot["us"] += dur

    out: dict[str, list[dict[str, Any]]] = {}
    for phase, kernels in per_phase.items():
        total_us = sum(v["us"] for v in kernels.values())
        rows = [
            {
                "name": name,
                "type": classify_kernel(name),
                "count": v["count"],
                "us_total": round(v["us"], 2),
                "us_avg": round(v["us"] / max(v["count"], 1), 3),
                "pct_of_phase": round(100.0 * v["us"] / total_us, 3) if total_us else 0.0,
            }
            for name, v in kernels.items()
        ]
        rows.sort(key=lambda r: r["us_total"], reverse=True)
        out[phase] = rows
    return out


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    log.info("Building DistilledPipeline (loading weights) ...")
    t0 = time.time()
    pipeline = DistilledPipeline(
        distilled_checkpoint_path=args.distilled_checkpoint_path,
        spatial_upsampler_path=args.spatial_upsampler_path,
        gemma_root=args.gemma_root,
        loras=[],
        quantization=None,
        torch_compile=False,
    )
    log.info("Pipeline ready in %.1fs", time.time() - t0)

    patch_pipeline_with_markers(pipeline)

    tiling_config = TilingConfig.default()
    video_chunks_number = get_video_chunks_number(args.num_frames, tiling_config)
    log.info("video_chunks_number=%d", video_chunks_number)

    log.info("Starting profiler run (h=%d w=%d frames=%d) ...", args.height, args.width, args.num_frames)
    torch.cuda.synchronize()

    with torch.inference_mode(), profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=args.record_shapes,
        with_stack=args.with_stack,
        profile_memory=False,
    ) as prof:
        with record_function("phase:pipeline_total"):
            video_iter, audio = pipeline(
                prompt=args.prompt,
                seed=args.seed,
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                frame_rate=args.frame_rate,
                images=[],
                tiling_config=tiling_config,
                enhance_prompt=False,
                streaming_prefetch_count=None,
            )
            # Consume the iterator so all kernels fall inside the profile window.
            for _ in video_iter:
                pass
        torch.cuda.synchronize()

    log.info("Profile complete. Exporting outputs ...")

    # Chrome trace
    trace_path = out / "trace.json"
    prof.export_chrome_trace(str(trace_path))
    with open(trace_path, "rb") as fi, gzip.open(str(trace_path) + ".gz", "wb", compresslevel=5) as fo:
        shutil.copyfileobj(fi, fo)
    trace_path.unlink()
    trace_gz = out / "trace.json.gz"

    # key_averages tables
    ka = prof.key_averages()
    (out / "key_averages_cuda.txt").write_text(ka.table(sort_by="cuda_time_total", row_limit=80))
    (out / "key_averages_cpu.txt").write_text(ka.table(sort_by="cpu_time_total", row_limit=40))

    # Phase-aware kernel aggregation
    per_phase = aggregate_events_by_phase(trace_gz)
    (out / "events_summary.json").write_text(json.dumps(per_phase, indent=2))

    # Totals row
    summary = {}
    for phase, rows in per_phase.items():
        summary[phase] = {
            "total_us": round(sum(r["us_total"] for r in rows), 1),
            "kernel_count": len(rows),
        }

    meta = {
        "config": {
            "height": args.height,
            "width": args.width,
            "num_frames": args.num_frames,
            "frame_rate": args.frame_rate,
            "seed": args.seed,
            "prompt": args.prompt,
        },
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "stage_1_steps": len(DISTILLED_SIGMAS) - 1,
        "stage_2_steps": len(STAGE_2_DISTILLED_SIGMAS) - 1,
        "phase_totals": summary,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    log.info("Written: %s", out)
    for k, v in summary.items():
        log.info("  %s: %.1f ms across %d unique kernels", k, v["total_us"] / 1000.0, v["kernel_count"])


if __name__ == "__main__":
    main()
