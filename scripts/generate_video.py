"""Simple end-to-end DistilledPipeline video generator that writes an mp4 to disk.

Usage:
  python scripts/generate_video.py \\
    --prompt "a cat walking across a sunlit kitchen" \\
    --height 768 --width 512 --num-frames 121 \\
    --out .omc/artifacts/videos/cat_5s.mp4
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import torch

from ltx_core.model.video_vae import TilingConfig
from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.utils.blocks import PersistTier
from ltx_pipelines.utils.media_io import encode_video


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--distilled-checkpoint-path",
        default=os.environ.get("LTX_DISTILLED_CKPT", "/models/LTX-2.3/ltx-2.3-22b-distilled.safetensors"),
    )
    p.add_argument(
        "--spatial-upsampler-path",
        default=os.environ.get("LTX_UPSAMPLER", "/models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors"),
    )
    p.add_argument(
        "--gemma-root",
        default=os.environ.get("LTX_GEMMA", "/models/gemma-3-12b-it-qat-q4_0-unquantized"),
    )
    p.add_argument("--prompt", required=True)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--num-frames", type=int, default=121, help="must satisfy frames%%8==1")
    p.add_argument("--frame-rate", type=float, default=24.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True, help="Output .mp4 path")
    p.add_argument("--persist-tier", choices=("none", "transformer", "safe", "all"), default="safe")
    p.add_argument("--tune-blas", action="store_true", default=True)
    p.add_argument("--compile", action="store_true", default=False)
    return p.parse_args()


def main() -> int:
    logging.basicConfig(
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    log = logging.getLogger("generate_video")
    args = parse_args()

    if args.num_frames % 8 != 1:
        raise SystemExit(f"--num-frames must satisfy frames%%8==1 (got {args.num_frames})")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with torch.inference_mode(), DistilledPipeline(
        distilled_checkpoint_path=args.distilled_checkpoint_path,
        spatial_upsampler_path=args.spatial_upsampler_path,
        gemma_root=args.gemma_root,
        loras=[],
        quantization=None,
        torch_compile=args.compile,
        persist_tier=PersistTier[args.persist_tier.upper()],
        tune_blas=args.tune_blas,
        tune_blas_bf16_reorder=False,
    ) as pipeline:
        log.info(f"Built pipeline in {time.perf_counter()-t0:.1f}s; calling with {args.num_frames} frames")

        t_call = time.perf_counter()
        video_iter, audio = pipeline(
            prompt=args.prompt,
            seed=args.seed,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            frame_rate=args.frame_rate,
            images=[],
            tiling_config=TilingConfig.default(),
            enhance_prompt=False,
            streaming_prefetch_count=None,
        )

        t_enc = time.perf_counter()
        if hasattr(video_iter, "__enter__"):
            with video_iter as chunks:
                encode_video(chunks, fps=int(args.frame_rate), audio=audio,
                             output_path=str(out_path), video_chunks_number=1)
        else:
            encode_video(video_iter, fps=int(args.frame_rate), audio=audio,
                         output_path=str(out_path), video_chunks_number=1)

    t_end = time.perf_counter()
    mb = out_path.stat().st_size / (1024 * 1024)
    log.info(
        f"Wrote {out_path} ({mb:.1f} MiB) | pipeline_call={t_enc-t_call:.1f}s "
        f"encode={t_end-t_enc:.1f}s total_wall={t_end-t0:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
