"""Iter-4 bit-exact parity helper (PR-2 contract).

Runs DistilledPipeline(persist_tier=safe) once at a small fixed config, SHA-256s
the first decoded video chunk, and either:
  - stores the hash to ``--save <path>`` (reference mode, default), OR
  - compares against ``--expect <path>`` (verification mode); exits 1 on mismatch.

Acceptance target: every non-quant US in the iter-4 cascade must preserve
sha256 parity vs ``iter2_reference.json`` (e.g. ``e7372d7b17e852d97f2079554bb2da598ca856334482c4717cbeb619b2a81a99``).

Usage (reference once, verify per-US):
  # reference (run against current baseline to pin the hash):
  python scripts/verify_latent_sha256.py --save .omc/artifacts/profile/iter4/reference_latent.json

  # per-US verification:
  python scripts/verify_latent_sha256.py --expect .omc/artifacts/profile/iter4/reference_latent.json --us-label US-1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

from ltx_core.model.video_vae import TilingConfig
from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.utils.blocks import PersistTier


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--distilled-checkpoint-path",
        default=os.environ.get(
            "LTX_DISTILLED_CKPT",
            "/models/LTX-2.3/ltx-2.3-22b-distilled.safetensors",
        ),
    )
    p.add_argument(
        "--spatial-upsampler-path",
        default=os.environ.get(
            "LTX_UPSAMPLER",
            "/models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors",
        ),
    )
    p.add_argument(
        "--gemma-root",
        default=os.environ.get("LTX_GEMMA", "/models/gemma-3-12b-it-qat-q4_0-unquantized"),
    )
    p.add_argument("--prompt", default="a cat playing piano")
    p.add_argument("--height", type=int, default=320)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--num-frames", type=int, default=9)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--us-label", default="reference")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--save", help="Write reference JSON to this path")
    grp.add_argument("--expect", help="Compare against reference JSON at this path")
    return p.parse_args()


def compute_hash(args: argparse.Namespace) -> tuple[str, tuple[int, ...]]:
    with torch.inference_mode(), DistilledPipeline(
        distilled_checkpoint_path=args.distilled_checkpoint_path,
        spatial_upsampler_path=args.spatial_upsampler_path,
        gemma_root=args.gemma_root,
        loras=[],
        quantization=None,
        torch_compile=False,
        persist_tier=PersistTier.SAFE,
        tune_blas=True,
        tune_blas_bf16_reorder=False,
    ) as pipeline:
        video_iter, _audio = pipeline(
            prompt=args.prompt,
            seed=args.seed,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            frame_rate=24.0,
            images=[],
            tiling_config=TilingConfig.default(),
            enhance_prompt=False,
            streaming_prefetch_count=None,
        )
        if hasattr(video_iter, "__enter__"):
            with video_iter as chunks:
                first = next(iter(chunks))
        else:
            first = next(iter(video_iter))
        cpu = first.detach().to(torch.float32).cpu().contiguous()
        return hashlib.sha256(cpu.numpy().tobytes()).hexdigest(), tuple(cpu.shape)


def main() -> int:
    args = parse_args()
    h, shape = compute_hash(args)
    payload = {
        "us_label": args.us_label,
        "prompt": args.prompt,
        "seed": args.seed,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "shape": list(shape),
        "sha256": h,
    }
    print(f"[verify_latent] us_label={args.us_label} sha256={h} shape={shape}", flush=True)

    if args.save:
        Path(args.save).write_text(json.dumps(payload, indent=2))
        print(f"[verify_latent] wrote reference to {args.save}", flush=True)
        return 0

    ref = json.loads(Path(args.expect).read_text())
    if ref["sha256"] != h or tuple(ref["shape"]) != shape:
        print(
            f"[verify_latent] FAIL: expected sha256={ref['sha256']} shape={ref['shape']} "
            f"got sha256={h} shape={shape}",
            flush=True,
        )
        return 1
    print(f"[verify_latent] PASS: sha256 parity preserved for us_label={args.us_label}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
