"""Iter-4 FP8 quality-gate sweep (PR-4 / US-5 acceptance artifact).

Runs 5 prompts × 3 seeds × 2 resolutions = 30 samples per path (bf16 baseline, fp8 DiT).
Produces `iter4/lpips_sweep.json` with per-sample:
  - Spatial: LPIPS, SSIM, PSNR (per-frame averaged)
  - Temporal: tLPIPS (worst consecutive-frame delta), RAFT warp-error (per-frame avg)
  - Aggregated verdict vs gates (see plan §PR-4 Quality gate)

Gates (blocking, all must PASS):
  - per-sample ΔLPIPS < 0.015
  - worst-case ΔSSIM < 0.01
  - worst-case |ΔtLPIPS| < 0.005
  - per-sample warp-error delta < 5 % of bf16 baseline

Usage (GPU-bound; NOT runnable on CPU-only hosts):
  python scripts/lpips_sweep_iter4.py \\
    --distilled-checkpoint-path /models/LTX-2.3/ltx-2.3-22b-distilled.safetensors \\
    --spatial-upsampler-path /models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors \\
    --gemma-root /models/gemma-3-12b-it-qat-q4_0-unquantized \\
    --out .omc/artifacts/profile/iter4/lpips_sweep.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROMPTS = (
    "a cat playing piano in a candlelit jazz bar",
    "a fox walking through snowy pine forest at dawn",
    "a chef tossing pizza dough in an open kitchen",
    "ocean waves breaking against a rocky cliff",
    "neon-lit city street at night with rain",
)
SEEDS = (17, 42, 123)
RESOLUTIONS = ((768, 512), (1024, 704))

# Gates
LPIPS_DELTA_GATE = 0.015
SSIM_DELTA_GATE = 0.01
TLPIPS_DELTA_GATE = 0.005
WARP_DELTA_PCT_GATE = 5.0


@dataclass
class SampleResult:
    prompt: str
    seed: int
    height: int
    width: int
    lpips_bf16: float
    lpips_fp8: float
    lpips_delta: float
    ssim_bf16: float
    ssim_fp8: float
    ssim_delta: float
    psnr_bf16: float
    psnr_fp8: float
    tlpips_worst_bf16: float
    tlpips_worst_fp8: float
    tlpips_delta: float
    warp_error_bf16: float
    warp_error_fp8: float
    warp_error_delta_pct: float

    def verdict(self) -> str:
        fails = []
        if abs(self.lpips_delta) >= LPIPS_DELTA_GATE:
            fails.append(f"lpips_delta={self.lpips_delta:.4f}>={LPIPS_DELTA_GATE}")
        if abs(self.ssim_delta) >= SSIM_DELTA_GATE:
            fails.append(f"ssim_delta={self.ssim_delta:.4f}>={SSIM_DELTA_GATE}")
        if abs(self.tlpips_delta) >= TLPIPS_DELTA_GATE:
            fails.append(f"tlpips_delta={self.tlpips_delta:.4f}>={TLPIPS_DELTA_GATE}")
        if abs(self.warp_error_delta_pct) >= WARP_DELTA_PCT_GATE:
            fails.append(f"warp_delta_pct={self.warp_error_delta_pct:.2f}>={WARP_DELTA_PCT_GATE}")
        return "PASS" if not fails else "FAIL: " + "; ".join(fails)


def aggregate_verdict(samples: list[SampleResult]) -> dict[str, Any]:
    passes = sum(1 for s in samples if s.verdict() == "PASS")
    worst_lpips = max((abs(s.lpips_delta) for s in samples), default=0.0)
    worst_ssim = max((abs(s.ssim_delta) for s in samples), default=0.0)
    worst_tlpips = max((abs(s.tlpips_delta) for s in samples), default=0.0)
    worst_warp = max((abs(s.warp_error_delta_pct) for s in samples), default=0.0)
    all_pass = all(s.verdict() == "PASS" for s in samples)
    return {
        "total_samples": len(samples),
        "pass_count": passes,
        "fail_count": len(samples) - passes,
        "worst_lpips_delta": worst_lpips,
        "worst_ssim_delta": worst_ssim,
        "worst_tlpips_delta": worst_tlpips,
        "worst_warp_delta_pct": worst_warp,
        "overall_verdict": "PASS" if all_pass else "FAIL",
        "gates": {
            "lpips_delta": LPIPS_DELTA_GATE,
            "ssim_delta": SSIM_DELTA_GATE,
            "tlpips_delta": TLPIPS_DELTA_GATE,
            "warp_delta_pct": WARP_DELTA_PCT_GATE,
        },
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--distilled-checkpoint-path", required=True)
    p.add_argument("--spatial-upsampler-path", required=True)
    p.add_argument("--gemma-root", required=True)
    p.add_argument("--num-frames", type=int, default=25)
    p.add_argument("--frame-rate", type=float, default=24.0)
    p.add_argument("--out", required=True, help="Path for lpips_sweep.json output")
    p.add_argument("--dry-run", action="store_true", help="Skip model runs; emit empty schema")
    return p.parse_args()


def run_pair(
    *, prompt: str, seed: int, height: int, width: int, num_frames: int, frame_rate: float,
    distilled_ckpt: str, upsampler: str, gemma: str,
) -> SampleResult:
    """Run bf16 + fp8 DiT pipelines at matched config and compute metrics.

    This function is a stub pending the `--fp8-dit` path in DistilledPipeline (US-5).
    Until FP8 path lands, call this with `dry_run=True` from the harness.
    """
    raise NotImplementedError(
        "run_pair requires DistilledPipeline `fp8_weight_only=True` support (US-5). "
        "Blocked on torchao Float8WeightOnlyConfig wiring; scaffold ready."
    )


def main() -> int:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        payload = {
            "schema_version": 1,
            "dry_run": True,
            "prompts": PROMPTS,
            "seeds": SEEDS,
            "resolutions": RESOLUTIONS,
            "total_sample_count": len(PROMPTS) * len(SEEDS) * len(RESOLUTIONS),
            "samples": [],
            "aggregate": aggregate_verdict([]),
        }
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"[lpips_sweep] dry-run schema written to {out_path}", flush=True)
        return 0

    samples: list[SampleResult] = []
    for prompt in PROMPTS:
        for seed in SEEDS:
            for h, w in RESOLUTIONS:
                samples.append(
                    run_pair(
                        prompt=prompt, seed=seed, height=h, width=w,
                        num_frames=args.num_frames, frame_rate=args.frame_rate,
                        distilled_ckpt=args.distilled_checkpoint_path,
                        upsampler=args.spatial_upsampler_path,
                        gemma=args.gemma_root,
                    )
                )

    payload = {
        "schema_version": 1,
        "dry_run": False,
        "samples": [asdict(s) | {"verdict": s.verdict()} for s in samples],
        "aggregate": aggregate_verdict(samples),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[lpips_sweep] {payload['aggregate']['overall_verdict']} — wrote {out_path}", flush=True)
    return 0 if payload["aggregate"]["overall_verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
