# ruff: noqa: T201, PTH111
"""One-off integration validation for PR-2 + PR-3.

Runs DistilledPipeline twice (persist on/off, both with --tune-blas) at a
small resolution and prints a SHA-256 hash of the first decoded video chunk.
Equal hashes => persistence is numerically transparent (P0 acceptance).
Also exercises the cuBLAS log path so cublas.log gets populated.

This script is intentionally NOT under packages/ — it's a one-shot harness
used to close US-2/US-3 integration acceptance. Not shipped.
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import torch

from ltx_core.model.video_vae import TilingConfig
from ltx_pipelines.distilled import DistilledPipeline


def _hash_first_chunk(video_iter: Iterator[torch.Tensor]) -> tuple[str, tuple[int, ...]]:
    first = next(iter(video_iter))
    cpu = first.detach().to(torch.float32).cpu().contiguous()
    h = hashlib.sha256(cpu.numpy().tobytes()).hexdigest()
    return h, tuple(cpu.shape)


def _run(persist: bool) -> tuple[str, tuple[int, ...]]:
    pipeline = DistilledPipeline(
        distilled_checkpoint_path=os.path.expanduser("~/models/LTX-2.3/ltx-2.3-22b-distilled.safetensors"),
        spatial_upsampler_path=os.path.expanduser("~/models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors"),
        gemma_root=os.path.expanduser("~/models/gemma-3-12b-it-qat-q4_0-unquantized"),
        loras=[],
        torch_compile=False,
        persist_between_stages=persist,
        tune_blas=True,
        tune_blas_bf16_reorder=False,
    )
    video, _audio = pipeline(
        prompt="a cat playing piano",
        seed=42,
        height=320,
        width=320,
        num_frames=9,
        frame_rate=24.0,
        images=[],
        tiling_config=TilingConfig.default(),
    )
    h, shape = _hash_first_chunk(video)
    if persist:
        pipeline.stage.close()
    return h, shape


@torch.inference_mode()
def main() -> int:
    Path("/tmp/parity_report").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_LOGINFO_DBG", "1")
    os.environ.setdefault("CUBLAS_LOGDEST_DBG", "/tmp/parity_report/cublas.log")

    print("=== Run 1: persist_between_stages=False ===", flush=True)
    h1, s1 = _run(persist=False)
    print(f"hash1={h1} shape={s1}", flush=True)

    torch.cuda.empty_cache()

    print("=== Run 2: persist_between_stages=True ===", flush=True)
    h2, s2 = _run(persist=True)
    print(f"hash2={h2} shape={s2}", flush=True)

    match = h1 == h2 and s1 == s2
    print(f"=== PARITY: {'PASS' if match else 'FAIL'} ===", flush=True)

    log = Path("/tmp/parity_report/cublas.log")
    if log.exists():
        print(f"cublas.log size = {log.stat().st_size} bytes", flush=True)
    else:
        print("cublas.log NOT found (env vars must be exported before python starts)", flush=True)

    return 0 if match else 1


if __name__ == "__main__":
    sys.exit(main())
