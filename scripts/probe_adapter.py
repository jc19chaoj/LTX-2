"""Call DistilledPipelineAdapter directly to isolate service overhead from pipeline cost."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from ltx_pipelines.service.models import JobRequest
from ltx_pipelines.service.pipeline_adapter import DistilledPipelineAdapter


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    log = logging.getLogger("probe")

    t0 = time.perf_counter()
    adapter = DistilledPipelineAdapter(
        distilled_checkpoint_path="/models/LTX-2.3/ltx-2.3-22b-distilled.safetensors",
        spatial_upsampler_path="/models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors",
        gemma_root="/models/gemma-3-12b-it-qat-q4_0-unquantized",
        persist_tier="safe",
        tune_blas=True,
        torch_compile=False,
    )
    log.info(f"adapter built in {time.perf_counter()-t0:.1f}s")

    req = JobRequest(
        prompt="a cat walking across a sunlit kitchen, soft morning light, photorealistic",
        height=384,
        width=512,
        num_frames=121,
        frame_rate=24,
        seed=42,
        enhance_prompt=False,
    )
    out = Path("/outputs/probe_adapter.mp4")
    t_gen = time.perf_counter()
    timings = adapter.generate(req, out)
    log.info(f"generated in {time.perf_counter()-t_gen:.1f}s timings={timings}")
    log.info(f"output={out} size={out.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
