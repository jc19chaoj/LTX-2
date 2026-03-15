"""
HTTP API server for the LTX-2 distilled video generation pipeline.

Pre-loads all models at startup (once), then serves generation requests via
a FastAPI endpoint, eliminating repeated model-loading overhead.

Usage:
    python -m ltx_pipelines.server \
        --distilled-checkpoint-path /models/LTX-2.3/ltx-2.3-22b-distilled.safetensors \
        --spatial-upsampler-path /models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors \
        --gemma-root /models/gemma-3-12b-it-qat-q4_0-unquantized \
        --port 8000
"""

import argparse
import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.utils.args import (
    ImageConditioningInput,
    LoraAction,
    QuantizationAction,
    resolve_path,
)
from ltx_pipelines.utils.constants import DEFAULT_IMAGE_CRF, detect_params
from ltx_pipelines.utils.media_io import encode_video

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic request / response models
# ---------------------------------------------------------------------------


class ImageInput(BaseModel):
    path: str
    frame_idx: int
    strength: float
    crf: int = DEFAULT_IMAGE_CRF


class GenerateRequest(BaseModel):
    prompt: str
    seed: int = 10
    height: int = 1024
    width: int = 1536
    num_frames: int = 121
    frame_rate: float = 24.0
    images: list[ImageInput] = Field(default_factory=list)
    enhance_prompt: bool = False
    output_path: str | None = None


class HealthResponse(BaseModel):
    status: str


# ---------------------------------------------------------------------------
# Model caching
# ---------------------------------------------------------------------------


def cache_model_ledger(ledger: object) -> None:
    """Pre-build every sub-model and monkey-patch *ledger* to return cached instances.

    After this call, methods like ``ledger.transformer()`` return the same
    pre-built object every time instead of constructing a new one from disk.
    """
    logger.info("Pre-building transformer (this is the slow part)...")
    _transformer = ledger.transformer()
    logger.info("Pre-building video encoder...")
    _video_encoder = ledger.video_encoder()
    logger.info("Pre-building video decoder...")
    _video_decoder = ledger.video_decoder()
    logger.info("Pre-building audio decoder...")
    _audio_decoder = ledger.audio_decoder()
    logger.info("Pre-building vocoder...")
    _vocoder = ledger.vocoder()
    logger.info("Pre-building spatial upsampler...")
    _spatial_upsampler = ledger.spatial_upsampler()
    logger.info("Pre-building text encoder...")
    _text_encoder = ledger.text_encoder()
    logger.info("Pre-building embeddings processor...")
    _embeddings_processor = ledger.gemma_embeddings_processor()

    ledger.transformer = lambda: _transformer
    ledger.video_encoder = lambda: _video_encoder
    ledger.video_decoder = lambda: _video_decoder
    ledger.audio_decoder = lambda: _audio_decoder
    ledger.vocoder = lambda: _vocoder
    ledger.spatial_upsampler = lambda: _spatial_upsampler
    ledger.text_encoder = lambda: _text_encoder
    ledger.gemma_embeddings_processor = lambda: _embeddings_processor

    logger.info("All models cached in GPU memory.")


# ---------------------------------------------------------------------------
# CLI argument parsing (server-specific)
# ---------------------------------------------------------------------------


def build_server_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LTX-2 Distilled Pipeline HTTP Server",
    )

    parser.add_argument(
        "--distilled-checkpoint-path",
        type=resolve_path,
        required=True,
        help="Path to LTX-2 distilled model checkpoint (.safetensors file).",
    )
    parser.add_argument(
        "--spatial-upsampler-path",
        type=resolve_path,
        required=True,
        help="Path to the spatial upsampler model.",
    )
    parser.add_argument(
        "--gemma-root",
        type=resolve_path,
        required=True,
        help="Root directory of Gemma text encoder model files.",
    )
    parser.add_argument(
        "--lora",
        dest="lora",
        action=LoraAction,
        nargs="+",
        metavar=("PATH", "STRENGTH"),
        default=[],
        help="LoRA model path and optional strength (repeatable).",
    )
    parser.add_argument(
        "--quantization",
        dest="quantization",
        action=QuantizationAction,
        nargs="+",
        metavar=("POLICY", "AMAX_PATH"),
        default=None,
        help="Quantization policy: fp8-cast or fp8-scaled-mm.",
    )

    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/ltx-outputs",
        help="Directory for generated video files (default: /tmp/ltx-outputs).",
    )
    return parser


# ---------------------------------------------------------------------------
# Global state shared across requests
# ---------------------------------------------------------------------------

_pipeline: DistilledPipeline | None = None
_gpu_lock: asyncio.Lock = asyncio.Lock()
_output_dir: Path = Path("/tmp/ltx-outputs")


def _init_pipeline(args: argparse.Namespace) -> None:
    """Create the pipeline and pre-load all models (called once at startup)."""
    global _pipeline, _output_dir

    _output_dir = Path(args.output_dir)
    _output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Detecting checkpoint params from %s ...", args.distilled_checkpoint_path)
    detect_params(args.distilled_checkpoint_path)

    logger.info("Creating DistilledPipeline ...")
    _pipeline = DistilledPipeline(
        distilled_checkpoint_path=args.distilled_checkpoint_path,
        spatial_upsampler_path=args.spatial_upsampler_path,
        gemma_root=args.gemma_root,
        loras=tuple(args.lora) if args.lora else (),
        quantization=args.quantization,
    )

    logger.info("Pre-loading all models into GPU memory (this may take a while) ...")
    with torch.inference_mode():
        cache_model_ledger(_pipeline.model_ledger)

    logger.info("Server ready — all models loaded.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    args = build_server_arg_parser().parse_args()
    _init_pipeline(args)
    yield


app = FastAPI(title="LTX-2 Distilled Video Generation API", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ready" if _pipeline is not None else "loading")


@app.post("/generate")
async def generate(request: GenerateRequest):
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not ready yet — models still loading.")

    async with _gpu_lock:
        images = [
            ImageConditioningInput(
                path=resolve_path(img.path),
                frame_idx=img.frame_idx,
                strength=img.strength,
                crf=img.crf,
            )
            for img in request.images
        ]

        if request.output_path:
            out_path = request.output_path
        else:
            out_path = str(_output_dir / f"{uuid.uuid4()}.mp4")

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

        tiling_config = TilingConfig.default()
        video_chunks_number = get_video_chunks_number(request.num_frames, tiling_config)

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            _run_inference,
            request,
            images,
            out_path,
            tiling_config,
            video_chunks_number,
        )

        return FileResponse(
            out_path,
            media_type="video/mp4",
            filename=Path(out_path).name,
        )


@torch.inference_mode()
def _run_inference(
    request: GenerateRequest,
    images: list[ImageConditioningInput],
    out_path: str,
    tiling_config: TilingConfig,
    video_chunks_number: int,
) -> None:
    video, audio = _pipeline(
        prompt=request.prompt,
        seed=request.seed,
        height=request.height,
        width=request.width,
        num_frames=request.num_frames,
        frame_rate=request.frame_rate,
        images=images,
        tiling_config=tiling_config,
        enhance_prompt=request.enhance_prompt,
    )

    encode_video(
        video=video,
        fps=request.frame_rate,
        audio=audio,
        output_path=out_path,
        video_chunks_number=video_chunks_number,
    )

    logger.info("Video saved to %s", out_path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_server_arg_parser().parse_args()
    uvicorn.run(
        "ltx_pipelines.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
