# LTX-2 -- AI Audio-Video Generation

## Project Vision

LTX-2 is Lightricks' DiT-based audio-video foundation model -- the first to unify synchronized audio and video generation, high fidelity, multiple performance modes, and production-ready outputs in a single model. It supports text-to-video, image-to-video, audio-to-video, video-to-video, keyframe interpolation, and region retake workflows.

## Architecture Overview

LTX-2 is built around an **asymmetric dual-stream diffusion transformer** (19B for LTX-2, 22B for LTX-2.3) with 48 layers that jointly models video (14B params, 3D RoPE) and audio (5B params, 1D RoPE) through bidirectional cross-modal attention. Text conditioning comes from a frozen Gemma 3-12B backbone with learned multi-layer feature extraction and separate video/audio embedding connectors.

Key architectural components:
- **Transformer**: Dual-stream with self-attention, text cross-attention, audio-visual cross-attention, and FFN per block
- **Video VAE**: 32x spatial + 8x temporal compression (128 latent channels)
- **Audio VAE**: 4x temporal compression (8 latent channels, 16 mel bins)
- **Vocoder**: HiFi-GAN (LTX-2) or BigVGAN v2 with bandwidth extension (LTX-2.3), 16kHz mel to 24kHz waveform
- **Spatial Upscaler**: 1.5x or 2x latent upsampling for two-stage pipelines
- **Text Encoder**: Gemma 3-12B with separate video (4096-dim) and audio (2048-dim) context embeddings

Model versions:
- **LTX-2** (19B): Initial audio-video model
- **LTX-2.3** (22B): Improved text conditioning (prompt AdaLN, separate audio connectors), BigVGAN v2 vocoder

## Module Structure Diagram

```mermaid
graph TD
    A["LTX-2 Monorepo"] --> B["packages"];
    B --> C["ltx-core"];
    B --> D["ltx-pipelines"];
    B --> E["ltx-trainer"];

    C --> C1["model/ -- Transformer, VAEs, Vocoder, Upscaler"];
    C --> C2["components/ -- Schedulers, Guiders, Patchifiers, Noisers"];
    C --> C3["text_encoders/ -- Gemma 3 encoder"];
    C --> C4["loader/ -- Weight loading, LoRA fusion"];
    C --> C5["quantization/ -- FP8 backends"];
    C --> C6["conditioning/ -- Latent conditioning types"];

    D --> D1["Pipelines -- TI2Vid, Distilled, IC-LoRA, A2Vid, etc."];
    D --> D2["utils/ -- Denoisers, Media I/O, GPU model mgmt, CUDA tuning"];
    D --> D3["service/ -- FastAPI inference service"];

    E --> E1["Training -- Trainer, strategies, config"];
    E --> E2["Scripts -- train, process_dataset, inference, etc."];

    D -.->|depends on| C;
    E -.->|depends on| C;
    E -.->|depends on| D;

    click C "./packages/ltx-core/CLAUDE.md" "View ltx-core module docs"
    click D "./packages/ltx-pipelines/CLAUDE.md" "View ltx-pipelines module docs"
    click E "./packages/ltx-trainer/CLAUDE.md" "View ltx-trainer module docs"
```

## Module Index

| Package | Version | Description | Key Dependencies |
|---------|---------|-------------|------------------|
| [ltx-core](packages/ltx-core/) | 1.1.1 | Core model implementations (transformer, VAEs, vocoder, upscaler), diffusion components, text encoder, weight loader, quantization | torch~=2.7, transformers>=4.52, einops, safetensors, accelerate |
| [ltx-pipelines](packages/ltx-pipelines/) | 1.1.1 | High-level inference pipelines (8 pipeline types) and FastAPI service for text/image/audio-to-video generation | ltx-core, av, tqdm, pillow, fastapi, uvicorn |
| [ltx-trainer](packages/ltx-trainer/) | 1.1.1 | Training toolkit for LoRA, full fine-tuning, IC-LoRA, and audio-video training | ltx-core, accelerate, peft, wandb, pydantic, bitsandbytes |

## Running and Development

### Prerequisites

- Python >= 3.10 (project targets 3.11+ per ruff config)
- Linux (required for triton)
- CUDA GPU with 24GB+ VRAM (80GB+ for full fine-tuning)
- `uv` package manager

### Setup

```bash
git clone https://github.com/Lightricks/LTX-2.git
cd LTX-2
uv sync --frozen
source .venv/bin/activate
```

### Required Models

Download from [HuggingFace Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3):
- Model checkpoint (`.safetensors`)
- Spatial upscaler
- Distilled LoRA (for two-stage pipelines)
- Gemma 3-12B text encoder

### Running Inference

```bash
# Use any pipeline from ltx-pipelines (see packages/ltx-pipelines/CLAUDE.md)
uv run python -c "from ltx_pipelines import TI2VidTwoStagesPipeline; ..."
```

### Running the FastAPI Service

```bash
# Local dev (requires model paths via env/config)
uv run uvicorn ltx_pipelines.service.app:app --host 0.0.0.0 --port 8080

# Docker (GB10 / 128 GB unified memory)
docker compose -f docker/service/docker-compose.yml up --build
```

### Running Training

```bash
cd packages/ltx-trainer
uv run python scripts/train.py configs/ltx2_av_lora.yaml

# Multi-GPU
uv run accelerate launch scripts/train.py configs/ltx2_av_lora.yaml
```

## Testing Strategy

```bash
# Run all tests from repo root
uv run pytest

# Package-specific
cd packages/ltx-trainer && uv run pytest
cd packages/ltx-pipelines && uv run pytest
```

Note: ltx-trainer continues to hold the bulk of deterministic unit tests. ltx-pipelines now ships 13 tests under `packages/ltx-pipelines/tests/` covering the FastAPI service, block persistence (`PersistTier`), iter4/iter5 perf gates, compile cache reuse, and LPIPS sweeps. ltx-core still has no dedicated test suite.

## Coding Standards

### Linting and Formatting

- **Linter**: ruff (configured in root `pyproject.toml`)
- **Line length**: 120 characters
- **Target version**: py311

```bash
# Lint
uv run ruff check .

# Format
uv run ruff format .
```

### Key Ruff Rules

Enabled: pycodestyle (E/W), pyflakes (F), isort (I), pep8-naming (N), flake8-annotations (ANN), flake8-bugbear (B), flake8-comprehensions (C4), flake8-print (T20), flake8-pytest (PT), flake8-simplify (SIM), pylint (PL), ruff (RUF), and more.

### Conventions

- **Type hints**: Always use type hints for function arguments and return values. Use modern syntax (`list[str]`, `str | Path`).
- **Paths**: Use `pathlib.Path` for file operations.
- **Inference**: Use `@torch.inference_mode()` (not `@torch.no_grad()`).
- **Immutable dataclasses**: Core types (`Modality`, `LatentState`, etc.) are frozen dataclasses; use `dataclasses.replace()` to modify.
- **Protocols**: Components follow protocol-based design (`SchedulerProtocol`, `GuiderProtocol`, `DiffusionStepProtocol`, `Patchifier`, `ModelConfigurator`, `Noiser`, `HasPerChannelStatistics`).
- **isort first-party**: `ltx_core`, `ltx_pipelines`, `ltx_trainer`.
- **No print statements**: Use logger or `from ltx_trainer import logger`.
- **Max function args**: 10 (pylint).

## AI Usage Guidelines

- Model paths must be local paths to `.safetensors` files (URLs not supported).
- Text encoder path must point to a Gemma model directory.
- Video frames must satisfy `frames % 8 == 1` (valid: 1, 9, 17, 25, ...).
- Width and height must be divisible by 32 (FastAPI service enforces divisible by 64).
- Video latent channels: 128. Audio latent channels: 8.
- `Modality` is frozen; use `dataclasses.replace()` to update fields.
- `sigma` is per-batch; `timesteps` is per-token (`sigma * denoise_mask`).
- Version detection between LTX-2 and LTX-2.3 is fully automatic via checkpoint config.
- Two-stage pipelines build models on call and free them on exit by default; persistent caching is available via `PersistTier` (NONE / TRANSFORMER / SAFE / ALL).
- Upsampler path can use `PerChannelStatisticsOnly` to avoid loading the full ~11 GiB VAE conv weights when only channel statistics are required.

## Change Log (Changelog)

- **2026-04-19T20:28:29Z** -- Incremental update covering commits `d3b07f9`, `24ab34f`, `2ca8f42`, `c8b7d7a`. Refreshed module-level CLAUDE.md for ltx-core (PerChannelStatisticsOnly helper, HasPerChannelStatistics Protocol, Noiser/GaussianNoiser, VideoPixelShape, LoraPathStrengthAndSDOps), ltx-pipelines (FastAPI service subsystem under `service/`, PersistTier + `_ModelCacheSlot` block persistence, CUDA/BLAS P1a/P1b tuning, Docker deployment, 13 new tests, profiling scripts), and ltx-trainer (added navigation breadcrumb, module structure Mermaid diagram, sigma_tracker/training_state docs, extended ltx-core cross-reference). Updated root module structure diagram to include `service/` subgraph. Refreshed `.claude/index.json` scan-coverage metadata (36.3% of 168 Python files, no major gaps).
- **2026-04-14T22:11:05Z** -- Incremental update. Created module-level CLAUDE.md for ltx-core (comprehensive: transformer, VAEs, vocoder, components, text encoder, loader, quantization, conditioning). Verified existing ltx-pipelines and ltx-trainer CLAUDE.md files are up-to-date. Created .claude/index.json with scan coverage metadata.
- **2026-04-14T21:21:46Z** -- Initial CLAUDE.md creation. Scanned all 3 packages, documented architecture, module index, development commands, and coding standards.
