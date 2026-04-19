<!--
MAINTENANCE: When modifying any pipeline class in src/ltx_pipelines/,
update this document to reflect changes to:
- __init__ / __call__ signatures
- sigma handling or step counts
- denoiser types or guidance
- new or removed pipelines
- service/ FastAPI surface (routes, models, worker, adapter, settings)
- persist_tier policy and cached block lifecycle
- CUDA/BLAS tuning knobs (cuda_tuning.py)
Run: ls src/ltx_pipelines/*.py src/ltx_pipelines/service/*.py to check for new files.
-->

# ltx-pipelines

[Root Directory](../../CLAUDE.md) > [packages](../) > **ltx-pipelines**

Inference pipelines and FastAPI service for LTX-2 audio-video generation. Depends on `ltx-core` for model definitions, diffusion components, and loading. All pipelines live in `packages/ltx-pipelines/src/ltx_pipelines/`; the long-running HTTP service lives in `src/ltx_pipelines/service/`.

## Module Structure Diagram

```mermaid
graph TD
    A["ltx-pipelines"] --> B["Pipelines (root)"];
    A --> C["utils/"];
    A --> D["service/ -- FastAPI"];
    A --> E["scripts/ -- Profiling & gates"];
    A --> F["tests/"];

    B --> B1["ti2vid_one_stage, ti2vid_two_stages, _hq"];
    B --> B2["a2vid_two_stage, keyframe_interpolation"];
    B --> B3["distilled, ic_lora, retake"];

    C --> C1["blocks.py -- DiffusionStage, PromptEncoder, VideoUpsampler, Video/AudioDecoder, ImageConditioner, PersistTier, _ModelCacheSlot"];
    C --> C2["denoisers.py -- SimpleDenoiser, GuidedDenoiser, FactoryGuidedDenoiser"];
    C --> C3["cuda_tuning.py -- apply_p1a_blas_tuning, apply_p1b_bf16_reorder"];
    C --> C4["helpers, media_io, samplers, res2s, gpu_model, types, args, constants"];

    D --> D1["app.py -- create_app() + lifespan"];
    D --> D2["routes.py -- /v1/jobs, /healthz, /metrics"];
    D --> D3["worker.py -- GeneratorWorker, JobStore, PipelineAdapter protocol"];
    D --> D4["pipeline_adapter.py -- DistilledPipelineAdapter"];
    D --> D5["models.py -- JobRequest, JobState, JobStatus, HealthResponse, MetricsSnapshot"];
    D --> D6["config.py -- ServiceSettings (env-driven)"];

    E --> E1["profile_distilled.py, profile_distilled_iter5.py"];
    E --> E2["iter5_gate.py, spike_l2_upsampler_compile.py, bench_sdpa_backends.py"];
```

## Module Responsibilities

1. **Inference pipelines** (`src/ltx_pipelines/*.py`) -- 8 pipeline variants covering text/image/audio-to-video, keyframe interpolation, IC-LoRA video-to-video, retake, and distilled paths.
2. **Lifecycle blocks** (`utils/blocks.py`) -- reusable building blocks (`DiffusionStage`, `PromptEncoder`, `ImageConditioner`, `VideoUpsampler`, `VideoDecoder`, `AudioDecoder`) that each own a model's lifecycle (build/GPU/free) and now support optional **persistence across calls** via `PersistTier`.
3. **FastAPI service** (`src/ltx_pipelines/service/`) -- a single-worker HTTP wrapper around `DistilledPipeline` with job queue, status polling, and mp4 streaming. Deployed via `docker/service/`.
4. **Performance tuning** (`utils/cuda_tuning.py`) -- Blackwell/GB10 GEMM env tuning knobs (`apply_p1a_blas_tuning` bit-exact, `apply_p1b_bf16_reorder` opt-in bf16 reductions).
5. **Profiling scripts** (`scripts/`) -- iterative performance gates (`iter5_gate.py`, `profile_distilled_iter5.py`), SDPA backend benchmarks, torch.compile spikes.
6. **Tests** (`tests/`) -- CPU-only queue/service tests, block persistence parity, CUDA tuning gates, LPIPS sweep aggregate, GPU smoke tests.

## Pipeline selection

| Pipeline | File | Stages | Model | Sampler | Use case |
|----------|------|--------|-------|---------|----------|
| `TI2VidOneStagePipeline` | `ti2vid_one_stage.py` | 1 | Full | Euler | Simple text/image-to-video |
| `TI2VidTwoStagesPipeline` | `ti2vid_two_stages.py` | 2 | Full + distilled LoRA | Euler | Production quality |
| `TI2VidTwoStagesHQPipeline` | `ti2vid_two_stages_hq.py` | 2 | Full + distilled LoRA (both stages) | Res2s | Highest quality, fewer steps |
| `A2VidPipelineTwoStage` | `a2vid_two_stage.py` | 2 | Full + distilled LoRA | Euler | Audio-conditioned video |
| `KeyframeInterpolationPipeline` | `keyframe_interpolation.py` | 2 | Full + distilled LoRA | Euler | Keyframe interpolation |
| `DistilledPipeline` | `distilled.py` | 2 | Distilled only | Euler | Fastest inference; persist_tier-aware; used by the FastAPI service |
| `ICLoraPipeline` | `ic_lora.py` | 2 | Distilled only | Euler | Video-to-video with IC-LoRA control |
| `RetakePipeline` | `retake.py` | 1 | Full or distilled | Euler | Video region regeneration |

## Persistence (PersistTier)

`DistilledPipeline` now ships with a per-block persistence policy (`utils/blocks.py: PersistTier`). Each pipeline block (`DiffusionStage`, `PromptEncoder`, `ImageConditioner`, `VideoUpsampler`, `VideoDecoder`, `AudioDecoder`) accepts `persist_between_calls` and caches its built model on a `_ModelCacheSlot` keyed on `(checkpoint_path, dtype, device, ...)`. Cache key dimensions are chosen so shape is not a key (modules are shape-invariant).

| Tier | Cached blocks |
|------|---------------|
| `NONE` | Nothing. Rebuild every call (iter-0 baseline). |
| `TRANSFORMER` | Only `DiffusionStage` (default for `DistilledPipeline`). |
| `SAFE` | Transformer + Gemma (`PromptEncoder`) + `VideoUpsampler` + `VideoDecoder` + `AudioDecoder`. |
| `ALL` | All of `SAFE` plus `ImageConditioner`. |

- `DistilledPipeline` implements `__enter__` / `__exit__` / `close()` to release cached models in reverse bf16-footprint order (`stage → prompt_encoder → upsampler → video_decoder → audio_decoder → image_conditioner`).
- Persistence is **incompatible** with `streaming_prefetch_count` (streaming tears down the model on exit). Passing both raises `ValueError`.
- `VideoUpsampler.torch_compile=True` only engages when `persist_between_calls=True` (cold-compile cost amortizes only under persistence).

## Guidance

- **CFG**: Blends conditioned/unconditioned predictions. Defaults: `cfg_scale=3.0` (video), `7.0` (audio).
- **STG**: Perturbs self-attention in transformer blocks. Default `stg_scale=1.0`, `stg_blocks=[28]` (LTX-2.3) / `[29]` (LTX-2). HQ disables STG (`stg_scale=0.0`).
- **Modality guidance**: Cross-modal attention scaling (`modality_scale=3.0`).
- All guidance is stage 1 only. Stage 2 always uses `SimpleDenoiser`.

## Sigma schedules and step counts

- **Scheduler-based** (full model): `self._scheduler = LTX2Scheduler()` with `execute(steps=N)` (HQ also passes `latent=` for token-count-dependent shift). Defaults: 30 steps (LTX-2.3), 40 (LTX-2), 15 (HQ).
- **Distilled**: Fixed 8-step `DISTILLED_SIGMA_VALUES` (9 values). Stage 2 uses 3-step `STAGE_2_DISTILLED_SIGMA_VALUES` (4 values). No `num_inference_steps` param.
- **Retake**: `num_inference_steps=40` default; ignored when `distilled=True` (fixed 8-step).
- **Overrides**: All pipelines accept optional sigma tensors in `__call__`: `sigmas` (one-stage), `stage_1_sigmas` + `stage_2_sigmas` (two-stage).

## LoRA conventions

- No default LoRAs. `loras` param defaults to empty list/tuple. `DEFAULT_LORA_STRENGTH = 1.0`.
- Two-stage non-distilled pipelines require `distilled_lora` (applied to stage 2 only in TI2Vid/A2Vid/Keyframe).
- HQ is unique: applies distilled LoRA to **both** stages with separate `distilled_lora_strength_stage_1` / `_stage_2` params.

## Shared building blocks (`utils/blocks.py`)

- `DiffusionStage` -- owns transformer lifecycle; builds model on call, frees on exit via `gpu_model()` context manager (moves params to meta device to release GPU/CPU memory). Accepts optional `stepper` and `loop` overrides. Supports `persist_between_calls` (cache-key-aware), `torch_compile`, `quantization`, LoRA fusion.
- `PromptEncoder` -- Gemma text encoder + embeddings processor (video 4096-dim, audio 2048-dim). Supports `persist_between_calls` (both text encoder and embeddings processor cached on separate slots).
- `ImageConditioner` / `AudioConditioner` -- temporary encoder scope; builds encoder, passes to callable, frees. `ImageConditioner` supports `persist_between_calls`; `AudioConditioner` does not (stateless, cheap to rebuild).
- `VideoUpsampler` -- now uses the lightweight `PerChannelStatisticsOnly` helper from `ltx-core` (avoids ~11 GiB `VideoEncoder` conv-weight load) + `LatentUpsampler`. Optional `torch.compile(mode="max-autotune-no-cudagraphs", dynamic=False)` when `torch_compile=True` **AND** `persist_between_calls=True`.
- `VideoDecoder` -- returns a `_VideoChunkIterator` with dual Iterator+ContextManager protocol; releases decoder on iterator exhaustion, explicit `__exit__`, or abandonment.
- `AudioDecoder` -- VAE decoder + vocoder; separate cache slots for each.

### Memory management

- **Model lifecycle**: Blocks without persistence build their model on call and free it on exit. `gpu_model()` moves params to `"meta"` device on exit, immediately releasing storage. `_ModelCacheSlot` caches modules keyed on `(checkpoint_path, dtype, device, ...)` when persistence is enabled.
- **Host-pinned memory flush**: `_streaming_model` calls `torch._C._host_emptyCache()` on teardown so sequential streaming models (text encoder → transformer) don't exhaust host memory via the `CachingHostAllocator`.
- **Layer streaming**: When `streaming_prefetch_count` is set, `DiffusionStage` wraps the transformer in `LayerStreamingWrapper`. Layers live on pinned CPU memory; only `1 + prefetch_count` layers are on GPU at a time, with async H2D prefetch on a separate CUDA stream.
- **Batch splitting**: `BatchSplitAdapter` wraps the transformer and splits inputs exceeding `max_batch_size` into sequential chunks. If guidance needs B=4 but `max_batch_size=1`, it runs 4 sequential B=1 passes. Higher `max_batch_size` reduces layer-streaming PCIe transfers at the cost of peak memory.

## Denoisers (`utils/denoisers.py`)

- `SimpleDenoiser` -- single forward pass (B=1), no guidance. Used by distilled pipelines and all stage 2.
- `GuidedDenoiser` -- CFG/STG with static `MultiModalGuider` instances (HQ, A2Vid, Retake non-distilled).
- `FactoryGuidedDenoiser` -- per-step guider creation via factory (OneStageTI2Vid, TwoStagesTI2Vid, Keyframe).

Guided denoisers batch all guidance passes into a **single transformer call**: states are repeated along the batch dimension, contexts concatenated, and a `BatchedPerturbationConfig` controls which attention ops are skipped per sample. Pass count is dynamic: B=2 for CFG-only, up to B=4 with CFG+STG+modality isolation. Results are split back and blended by the guider.

## Per-pipeline unique features

- **HQ**: Res2s second-order sampler for **both** stages, latent-dependent sigma schedule, distilled LoRA on both stages with separate strengths.
- **A2Vid**: Audio frozen in both stages (`frozen=True, noise_scale=0.0`). Returns original audio (not VAE-decoded); no `AudioDecoder`.
- **IC-LoRA**: `VideoConditionByReferenceLatent`, `reference_downscale_factor` from LoRA metadata, `skip_stage_2`, attention mask downsampling. Stage 2 is LoRA-free and uses `combined_image_conditionings` (no IC-LoRA conditioning).
- **Keyframe**: Uses `image_conditionings_by_adding_guiding_latent` in both stages (all frames as keyframe guidance, no replacement) -- unlike TI2Vid which uses `combined_image_conditionings` (frame_idx=0 replaces, others guide).
- **Retake**: `TemporalRegionMask` for selective time-window regeneration. `regenerate_video`/`regenerate_audio` flags. Conditional distilled/full behavior.
- **Distilled**: Single `self.stage` reused for both stages (not `stage_1`/`stage_2`). Ships with `persist_tier`, `tune_blas`, `tune_blas_bf16_reorder`, and `torch_compile` knobs. Used in production by the FastAPI service.

## Image conditioning helpers (`utils/helpers.py`)

- `combined_image_conditionings()` -- images with `frame_idx==0` replace latent (`VideoConditionByLatentIndex`), others guide (`VideoConditionByKeyframeIndex`).
- `image_conditionings_by_adding_guiding_latent()` -- all images become keyframe guidance regardless of `frame_idx`.

## Service (`src/ltx_pipelines/service/`)

FastAPI HTTP wrapper around `DistilledPipeline`. Long-running, single-worker, GPU-resident. Deployed via `docker/service/` (see `docker/service/README.md`).

### Architecture

```
HTTP -> routes.py -> GeneratorWorker (asyncio.Queue)
                  -> anyio.to_thread.run_sync -> DistilledPipelineAdapter
                  -> DistilledPipeline(persist_tier=safe) -> mp4
```

- `app.py`: `create_app(settings, pipeline_factory)` builds FastAPI; lifespan context starts/stops the worker and pipeline.
- `routes.py`: endpoints
  - `POST /v1/jobs` -- submit `JobRequest`; returns 202 + `status_url`. 429 if queue full.
  - `GET /v1/jobs/{id}` -- poll `JobState` (status, `phase_timings_s`, `video_path`).
  - `GET /v1/jobs/{id}/video` -- stream mp4 when `status == done`. 409 until done; 410 if file missing; 403 on path escape.
  - `GET /healthz` -- `pipeline_ready`, `queue_size`, `active_job_id`, completed/failed counters.
  - `GET /metrics` -- JSON snapshot with `last_phase_timings_s`.
- `worker.py`: `GeneratorWorker` owns one `asyncio.Queue[UUID]` and serialises jobs. `JobStore` keeps in-memory `JobState` keyed by UUID (restart-ephemeral by design). `PipelineAdapter` Protocol keeps the worker free of torch imports so unit tests run on CPU with stubs.
- `pipeline_adapter.py`: `DistilledPipelineAdapter` -- concrete adapter that wraps `DistilledPipeline`. Uses `torch.inference_mode()` guard inside `generate()` (critical: without it autograd tracks intermediate activations during weight load and OOM-kills the 128 GB GB10 host).
- `models.py`: Pydantic v2 models
  - `JobStatus` enum: `queued / running / done / error`
  - `JobRequest` -- validated (`num_frames % 8 == 1`, `height`/`width` divisible by 64, `prompt` 1-4096 chars).
  - `JobState`, `JobSubmitResponse`, `HealthResponse`, `MetricsSnapshot`.
- `config.py`: `ServiceSettings` (pydantic-settings) -- env-driven config with `LTX_SERVICE_` prefix. Knobs: `distilled_checkpoint_path`, `spatial_upsampler_path`, `gemma_root`, `outputs_dir`, `persist_tier` (default `all`), `tune_blas`, `torch_compile`, `queue_depth`, `shutdown_grace_s`, `host`, `port`.

### Deployment

- `docker/service/Dockerfile` -- extends `c6sneaky/ltx2:latest`, installs `fastapi`, `uvicorn`, `pydantic`, `transformers<5` (Gemma3 compat), sets CUBLASLT tuning env vars.
- `docker/service/docker-compose.yml` -- GPU reservations, `ipc: host`, `memlock: -1`, bind mounts for models/outputs/source.
- `docker/service/entrypoint.sh` -- runs uvicorn.
- Host perf on GB10 (128 GB unified): cold ~500 s (first job loads all weights); warm ~25-40 s at 512x384x121 with `persist_tier=safe`. Peak working set ~108 GB.

### Service optional install

`pyproject.toml [project.optional-dependencies].service`: `fastapi>=0.115`, `uvicorn[standard]>=0.30`, `pydantic>=2.6`, `pydantic-settings>=2.3`, `anyio>=4.4`, `httpx>=0.27`.

## CUDA / BLAS tuning (`utils/cuda_tuning.py`)

Two idempotent, process-global tuning knobs invoked from `DistilledPipeline.__init__`:

- `apply_p1a_blas_tuning()` -- **bit-exact**. Sets `torch.backends.cuda.preferred_blas_library = 'cublaslt'`. Also logs process-init env vars that must be exported **before** Python starts: `TORCH_CUDABLAS_PREFER_CUBLASLT`, `CUBLAS_WORKSPACE_CONFIG`, `CUBLASLT_SPLIT_K_THRESHOLD`. Safe to enable by default (`tune_blas=True`).
- `apply_p1b_bf16_reorder()` -- **bf16-reorder tolerant**. Enables `allow_bf16_reduced_precision_reduction=True`, disables `allow_tf32`. Measurable delta vs eager baseline; opt-in only (`tune_blas_bf16_reorder=False` default). Gate: max-abs <= 1e-3, DeltaLPIPS < 0.005 on a 3-prompt x 3-seed sweep.

## Profiling / gate scripts (`scripts/`)

- `profile_distilled.py`, `profile_distilled_iter5.py` -- torch profiler traces for DistilledPipeline.
- `iter5_gate.py` -- perf gate for iter-5 merge.
- `spike_l2_upsampler_compile.py` -- torch.compile spike harness for `LatentUpsampler` (numerics + recompile-count gates).
- `bench_sdpa_backends.py` -- benchmark SDPA attention backends (flash, efficient, math).

## Tests (`tests/`)

Pytest suite with CPU-only tests for queue/service logic and optional GPU smoke tests:

- `test_service_queue.py`, `test_service_lifespan.py`, `test_service_models.py`, `test_service_smoke_gpu.py` -- service layer.
- `test_block_persistence.py`, `test_diffusion_stage_persistence.py` -- persistence parity.
- `test_distilled_iter5_upsampler_parity.py`, `test_distilled_iter5_stage2_recompile.py`, `test_iter5_profile_gate.py` -- iter-5 guardrails.
- `test_latent_upsampler_compile_cache.py` -- compile cache behavior.
- `test_per_channel_statistics_only.py` -- helper parity.
- `test_cuda_tuning.py` -- env/state verification.
- `test_iter4_gemm_gate.py`, `test_lpips_sweep_aggregate.py` -- perf/quality gates.

## Related file list

```
src/ltx_pipelines/
  __init__.py                       -- Pipeline exports
  distilled.py                      -- DistilledPipeline (persist_tier-aware)
  ti2vid_one_stage.py               -- TI2VidOneStagePipeline
  ti2vid_two_stages.py              -- TI2VidTwoStagesPipeline
  ti2vid_two_stages_hq.py           -- TI2VidTwoStagesHQPipeline
  a2vid_two_stage.py                -- A2VidPipelineTwoStage
  keyframe_interpolation.py         -- KeyframeInterpolationPipeline
  ic_lora.py                        -- ICLoraPipeline
  retake.py                         -- RetakePipeline
  utils/
    __init__.py
    blocks.py                       -- DiffusionStage, PromptEncoder, ImageConditioner, VideoUpsampler, Video/AudioDecoder, AudioConditioner, PersistTier, _ModelCacheSlot
    denoisers.py                    -- SimpleDenoiser, GuidedDenoiser, FactoryGuidedDenoiser
    helpers.py                      -- image conditioning builders, cleanup_memory, assert_resolution
    media_io.py                     -- encode_video, load_image
    gpu_model.py                    -- gpu_model() context manager
    samplers.py                     -- euler_denoising_loop
    res2s.py                        -- Res2s second-order sampler
    types.py                        -- ModalitySpec, Denoiser protocol
    args.py                         -- CLI arg parsers
    constants.py                    -- DISTILLED_SIGMAS, STAGE_2_DISTILLED_SIGMAS, detect_params
    cuda_tuning.py                  -- apply_p1a_blas_tuning, apply_p1b_bf16_reorder
  service/
    __init__.py
    app.py                          -- create_app(), lifespan
    routes.py                       -- /v1/jobs, /healthz, /metrics
    worker.py                       -- GeneratorWorker, JobStore, PipelineAdapter, QueueFullError
    pipeline_adapter.py             -- DistilledPipelineAdapter
    models.py                       -- JobRequest/State/Status, HealthResponse, MetricsSnapshot
    config.py                       -- ServiceSettings (LTX_SERVICE_ env prefix)
scripts/
  profile_distilled.py
  profile_distilled_iter5.py
  iter5_gate.py
  spike_l2_upsampler_compile.py
  bench_sdpa_backends.py
tests/
  test_service_queue.py, test_service_lifespan.py, test_service_models.py, test_service_smoke_gpu.py
  test_block_persistence.py, test_diffusion_stage_persistence.py
  test_distilled_iter5_upsampler_parity.py, test_distilled_iter5_stage2_recompile.py
  test_latent_upsampler_compile_cache.py, test_per_channel_statistics_only.py
  test_cuda_tuning.py, test_iter4_gemm_gate.py, test_iter5_profile_gate.py
  test_lpips_sweep_aggregate.py
```

## Testing and Quality

```bash
# All pipelines tests (CPU-only by default)
cd packages/ltx-pipelines
uv run pytest

# GPU smoke tests (requires CUDA + model weights)
uv run pytest -m gpu
```

Linting: ruff (configured in root `pyproject.toml`). Line length 120, target py311.

## Change Log (Changelog)

- **2026-04-19T20:28:29Z** -- Incremental update. Added service/ FastAPI subsystem section (app, routes, worker, adapter, models, config). Documented `PersistTier` persistence policy and `_ModelCacheSlot`-based caching for all pipeline blocks. Added CUDA/BLAS tuning section (`apply_p1a_blas_tuning`, `apply_p1b_bf16_reorder`). Documented profiling/gate scripts and new tests (13 test files). Added Module Structure Diagram, navigation breadcrumb, and maintenance header. Noted `VideoUpsampler` now uses `PerChannelStatisticsOnly` helper and supports `torch.compile` gated on `persist_between_calls`.
- **2026-04-14T21:21:46Z** -- Initial CLAUDE.md creation. Documented 8 pipeline variants, guidance/sigma/LoRA conventions, shared building blocks, memory management, denoisers, per-pipeline unique features, and image conditioning helpers.
