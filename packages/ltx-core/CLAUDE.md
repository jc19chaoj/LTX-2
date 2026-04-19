<!--
MAINTENANCE: When modifying any module in src/ltx_core/,
update this document to reflect changes to:
- Model classes, protocols, or configurators
- Component interfaces (schedulers, guiders, patchifiers, diffusion steps, noisers)
- Conditioning types or ConditioningItem protocol
- Loader/builder API changes
- Quantization backends
- Text encoder pipeline changes
- Upsampler / VAE helper protocols (HasPerChannelStatistics, PerChannelStatisticsOnly)
Run: find src/ltx_core -name '*.py' -newer CLAUDE.md to check for modified files.
-->

# ltx-core

[Root Directory](../../CLAUDE.md) > [packages](../) > **ltx-core**

Core model implementations, diffusion components, text encoder, weight loading, and quantization for LTX-2. This package provides all building blocks consumed by `ltx-pipelines` (inference) and `ltx-trainer` (training).

## Module Structure Diagram

```mermaid
graph TD
    A["ltx-core"] --> B["model/"];
    A --> C["components/"];
    A --> D["text_encoders/"];
    A --> E["loader/"];
    A --> F["quantization/"];
    A --> G["conditioning/"];
    A --> H["guidance/"];

    B --> B1["transformer/ -- LTXModel, Modality, RoPE, AdaLN"];
    B --> B2["video_vae/ -- VideoEncoder, VideoDecoder, PerChannelStatisticsOnly"];
    B --> B3["audio_vae/ -- AudioEncoder, AudioDecoder, Vocoder"];
    B --> B4["upsampler/ -- LatentUpsampler, SpatialRationalResampler, HasPerChannelStatistics"];
    B --> B5["common/ -- Shared normalization"];

    C --> C1["schedulers.py -- LTX2Scheduler, BetaScheduler, etc."];
    C --> C2["guiders.py -- CFGGuider, STGGuider, MultiModalGuider"];
    C --> C3["patchifiers.py -- VideoLatentPatchifier, AudioPatchifier"];
    C --> C4["diffusion_steps.py -- EulerDiffusionStep, Res2sDiffusionStep"];
    C --> C5["noisers.py -- Noiser protocol, GaussianNoiser"];
    C --> C6["protocols.py -- Patchifier, SchedulerProtocol, GuiderProtocol, DiffusionStepProtocol"];

    D --> D1["gemma/ -- GemmaTextEncoder, FeatureExtractorV1/V2, EmbeddingsProcessor"];

    E --> E1["SingleGPUModelBuilder, LoRA fusion, safetensors loading"];

    F --> F1["FP8 scaled-mm, FP8 cast, QuantizationPolicy"];

    G --> G1["ConditioningItem protocol, VideoConditionBy* types"];

    H --> H1["BatchedPerturbationConfig for STG"];
```

## Module Responsibilities

ltx-core is the foundation layer. It owns:

1. **Model definitions** -- the diffusion transformer (`LTXModel`), video VAE, audio VAE, vocoder, and spatial upsampler
2. **Diffusion components** -- schedulers, guiders, patchifiers, noisers, and diffusion step implementations, all protocol-based
3. **Text encoder** -- Gemma 3-12B backbone with multi-layer feature extraction and modality-specific embedding connectors
4. **Weight loading** -- `SingleGPUModelBuilder` for checkpoint loading, LoRA fusion, and state-dict operations
5. **Quantization** -- FP8 backends (scaled-mm and cast) for inference acceleration
6. **Conditioning** -- protocol-based system for latent conditioning (keyframes, reference video, noise masks)
7. **Utilities** -- layer streaming (CPU-GPU), batch splitting, latent tools, tiling

## Entry Points and Key Classes

### Transformer (`model/transformer/`)

- **`LTXModel`** (`model.py`) -- The main diffusion transformer. Dual-stream (video + audio) with 48 `BasicAVTransformerBlock` layers. Forward signature: `forward(video: Modality | None, audio: Modality | None, perturbations: BatchedPerturbationConfig) -> tuple[Tensor, Tensor]`. Returns velocity predictions.
- **`X0Model`** / **`LegacyX0Model`** (`model.py`) -- Wrappers that convert velocity predictions to denoised outputs. `X0Model` uses per-token timesteps; `LegacyX0Model` uses per-batch sigma.
- **`Modality`** (`modality.py`) -- Frozen dataclass bundling latent tokens, sigma, timesteps, positions, and text context for one modality. Use `dataclasses.replace()` to modify. Supports `.split(sizes)` for batch splitting.
- **`LTXModelConfigurator`** (`model_configurator.py`) -- `ModelConfigurator` that builds `LTXModel` from checkpoint config dict. Handles version detection (LTX-2 vs LTX-2.3).
- **`TransformerArgsPreprocessor`** / **`MultiModalTransformerArgsPreprocessor`** (`transformer_args.py`) -- Converts `Modality` into `TransformerArgs` (patchified, with RoPE, AdaLN embeddings, cross-attention prep).
- **`BasicAVTransformerBlock`** (`transformer.py`) -- Single transformer layer with self-attention, text cross-attention, audio-visual cross-attention, and FFN for both video and audio streams.
- **`COMPILE_TRANSFORMER`** / **`modify_sd_ops_for_compilation`** (`compiling.py`) -- torch.compile utilities.

### Video VAE (`model/video_vae/`)

- **`VideoEncoder`** / **`VideoDecoder`** (`video_vae.py`) -- 32x spatial + 8x temporal compression. 128 latent channels. Supports tiled encoding/decoding for memory efficiency.
- **`PerChannelStatisticsOnly`** (`video_vae.py`) -- Tiny stand-in for `VideoEncoder` that holds only the `per_channel_statistics` buffer. `upsample_video` only needs these statistics, not the ~11 GiB of conv weights. Uses the same sub-module layout so `VAE_PER_CHANNEL_STATS_ONLY_KEYS_FILTER` loads the exact buffers from the same checkpoint without drift.
- **`VideoEncoderConfigurator`** / **`VideoDecoderConfigurator`** / **`PerChannelStatisticsOnlyConfigurator`** (`model_configurator.py`) -- Factories from config dict.
- **Key filters**: `VAE_ENCODER_COMFY_KEYS_FILTER`, `VAE_DECODER_COMFY_KEYS_FILTER`, `VAE_PER_CHANNEL_STATS_ONLY_KEYS_FILTER`.
- **`TilingConfig`** (`tiling.py`) -- spatial/temporal tiling configuration.

### Audio VAE (`model/audio_vae/`)

- **`AudioEncoder`** / **`AudioDecoder`** (`audio_vae.py`) -- 4x temporal compression. 8 latent channels, 16 mel bins.
- **`Vocoder`** / **`VocoderWithBWE`** (`vocoder.py`) -- Mel-to-waveform. HiFi-GAN for LTX-2, BigVGAN v2 with bandwidth extension for LTX-2.3. Output: 24kHz waveform from 16kHz mel.
- **`VocoderConfigurator`** (`model_configurator.py`) -- Auto-detects vocoder type from config (checks for `bwe` key).

### Spatial Upsampler (`model/upsampler/`)

- **`LatentUpsampler`** (`model.py`) -- Main latent-space upsampler. 1.5x or 2x spatial (or temporal) latent upsampling. Internally uses pixel shuffle, GroupNorm, ResBlocks, and optional `SpatialRationalResampler`.
- **`upsample_video(latent, video_encoder, upsampler)`** (`model.py`) -- Convenience function: un-normalize → upsample → normalize. Accepts any module satisfying `HasPerChannelStatistics` (full `VideoEncoder` or lightweight `PerChannelStatisticsOnly`).
- **`HasPerChannelStatistics`** (`protocols.py`) -- Structural Protocol requiring a `per_channel_statistics: PerChannelStatistics` attribute. Not `@runtime_checkable` (data-attribute protocols aren't validated at runtime by `typing`). Static checkers (mypy, pyright) enforce the contract.
- **`SpatialRationalResampler`** (`spatial_rational_resampler.py`) -- Rational-scale (e.g. 1.5x) spatial resampler used inside `LatentUpsampler` when `rational_resampler=True`.
- **`LatentUpsamplerConfigurator`** (`model_configurator.py`) -- Factory from checkpoint config.

### Components (`components/`)

All components follow protocol-based design for swappability.

**Protocols** (`protocols.py`):
- `Patchifier` -- `patchify()`, `unpatchify()`, `patch_size`, `get_patch_grid_bounds()`
- `SchedulerProtocol` -- `execute(steps, **kwargs) -> sigmas`
- `GuiderProtocol` -- `scale`, `delta(cond, uncond) -> Tensor`, `enabled() -> bool`
- `DiffusionStepProtocol` -- `step(sample, denoised_sample, sigmas, step_index, **kwargs) -> Tensor`

**Schedulers** (`schedulers.py`):
- `LTX2Scheduler` -- Default. Token-count-dependent shift with optional stretch to terminal value. Anchors: base_shift=0.95 at 1024 tokens, max_shift=2.05 at 4096 tokens.
- `LinearQuadraticScheduler` -- Linear then quadratic curve.
- `BetaScheduler` -- Beta-distribution timestep sampling (from arxiv:2407.12173).

**Guiders** (`guiders.py`):
- `CFGGuider` -- Classifier-free guidance. Delta = `(scale - 1) * (cond - uncond)`.
- `STGGuider` -- Spatio-temporal guidance. Delta = `scale * (cond - perturbed)`.
- `CFGStarRescalingGuider` -- CFG with projection-based rescaling.
- `LtxAPGGuider` -- Adaptive projected guidance with parallel/orthogonal decomposition.
- `MultiModalGuider` -- Combined CFG + STG + modality guidance in one call. Used by pipelines.
- `MultiModalGuiderFactory` -- Creates `MultiModalGuider` per sigma step. Supports constant or sigma-binned params.

**Patchifiers** (`patchifiers.py`):
- `VideoLatentPatchifier` -- Rearranges `[B, C, F, H, W]` to `[B, F*H*W, C]` tokens. Patch size (1, p, p).
- `AudioPatchifier` -- Rearranges `[B, C, T, F]` to `[B, T, C*F]` tokens. Includes causal timing metadata.

**Noisers** (`noisers.py`):
- `Noiser` -- Protocol: `__call__(latent_state, noise_scale) -> LatentState`.
- `GaussianNoiser` -- Adds Gaussian noise scaled by `denoise_mask * noise_scale`. Constructor takes a `torch.Generator` for determinism.

**Diffusion Steps** (`diffusion_steps.py`):
- `EulerDiffusionStep` -- First-order Euler: `sample + velocity * dt`.
- `Res2sDiffusionStep` -- Second-order with SDE noise injection. Uses `get_sde_coeff` for variance-preserving transitions. `eta` controls stochastic strength (0=deterministic, 1=maximum).

### Text Encoder (`text_encoders/gemma/`)

3-block pipeline:

1. **Gemma LLM** (`encoders/base_encoder.py: GemmaTextEncoder`) -- Tokenizes text, runs through Gemma 3-12B, extracts multi-layer hidden states.
2. **Feature Extractor** (`feature_extractor.py`):
   - `FeatureExtractorV1` (LTX-2/19B): Per-segment normalization, single `aggregate_embed`, same output for video and audio.
   - `FeatureExtractorV2` (LTX-2.3/22B): Per-token RMSNorm, separate `video_aggregate_embed` + `audio_aggregate_embed`, rescale normalization.
3. **Embeddings Processor** (`embeddings_processor.py: EmbeddingsProcessor`) -- Applies modality-specific connectors (video 4096-dim, audio 2048-dim) to feature extractor output.

Key exports: `GemmaTextEncoder`, `GemmaTextEncoderConfigurator`, `EmbeddingsProcessor`, `EmbeddingsProcessorOutput`, `EmbeddingsProcessorConfigurator`, `GEMMA_MODEL_OPS`, `GEMMA_LLM_KEY_OPS`, `EMBEDDINGS_PROCESSOR_KEY_OPS`, `module_ops_from_gemma_root`.

### Weight Loading (`loader/`)

- **`SingleGPUModelBuilder`** (`single_gpu_model_builder.py`) -- Generic builder: reads config from safetensors metadata, creates model on meta device, loads weights, optionally fuses LoRAs. Immutable (frozen dataclass); use `.lora()`, `.with_sd_ops()`, `.with_module_ops()`, `.with_registry()`, `.with_loras()` to configure.
- **`apply_loras`** (`fuse_loras.py`) -- Fuses one or more LoRA state dicts into a base model state dict.
- **`SafetensorsModelStateDictLoader`** / **`SafetensorsStateDictLoader`** (`sft_loader.py`) -- Loads state dicts from `.safetensors` files. Model variant reads config from metadata.
- **`SDOps`** (`sd_ops.py`) -- State-dict key remapping operations. Includes `LTXV_LORA_COMFY_RENAMING_MAP`.
- **`ModuleOps`** (`module_ops.py`) -- Module-level mutations applied after meta-model construction (e.g., quantization wrapping).
- **`LoraPathStrengthAndSDOps`** (`primitives.py`) -- LoRA descriptor (path + strength + optional sd_ops).
- **`Registry`** / **`StateDictRegistry`** / **`DummyRegistry`** (`registry.py`) -- Optional caching for loaded state dicts.

### Quantization (`quantization/`)

- **`FP8_PREPARE_MODULE_OPS`** -- `ModuleOps` that wraps linear layers for FP8 scaled-mm inference.
- **`FP8_TRANSPOSE_SD_OPS`** -- `SDOps` that transposes weight matrices for FP8 format.
- **`TRANSFORMER_LINEAR_DOWNCAST_MAP`** -- Downcasts linear layers to FP8 via cast approach.
- **`QuantizationPolicy`** -- Policy class for selective quantization.

### Conditioning (`conditioning/`)

Protocol-based system where `ConditioningItem.apply_to(latent_state, latent_tools) -> LatentState` modifies the latent state. Extra tokens must be appended to the end (cleared by `LatentTools.clear_conditioning()`).

Types:
- `VideoConditionByLatentIndex` -- Replaces latent at a specific frame index (used for first-frame conditioning).
- `VideoConditionByKeyframeIndex` -- Adds keyframe guidance tokens (appended, not replacing).
- `VideoConditionByReferenceLatent` -- Adds reference video conditioning (for IC-LoRA).
- `ConditioningItemAttentionStrengthWrapper` -- Wraps any conditioning item to control attention strength.

### Utilities

- **`LatentState`** (`types.py`) -- Frozen dataclass holding latent, denoise_mask, positions, clean_latent, attention_mask.
- **`VideoLatentTools`** / **`AudioLatentTools`** (`tools.py`) -- Create initial states, patchify/unpatchify, clear conditioning. Video tools handle coordinate conversion with VAE scale factors and FPS.
- **`LayerStreamingWrapper`** (`layer_streaming.py`) -- Wraps any model with `nn.ModuleList` layers. Keeps layers on CPU pinned memory, streams to GPU with async H2D prefetch. Max GPU layers = `1 + prefetch_count`. Exposes `.teardown()` for explicit cleanup.
- **`BatchSplitAdapter`** (`batch_split.py`) -- Splits batched inputs exceeding `max_batch_size` into sequential chunks. Transparent wrapper with same forward signature as `X0Model`.
- **`VideoLatentShape`** / **`AudioLatentShape`** / **`SpatioTemporalScaleFactors`** (`types.py`) -- Named tuples for shape math. Video: 128 channels, 32x spatial, 8x temporal. Audio: 8 channels, 16 mel bins. Includes `VIDEO_SCALE_FACTORS` default.
- **`VideoPixelShape`** (`types.py`) -- Pixel-space shape with fps.
- **`to_velocity`** / **`to_denoised`** (`utils.py`) -- Convert between sample/velocity/denoised representations.
- **`find_matching_file`** (`utils.py`) -- File discovery helper used by text encoder loader.

## Key Dependencies and Configuration

From `pyproject.toml`:
- `torch~=2.7`, `torchaudio`
- `transformers>=4.52` (for Gemma)
- `einops`, `numpy`, `safetensors`, `accelerate`, `scipy>=1.14`
- Optional: `xformers` (attention backend), `tensorrt-llm==1.0.0` (FP8 TRT-LLM backend)

No configuration files -- ltx-core is configured programmatically via constructor arguments and checkpoint metadata.

## Data Models

### Core Types

| Type | Kind | Key Fields |
|------|------|------------|
| `Modality` | frozen dataclass | `latent`, `sigma`, `timesteps`, `positions`, `context`, `enabled`, `context_mask`, `attention_mask` |
| `LatentState` | frozen dataclass | `latent`, `denoise_mask`, `positions`, `clean_latent`, `attention_mask` |
| `Audio` | frozen dataclass | `waveform`, `sampling_rate` |
| `VideoLatentShape` | NamedTuple | `batch`, `channels`(128), `frames`, `height`, `width` |
| `AudioLatentShape` | NamedTuple | `batch`, `channels`(8), `frames`, `mel_bins`(16) |
| `VideoPixelShape` | NamedTuple | `batch`, `frames`, `height`, `width`, `fps` |
| `SpatioTemporalScaleFactors` | NamedTuple | `time`(8), `width`(32), `height`(32) |
| `MultiModalGuiderParams` | frozen dataclass | `cfg_scale`, `stg_scale`, `stg_blocks`, `rescale_scale`, `modality_scale`, `skip_step` |
| `LoraPathStrengthAndSDOps` | frozen dataclass | `path`, `strength`, `sd_ops` |

### Version Detection Constants

| Component | LTX-2 (19B) | LTX-2.3 (22B) |
|-----------|-------------|----------------|
| Feature Extractor | V1: single `aggregate_embed` | V2: dual `video/audio_aggregate_embed`, per-token RMSNorm |
| Caption Projection | Inside transformer | Inside feature extractor (before connector) |
| Embeddings Connectors | Same dims for video/audio | Separate audio dims (`AudioEmbeddings1DConnectorConfigurator`) |
| Prompt AdaLN | Absent (`cross_attention_adaln=False`) | Active -- modulates cross-attention using sigma |
| Vocoder | HiFi-GAN (`Vocoder`) | BigVGAN v2 + BWE (`VocoderWithBWE`) |

## Testing and Quality

No dedicated test suite exists for ltx-core. Testing is done indirectly through ltx-trainer tests and ltx-pipelines integration tests (e.g. `test_per_channel_statistics_only.py` validates the `PerChannelStatisticsOnly` helper parity).

Linting: ruff (configured in root `pyproject.toml`). Line length 120, target py311.

## Related File List

```
src/ltx_core/
  __init__.py
  types.py                          -- Core type definitions (Modality-adjacent, VideoPixelShape, VIDEO_SCALE_FACTORS)
  tools.py                          -- VideoLatentTools, AudioLatentTools, LatentTools
  utils.py                          -- to_velocity, to_denoised, rms_norm, find_matching_file
  batch_split.py                    -- BatchSplitAdapter
  layer_streaming.py                -- LayerStreamingWrapper (with teardown)
  tiling.py                         -- Tiling utilities
  modality_tiling.py                -- Modality-aware tiling
  model/
    __init__.py                     -- Exports ModelConfigurator, ModelType
    model_protocol.py               -- ModelConfigurator protocol
    transformer/
      model.py                      -- LTXModel, X0Model, LegacyX0Model
      modality.py                   -- Modality dataclass
      transformer.py                -- BasicAVTransformerBlock
      transformer_args.py           -- TransformerArgsPreprocessor
      model_configurator.py         -- LTXModelConfigurator, LTXV_MODEL_COMFY_RENAMING_MAP
      attention.py                  -- AttentionFunction, AttentionCallable
      rope.py                       -- LTXRopeType, RoPE implementations
      adaln.py                      -- AdaLayerNormSingle
      timestep_embedding.py         -- Timestep/sigma embedding, PixArtAlphaCombinedTimestepSizeEmbeddings
      text_projection.py            -- Text projection layers
      feed_forward.py               -- FFN implementations
      gelu_approx.py                -- GELU approximation
      compiling.py                  -- COMPILE_TRANSFORMER, modify_sd_ops_for_compilation
    video_vae/
      video_vae.py                  -- VideoEncoder, VideoDecoder, PerChannelStatisticsOnly, get_video_chunks_number
      model_configurator.py         -- VideoEncoderConfigurator, VideoDecoderConfigurator, PerChannelStatisticsOnlyConfigurator
      convolution.py, resnet.py, normalization.py, ops.py (PerChannelStatistics, patchify/unpatchify),
      sampling.py, tiling.py (TilingConfig), enums.py
      __init__.py                   -- Filters: VAE_{ENCODER,DECODER,PER_CHANNEL_STATS_ONLY}_COMFY_KEYS_FILTER
    audio_vae/
      audio_vae.py                  -- AudioEncoder, AudioDecoder
      vocoder.py                    -- Vocoder, VocoderWithBWE
      model_configurator.py         -- {Audio,Decoder,Vocoder}Configurator
      __init__.py                   -- AUDIO_VAE_{ENCODER,DECODER}_COMFY_KEYS_FILTER, VOCODER_COMFY_KEYS_FILTER
      resnet.py, downsample.py, upsample.py, causal_conv_2d.py, attention.py, ops.py, causality_axis.py
    upsampler/
      __init__.py                   -- LatentUpsampler, LatentUpsamplerConfigurator, upsample_video, HasPerChannelStatistics
      model.py                      -- LatentUpsampler, upsample_video
      protocols.py                  -- HasPerChannelStatistics (structural Protocol)
      spatial_rational_resampler.py -- SpatialRationalResampler
      model_configurator.py         -- LatentUpsamplerConfigurator
      pixel_shuffle.py, blur_downsample.py, res_block.py
    common/
      normalization.py              -- PixelNorm
  components/
    __init__.py
    protocols.py                    -- Patchifier, SchedulerProtocol, GuiderProtocol, DiffusionStepProtocol
    schedulers.py                   -- LTX2Scheduler, LinearQuadraticScheduler, BetaScheduler
    guiders.py                      -- CFGGuider, STGGuider, APG guiders, MultiModalGuider/Factory
    patchifiers.py                  -- VideoLatentPatchifier, AudioPatchifier
    diffusion_steps.py              -- EulerDiffusionStep, Res2sDiffusionStep
    noisers.py                      -- Noiser protocol, GaussianNoiser
  text_encoders/
    __init__.py
    gemma/
      __init__.py                   -- All public exports (GEMMA_MODEL_OPS, GEMMA_LLM_KEY_OPS, EMBEDDINGS_PROCESSOR_KEY_OPS, module_ops_from_gemma_root)
      encoders/
        base_encoder.py             -- GemmaTextEncoder
        encoder_configurator.py     -- GemmaTextEncoderConfigurator, feature extractor factory
      feature_extractor.py          -- FeatureExtractorV1, FeatureExtractorV2
      embeddings_processor.py       -- EmbeddingsProcessor, EmbeddingsProcessorConfigurator, EmbeddingsProcessorOutput
      embeddings_connector.py       -- Embeddings1DConnector, AudioEmbeddings1DConnectorConfigurator
      tokenizer.py                  -- LTXVGemmaTokenizer
      config.py                     -- Gemma config
  loader/
    __init__.py                     -- All public exports (SDOps, LoraPathStrengthAndSDOps)
    single_gpu_model_builder.py     -- SingleGPUModelBuilder
    fuse_loras.py                   -- apply_loras
    sft_loader.py                   -- Safetensors loaders
    sd_ops.py                       -- State-dict key operations
    module_ops.py                   -- Module mutations
    registry.py                     -- State-dict caching (Registry, DummyRegistry, StateDictRegistry)
    primitives.py                   -- Base protocols and types (LoraPathStrengthAndSDOps)
    kernels.py                      -- Low-level kernel helpers
  quantization/
    __init__.py                     -- Public exports
    fp8_scaled_mm.py                -- FP8 scaled matmul module ops
    fp8_cast.py                     -- FP8 cast/downcast utilities
    policy.py                       -- QuantizationPolicy
  conditioning/
    __init__.py                     -- Public exports
    item.py                         -- ConditioningItem protocol
    mask_utils.py                   -- Mask manipulation utilities
    exceptions.py                   -- ConditioningError
    types/
      __init__.py
      latent_cond.py                -- VideoConditionByLatentIndex
      keyframe_cond.py              -- VideoConditionByKeyframeIndex
      reference_video_cond.py       -- VideoConditionByReferenceLatent
      noise_mask_cond.py            -- Noise mask conditioning
      attention_strength_wrapper.py -- ConditioningItemAttentionStrengthWrapper
  guidance/
    __init__.py
    perturbations.py                -- BatchedPerturbationConfig for STG
```

## Change Log (Changelog)

- **2026-04-19T20:28:29Z** -- Incremental update. Documented new `PerChannelStatisticsOnly` VAE helper and `PerChannelStatisticsOnlyConfigurator`, plus the new `VAE_PER_CHANNEL_STATS_ONLY_KEYS_FILTER` key filter. Documented the new `upsampler/protocols.py: HasPerChannelStatistics` Protocol used by `upsample_video()` to accept either a full `VideoEncoder` or the lightweight helper. Added `Noiser` protocol and `GaussianNoiser` section under Components. Added `LoraPathStrengthAndSDOps` and `VideoPixelShape` to data models. Refreshed file listings to cover the upsampler protocols module.
- **2026-04-14T22:11:05Z** -- Initial CLAUDE.md creation. Documented all submodules: transformer, VAEs, vocoder, upsampler, components (protocols, schedulers, guiders, patchifiers, diffusion steps), text encoder pipeline, loader, quantization, conditioning system, and utility wrappers.
