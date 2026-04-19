"""Pipeline blocks — each block owns its model lifecycle.
Blocks build a model on each ``__call__``, use it, then free GPU memory.
This eliminates manual ``del model; cleanup_memory()`` in pipelines and
removes the need for :class:`ModelLedger`.
"""

from __future__ import annotations

import enum
import logging
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import replace
from typing import Callable, Generic, TypeVar

import torch

from ltx_core.batch_split import BatchSplitAdapter
from ltx_core.components.diffusion_steps import EulerDiffusionStep
from ltx_core.components.noisers import Noiser
from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
from ltx_core.components.protocols import DiffusionStepProtocol
from ltx_core.layer_streaming import LayerStreamingWrapper
from ltx_core.loader import SDOps
from ltx_core.loader.primitives import LoraPathStrengthAndSDOps
from ltx_core.loader.registry import DummyRegistry, Registry
from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder as Builder
from ltx_core.model.audio_vae import (
    AUDIO_VAE_DECODER_COMFY_KEYS_FILTER,
    AUDIO_VAE_ENCODER_COMFY_KEYS_FILTER,
    VOCODER_COMFY_KEYS_FILTER,
    AudioDecoderConfigurator,
    AudioEncoderConfigurator,
    VocoderConfigurator,
)
from ltx_core.model.audio_vae import (
    decode_audio as vae_decode_audio,
)
from ltx_core.model.transformer import (
    LTXV_MODEL_COMFY_RENAMING_MAP,
    LTXModelConfigurator,
    X0Model,
)
from ltx_core.model.transformer.compiling import COMPILE_TRANSFORMER, modify_sd_ops_for_compilation
from ltx_core.model.upsampler import LatentUpsamplerConfigurator, upsample_video
from ltx_core.model.video_vae import (
    VAE_DECODER_COMFY_KEYS_FILTER,
    VAE_ENCODER_COMFY_KEYS_FILTER,
    VAE_PER_CHANNEL_STATS_ONLY_KEYS_FILTER,
    PerChannelStatisticsOnly,
    PerChannelStatisticsOnlyConfigurator,
    TilingConfig,
    VideoDecoderConfigurator,
    VideoEncoder,
    VideoEncoderConfigurator,
)
from ltx_core.quantization import QuantizationPolicy
from ltx_core.text_encoders.gemma import (
    EMBEDDINGS_PROCESSOR_KEY_OPS,
    GEMMA_LLM_KEY_OPS,
    GEMMA_MODEL_OPS,
    EmbeddingsProcessorConfigurator,
    GemmaTextEncoderConfigurator,
    module_ops_from_gemma_root,
)
from ltx_core.text_encoders.gemma.embeddings_processor import EmbeddingsProcessorOutput
from ltx_core.tools import AudioLatentTools, LatentTools, VideoLatentTools
from ltx_core.types import Audio, AudioLatentShape, LatentState, VideoLatentShape, VideoPixelShape
from ltx_core.utils import find_matching_file
from ltx_pipelines.utils.gpu_model import gpu_model
from ltx_pipelines.utils.helpers import (
    cleanup_memory,
    create_noised_state,
    generate_enhanced_prompt,
)
from ltx_pipelines.utils.samplers import euler_denoising_loop
from ltx_pipelines.utils.types import Denoiser, ModalitySpec

logger = logging.getLogger(__name__)

T = TypeVar("T")
_M = TypeVar("_M", bound=torch.nn.Module)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


@contextmanager
def _streaming_model(
    model: _M,
    layers_attr: str,
    target_device: torch.device,
    prefetch_count: int,
) -> Iterator[_M]:
    """Wrap *model* with :class:`LayerStreamingWrapper`, yield it, then tear down."""
    wrapped = LayerStreamingWrapper(
        model,
        layers_attr=layers_attr,
        target_device=target_device,
        prefetch_count=prefetch_count,
    )
    try:
        yield wrapped  # type: ignore[misc]
    finally:
        wrapped.teardown()
        wrapped.to("meta")
        cleanup_memory()
        # Flush the host (pinned) memory cache so that freed pinned pages are
        # returned to the OS.  Without this, sequential streaming models
        # (e.g. text encoder then transformer) exhaust host memory because the
        # CachingHostAllocator keeps freed blocks cached indefinitely.
        torch.cuda.synchronize(device=target_device)
        try:
            if hasattr(torch._C, "_host_emptyCache"):
                torch._C._host_emptyCache()
        except Exception:
            logger.warning("Host empty cache cleanup failed; ignoring.", exc_info=True)


def _build_state(
    spec: ModalitySpec,
    tools: LatentTools,
    noiser: Noiser,
    dtype: torch.dtype,
    device: torch.device,
) -> LatentState:
    """Create a noised latent state from a modality spec and tools."""
    state = create_noised_state(
        tools=tools,
        conditionings=spec.conditionings,
        noiser=noiser,
        dtype=dtype,
        device=device,
        noise_scale=spec.noise_scale,
        initial_latent=spec.initial_latent,
    )
    if spec.frozen:
        state = replace(state, denoise_mask=torch.zeros_like(state.denoise_mask))
    return state


def _cleanup_iter(it: Iterator[torch.Tensor], model: torch.nn.Module) -> Iterator[torch.Tensor]:
    """Wrap an iterator to clean up *model* memory once it is exhausted or abandoned."""
    with gpu_model(model):
        yield from it


# ---------------------------------------------------------------------------
# Persistence helpers (plan §Iteration 3)
# ---------------------------------------------------------------------------


class PersistTier(enum.Enum):
    """Per-pipeline persistence policy for :class:`DistilledPipeline` blocks.

    * ``NONE`` — no block is cached; every call rebuilds every model (iter-0 baseline).
    * ``TRANSFORMER`` — only :class:`DiffusionStage` is cached (iter-2 P0 default).
    * ``SAFE`` — transformer + Gemma + upsampler + video/audio decoders.
      ImageConditioner is rebuilt per call to keep VRAM headroom available for
      stage 1 conditioning encoding.
    * ``ALL`` — every block is cached, including ImageConditioner.
    """

    NONE = "none"
    TRANSFORMER = "transformer"
    SAFE = "safe"
    ALL = "all"


class _ModelCacheSlot(Generic[_M]):
    """Single-slot module cache keyed on a user-supplied tuple.

    Used by blocks that opt into ``persist_between_calls=True`` to avoid
    rebuilding the same weights on every call. When the cache key changes or
    :meth:`release` is invoked, the cached model is moved to the ``meta``
    device and dropped.
    """

    def __init__(self) -> None:
        self._cached: _M | None = None
        self._key: tuple | None = None

    @property
    def cached(self) -> _M | None:
        return self._cached

    def maybe_get(self, key: tuple) -> _M | None:
        if self._cached is not None and self._key == key:
            return self._cached
        if self._cached is not None:
            self.release()
        return None

    def store(self, key: tuple, model: _M) -> None:
        self._cached = model
        self._key = key

    def release(self) -> None:
        if self._cached is None:
            return
        try:
            self._cached.to("meta")
        except Exception:
            logger.warning("Failed to move cached model to meta during release.", exc_info=True)
        self._cached = None
        self._key = None
        cleanup_memory()


def _persist_ctx(
    slot: _ModelCacheSlot[_M] | None,
    key: tuple,
    builder: Callable[[], _M],
    *,
    label: str,
) -> AbstractContextManager[_M]:
    """Shared context-manager factory for persist-aware blocks.

    * When ``slot is None``: build a fresh model, yield it, free it on exit
      (:func:`gpu_model` semantics — identical to iter-0 behavior).
    * When ``slot`` is provided: yield a cached model on key match, else build
      + cache + yield (no free on exit; release on key change or explicit
      :meth:`_ModelCacheSlot.release`).
    """
    if slot is None:
        return gpu_model(builder())
    cached = slot.maybe_get(key)
    if cached is not None:
        logger.info("%s: reusing cached model (cache hit).", label)
        return nullcontext(cached)
    logger.info("%s: building model (persistent cache miss).", label)
    model = builder()
    slot.store(key, model)
    return nullcontext(model)


# ---------------------------------------------------------------------------
# DiffusionStage
# ---------------------------------------------------------------------------


class DiffusionStage:
    """Owns transformer lifecycle. Builds on each call, frees on exit.
    Replaces the manual ``model_ledger.transformer()`` / ``del transformer``
    pattern in every pipeline.

    When ``persist_between_calls=True`` the built transformer is cached on the
    instance and reused across ``__call__`` invocations whose cache key
    matches. The cache key is::

        (checkpoint_id, loras_tuple_hash, dtype, quantization_id, torch_compile)

    Shape is intentionally **not** part of the key: the underlying ``X0Model``
    module is shape-invariant (see Spike-0 in
    ``.omc/plans/ltx23-distilled-optimizations.md``). ``persist_between_calls``
    is incompatible with ``streaming_prefetch_count`` — passing both raises
    ``ValueError`` at ``__call__`` time.

    Use ``DiffusionStage`` as a context manager (or call ``.close()``) to
    release the cached transformer explicitly; otherwise it is released when
    the cache key changes or when the process exits.
    """

    def __init__(
        self,
        checkpoint_path: str,
        dtype: torch.dtype,
        device: torch.device,
        loras: tuple[LoraPathStrengthAndSDOps, ...] = (),
        quantization: QuantizationPolicy | None = None,
        registry: Registry | None = None,
        torch_compile: bool = False,
        persist_between_calls: bool = False,
    ) -> None:
        self._checkpoint_path = checkpoint_path
        self._dtype = dtype
        self._device = device
        self._quantization = quantization
        self._torch_compile = torch_compile
        self._loras = tuple(loras)
        self._persist_between_calls = persist_between_calls
        self._cached_transformer: X0Model | None = None
        self._cache_key: tuple | None = None
        self._transformer_builder = Builder(
            model_path=checkpoint_path,
            model_class_configurator=LTXModelConfigurator,
            model_sd_ops=LTXV_MODEL_COMFY_RENAMING_MAP,
            loras=self._loras,
            registry=registry or DummyRegistry(),
        )

    def _compute_cache_key(self) -> tuple:
        """Cache key — shape intentionally excluded (see class docstring)."""
        loras_hash = tuple((lora.path, float(lora.strength)) for lora in self._loras)
        quant_id = None if self._quantization is None else self._quantization.sd_ops.name
        return (self._checkpoint_path, loras_hash, str(self._dtype), quant_id, bool(self._torch_compile))

    def _release_cached_transformer(self) -> None:
        """Move the cached transformer to meta and drop the reference."""
        if self._cached_transformer is not None:
            try:
                self._cached_transformer.to("meta")
            except Exception:
                logger.warning("Failed to move cached transformer to meta during release.", exc_info=True)
            self._cached_transformer = None
            self._cache_key = None
            cleanup_memory()

    def close(self) -> None:
        """Release the cached transformer, if any."""
        self._release_cached_transformer()

    def __enter__(self) -> DiffusionStage:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _build_transformer(self, *, device: torch.device | None = None, **kwargs: object) -> X0Model:
        target = device or self._device
        sd_ops = self._transformer_builder.model_sd_ops
        module_ops = self._transformer_builder.module_ops
        loras = self._transformer_builder.loras
        if self._torch_compile:
            module_ops = (*module_ops, COMPILE_TRANSFORMER)
            number_of_layers = self._transformer_builder.model_config()["transformer"]["num_layers"]
            sd_ops = modify_sd_ops_for_compilation(sd_ops, number_of_layers)
            loras = tuple(
                LoraPathStrengthAndSDOps(
                    lora.path,
                    lora.strength,
                    modify_sd_ops_for_compilation(
                        lora.sd_ops if lora.sd_ops is not None else SDOps(name="identity"), number_of_layers
                    ),
                )
                for lora in loras
            )
        if self._quantization is not None:
            module_ops = (*module_ops, *self._quantization.module_ops)
            sd_ops = SDOps(
                name=f"sd_ops_chain_{sd_ops.name}+{self._quantization.sd_ops.name}",
                mapping=(*sd_ops.mapping, *self._quantization.sd_ops.mapping),
            )

        builder = self._transformer_builder.with_module_ops(module_ops).with_sd_ops(sd_ops).with_loras(loras)
        return X0Model(builder.build(device=target, **kwargs)).to(target).eval()

    def _transformer_ctx(
        self,
        streaming_prefetch_count: int | None,
        **kwargs: object,
    ) -> AbstractContextManager:
        if streaming_prefetch_count is not None:
            # Streaming lifecycle tears down the model on exit — incompatible
            # with persistence. The incompatibility check in __call__ means we
            # never reach this branch with persist_between_calls=True.
            return _streaming_model(
                self._build_transformer(device=torch.device("cpu"), **kwargs),
                layers_attr="velocity_model.transformer_blocks",
                target_device=self._device,
                prefetch_count=streaming_prefetch_count,
            )

        if self._persist_between_calls:
            key = self._compute_cache_key()
            if self._cached_transformer is not None and self._cache_key == key:
                logger.info("DiffusionStage: reusing cached transformer (cache hit).")
                return nullcontext(self._cached_transformer)
            # Miss — release any stale entry before building fresh.
            if self._cached_transformer is not None:
                logger.info("DiffusionStage: cache key changed; releasing stale transformer.")
                self._release_cached_transformer()
            logger.info("DiffusionStage: building transformer (persistent cache miss).")
            transformer = self._build_transformer(**kwargs)
            self._cached_transformer = transformer
            self._cache_key = key
            return nullcontext(transformer)

        return gpu_model(self._build_transformer(**kwargs))

    def __call__(  # noqa: PLR0913
        self,
        denoiser: Denoiser,
        sigmas: torch.Tensor,
        noiser: Noiser,
        width: int,
        height: int,
        frames: int,
        fps: float,
        video: ModalitySpec | None = None,
        audio: ModalitySpec | None = None,
        stepper: DiffusionStepProtocol | None = None,
        loop: Callable[..., tuple[LatentState | None, LatentState | None]] | None = None,
        streaming_prefetch_count: int | None = None,
        max_batch_size: int = 1,
    ) -> tuple[LatentState | None, LatentState | None]:
        """Build transformer → run denoising loop → free transformer.
        Args:
            width: Output width in pixels.
            height: Output height in pixels.
            frames: Number of output frames.
            fps: Frame rate.
            loop: Denoising loop function. Must accept
                ``(sigmas, video_state, audio_state, stepper, transformer, denoiser)``
                as the first six positional arguments. When ``None``, resolves to
                :func:`euler_denoising_loop` at call time.
            streaming_prefetch_count: When set, build the transformer on CPU and
                wrap with :class:`LayerStreamingWrapper` for memory-efficient
                inference, prefetching this many layers ahead.
            max_batch_size: Maximum batch size per transformer forward pass.
                Guided denoisers make up to 4 transformer calls per step.
                When set to a value > 1, the transformer batches multiple
                calls together, reducing layer-streaming PCIe transfers.
                Default ``1`` preserves sequential behavior.
        Returns ``(video_state | None, audio_state | None)`` with cleared
        conditionings and unpatchified latents for present modalities.
        """
        if self._persist_between_calls and streaming_prefetch_count is not None:
            raise ValueError(
                "persist_between_calls is incompatible with streaming_prefetch_count: "
                "streaming tears down the model on exit, which defeats persistence.",
            )

        if video is None and audio is None:
            raise ValueError("At least one of `video` or `audio` must be provided")

        if loop is None:
            loop = euler_denoising_loop

        if stepper is None:
            stepper = EulerDiffusionStep()

        pixel_shape = VideoPixelShape(batch=1, frames=frames, height=height, width=width, fps=fps)

        video_state: LatentState | None = None
        video_tools: LatentTools | None = None
        if video is not None:
            v_shape = VideoLatentShape.from_pixel_shape(pixel_shape)
            video_tools = VideoLatentTools(VideoLatentPatchifier(patch_size=1), v_shape, fps)
            video_state = _build_state(video, video_tools, noiser, self._dtype, self._device)

        audio_state: LatentState | None = None
        audio_tools: LatentTools | None = None
        if audio is not None:
            a_shape = AudioLatentShape.from_video_pixel_shape(pixel_shape)
            audio_tools = AudioLatentTools(AudioPatchifier(patch_size=1), a_shape)
            audio_state = _build_state(audio, audio_tools, noiser, self._dtype, self._device)

        with self._transformer_ctx(streaming_prefetch_count, video_tools=video_tools) as base_transformer:
            transformer = BatchSplitAdapter(base_transformer, max_batch_size=max_batch_size)
            video_state, audio_state = loop(
                sigmas=sigmas,
                video_state=video_state,
                audio_state=audio_state,
                stepper=stepper,
                transformer=transformer,
                denoiser=denoiser,
            )

        # Post-process: clear conditionings and unpatchify
        if video_state is not None and video_tools is not None:
            video_state = video_tools.clear_conditioning(video_state)
            video_state = video_tools.unpatchify(video_state)

        if audio_state is not None and audio_tools is not None:
            audio_state = audio_tools.clear_conditioning(audio_state)
            audio_state = audio_tools.unpatchify(audio_state)

        return video_state, audio_state


# ---------------------------------------------------------------------------
# PromptEncoder
# ---------------------------------------------------------------------------


class PromptEncoder:
    """Owns text encoder + embeddings processor lifecycle.
    Loads Gemma, encodes prompts, frees Gemma, then loads the embeddings
    processor to produce final outputs.

    When ``persist_between_calls=True``, both Gemma and the embeddings
    processor are cached on the instance and reused across ``__call__``
    invocations. Persistence is incompatible with
    ``streaming_prefetch_count`` (the streaming lifecycle tears down the
    model on exit) — passing both raises ``ValueError``.
    """

    def __init__(
        self,
        checkpoint_path: str,
        gemma_root: str,
        dtype: torch.dtype,
        device: torch.device,
        registry: Registry | None = None,
        persist_between_calls: bool = False,
    ) -> None:
        self._checkpoint_path = checkpoint_path
        self._gemma_root = gemma_root
        self._dtype = dtype
        self._device = device
        self._persist_between_calls = persist_between_calls

        module_ops = module_ops_from_gemma_root(gemma_root)
        model_folder = find_matching_file(gemma_root, "model*.safetensors").parent
        weight_paths = [str(p) for p in model_folder.rglob("*.safetensors")]

        self._text_encoder_builder = Builder(
            model_path=tuple(weight_paths),
            model_class_configurator=GemmaTextEncoderConfigurator,
            model_sd_ops=GEMMA_LLM_KEY_OPS,
            module_ops=(GEMMA_MODEL_OPS, *module_ops),
            registry=registry or DummyRegistry(),
        )
        self._embeddings_processor_builder = Builder(
            model_path=checkpoint_path,
            model_class_configurator=EmbeddingsProcessorConfigurator,
            model_sd_ops=EMBEDDINGS_PROCESSOR_KEY_OPS,
            registry=registry or DummyRegistry(),
        )
        self._text_encoder_slot: _ModelCacheSlot[torch.nn.Module] | None = (
            _ModelCacheSlot() if persist_between_calls else None
        )
        self._embeddings_slot: _ModelCacheSlot[torch.nn.Module] | None = (
            _ModelCacheSlot() if persist_between_calls else None
        )

    def _text_encoder_key(self) -> tuple:
        return ("gemma", self._gemma_root, str(self._dtype), str(self._device))

    def _embeddings_key(self) -> tuple:
        return ("embeddings", self._checkpoint_path, str(self._dtype), str(self._device))

    def close(self) -> None:
        """Release cached Gemma and embeddings processor, if any."""
        if self._text_encoder_slot is not None:
            self._text_encoder_slot.release()
        if self._embeddings_slot is not None:
            self._embeddings_slot.release()

    def __enter__(self) -> PromptEncoder:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _text_encoder_ctx(
        self,
        streaming_prefetch_count: int | None,
    ) -> AbstractContextManager:
        if streaming_prefetch_count is not None:
            return _streaming_model(
                self._text_encoder_builder.build(device=torch.device("cpu"), dtype=self._dtype).eval(),
                layers_attr="model.model.language_model.layers",
                target_device=self._device,
                prefetch_count=streaming_prefetch_count,
            )
        return _persist_ctx(
            self._text_encoder_slot,
            self._text_encoder_key(),
            lambda: self._text_encoder_builder.build(device=self._device, dtype=self._dtype).eval(),
            label="PromptEncoder.text_encoder",
        )

    def __call__(
        self,
        prompts: list[str],
        *,
        enhance_first_prompt: bool = False,
        enhance_prompt_image: str | None = None,
        enhance_prompt_seed: int = 42,
        streaming_prefetch_count: int | None = None,
    ) -> list[EmbeddingsProcessorOutput]:
        """Encode *prompts* through Gemma → embeddings processor, freeing each model after use."""
        if self._persist_between_calls and streaming_prefetch_count is not None:
            raise ValueError(
                "PromptEncoder: persist_between_calls is incompatible with streaming_prefetch_count: "
                "streaming tears down the model on exit, which defeats persistence.",
            )
        with self._text_encoder_ctx(streaming_prefetch_count) as text_encoder:
            if enhance_first_prompt:
                prompts = list(prompts)
                prompts[0] = generate_enhanced_prompt(
                    text_encoder, prompts[0], enhance_prompt_image, seed=enhance_prompt_seed
                )
            raw_outputs = [text_encoder.encode(p) for p in prompts]

        with _persist_ctx(
            self._embeddings_slot,
            self._embeddings_key(),
            lambda: (
                self._embeddings_processor_builder.build(device=self._device, dtype=self._dtype)
                .to(self._device)
                .eval()
            ),
            label="PromptEncoder.embeddings_processor",
        ) as embeddings_processor:
            return [embeddings_processor.process_hidden_states(hs, mask) for hs, mask in raw_outputs]


# ---------------------------------------------------------------------------
# ImageConditioner
# ---------------------------------------------------------------------------


class ImageConditioner:
    """Owns video encoder lifecycle.
    Builds the encoder, passes it to the user-supplied callable, then frees it.
    """

    def __init__(
        self,
        checkpoint_path: str,
        dtype: torch.dtype,
        device: torch.device,
        registry: Registry | None = None,
        persist_between_calls: bool = False,
    ) -> None:
        self._checkpoint_path = checkpoint_path
        self._dtype = dtype
        self._device = device
        self._persist_between_calls = persist_between_calls
        self._encoder_builder = Builder(
            model_path=checkpoint_path,
            model_class_configurator=VideoEncoderConfigurator,
            model_sd_ops=VAE_ENCODER_COMFY_KEYS_FILTER,
            registry=registry or DummyRegistry(),
        )
        self._encoder_slot: _ModelCacheSlot[VideoEncoder] | None = (
            _ModelCacheSlot() if persist_between_calls else None
        )

    def _build_encoder(self) -> VideoEncoder:
        return self._encoder_builder.build(device=self._device, dtype=self._dtype).to(self._device).eval()

    def _cache_key(self) -> tuple:
        return ("image_conditioner", self._checkpoint_path, str(self._dtype), str(self._device))

    def close(self) -> None:
        """Release cached encoder, if any."""
        if self._encoder_slot is not None:
            self._encoder_slot.release()

    def __enter__(self) -> ImageConditioner:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __call__(self, fn: Callable[[VideoEncoder], T]) -> T:
        """Build video encoder → call *fn(encoder)* → free encoder (or reuse if cached)."""
        with _persist_ctx(
            self._encoder_slot,
            self._cache_key(),
            self._build_encoder,
            label="ImageConditioner",
        ) as encoder:
            return fn(encoder)


# ---------------------------------------------------------------------------
# VideoUpsampler
# ---------------------------------------------------------------------------


class VideoUpsampler:
    """Owns per-channel-statistics helper + spatial upsampler lifecycle.

    ``upsample_video`` only needs the tiny ``per_channel_statistics`` buffers from the
    video VAE, not the full ~11 GiB ``VideoEncoder`` conv weights. This block loads a
    :class:`PerChannelStatisticsOnly` helper via
    :data:`VAE_PER_CHANNEL_STATS_ONLY_KEYS_FILTER` to strip the dead load while keeping
    the same checkpoint source and bit-exact numerics.

    Plan iter-5 PR-2 (L2): when ``torch_compile=True`` AND
    ``persist_between_calls=True`` the :class:`LatentUpsampler` is wrapped with
    ``torch.compile(mode="max-autotune-no-cudagraphs", dynamic=False)`` **inside**
    the persist-cache-aware builder so the compiled module is what is cached.
    The compile call happens once per cache-slot construction; cold-compile cost
    only amortizes under persistence, so the gate is both flags together.
    ``_upsampler_key()`` gains a ``torch_compile`` dimension so compiled and
    eager variants occupy distinct cache slots (matches iter-3 ADR-1 / iter-4
    DiffusionStage discipline).
    """

    def __init__(
        self,
        checkpoint_path: str,
        upsampler_path: str,
        dtype: torch.dtype,
        device: torch.device,
        registry: Registry | None = None,
        persist_between_calls: bool = False,
        torch_compile: bool = False,
    ) -> None:
        self._checkpoint_path = checkpoint_path
        self._upsampler_path = upsampler_path
        self._dtype = dtype
        self._device = device
        self._persist_between_calls = persist_between_calls
        self._torch_compile = torch_compile
        self._per_channel_stats_builder = Builder(
            model_path=checkpoint_path,
            model_class_configurator=PerChannelStatisticsOnlyConfigurator,
            model_sd_ops=VAE_PER_CHANNEL_STATS_ONLY_KEYS_FILTER,
            registry=registry or DummyRegistry(),
        )
        self._upsampler_builder = Builder(
            model_path=upsampler_path,
            model_class_configurator=LatentUpsamplerConfigurator,
            registry=registry or DummyRegistry(),
        )
        self._encoder_slot: _ModelCacheSlot[PerChannelStatisticsOnly] | None = (
            _ModelCacheSlot() if persist_between_calls else None
        )
        self._upsampler_slot: _ModelCacheSlot[torch.nn.Module] | None = (
            _ModelCacheSlot() if persist_between_calls else None
        )

    def _encoder_key(self) -> tuple:
        # "per_channel_stats" discriminator prevents collision with any stale iter-4
        # cache slot keyed on "upsampler_encoder" (full VideoEncoder).
        return (
            "upsampler_encoder",
            "per_channel_stats",
            self._checkpoint_path,
            str(self._dtype),
            str(self._device),
        )

    def _upsampler_key(self) -> tuple:
        # "torch_compile" dim isolates compiled from eager variants in the cache —
        # mirrors the iter-3 ADR-1 / iter-4 DiffusionStage cache-key discipline.
        # The "per_channel_stats" discriminator on _encoder_key() is adjacent; the
        # two slots never share a key so there is no collision risk even though
        # both live on the same VideoUpsampler instance.
        return (
            "upsampler",
            self._upsampler_path,
            str(self._dtype),
            str(self._device),
            ("torch_compile", bool(self._torch_compile)),
        )

    def _should_compile_upsampler(self) -> bool:
        """Gate the ``torch.compile`` call on both flags (plan PR-2 design note).

        Cold-compile cost only amortizes when the compiled module survives across
        ``__call__`` invocations; without persistence, the compile cost is paid on
        every call and regresses wall-clock. Guard accordingly.
        """
        return self._torch_compile and self._persist_between_calls

    def _build_upsampler(self) -> torch.nn.Module:
        """Build the :class:`LatentUpsampler`, optionally wrap with ``torch.compile``.

        The compile call happens here — inside the persist-cache builder — so the
        compiled module is what gets cached in ``_upsampler_slot``. A fresh eager
        instance is compiled at most once per cache-slot construction; on a cache
        hit the existing compiled module is reused (no re-compile).
        """
        upsampler: torch.nn.Module = (
            self._upsampler_builder.build(device=self._device, dtype=self._dtype).to(self._device).eval()
        )
        if self._should_compile_upsampler():
            # Plan iter-5 PR-2 numerics contract: **Inductor-deterministic** with
            # dynamic=False. If Spike-L2 reports outcome b1/b2 (distinct compile
            # artifacts per temporal tile), dynamic should escalate to True — but
            # the first merge keeps dynamic=False and relies on the spike harness
            # to catch recompile explosions before production use.
            logger.info("VideoUpsampler: applying torch.compile(max-autotune-no-cudagraphs, dynamic=False).")
            upsampler = torch.compile(  # type: ignore[assignment]
                upsampler,
                mode="max-autotune-no-cudagraphs",
                dynamic=False,
            )
        return upsampler

    def close(self) -> None:
        """Release cached per-channel-statistics helper and upsampler, if any."""
        if self._encoder_slot is not None:
            self._encoder_slot.release()
        if self._upsampler_slot is not None:
            self._upsampler_slot.release()

    def __enter__(self) -> VideoUpsampler:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __call__(self, latent: torch.Tensor) -> torch.Tensor:
        """Upsample *latent* using per-channel stats + spatial upsampler, then free both (or reuse if cached)."""
        with (
            _persist_ctx(
                self._encoder_slot,
                self._encoder_key(),
                lambda: (
                    self._per_channel_stats_builder.build(device=self._device, dtype=self._dtype)
                    .to(self._device)
                    .eval()
                ),
                label="VideoUpsampler.per_channel_stats",
            ) as per_channel_stats,
            _persist_ctx(
                self._upsampler_slot,
                self._upsampler_key(),
                self._build_upsampler,
                label="VideoUpsampler.upsampler",
            ) as upsampler,
        ):
            return upsample_video(latent=latent, video_encoder=per_channel_stats, upsampler=upsampler)


# ---------------------------------------------------------------------------
# VideoDecoder
# ---------------------------------------------------------------------------


class _VideoChunkIterator:
    """Dual-protocol iterator for video decoder output.

    Supports both ``Iterator`` and ``ContextManager`` protocols so that callers
    can choose between:

    * ``for chunk in video_decoder(latent): ...`` — iterator path, releases on
      exhaustion (legacy behavior).
    * ``with video_decoder(latent) as chunks: ...`` — context path, releases
      deterministically on ``__exit__`` even if the iterator is abandoned
      (fixes the VRAM-leak case where ``yield from`` is interrupted).

    When ``persist=True`` the underlying decoder model stays cached on the
    parent :class:`VideoDecoder`; only the per-call tensor state is released.
    """

    def __init__(
        self,
        iterator: Iterator[torch.Tensor],
        model: torch.nn.Module,
        *,
        persist: bool,
    ) -> None:
        self._iterator = iterator
        self._model = model
        self._persist = persist
        self._closed = False

    def __iter__(self) -> Iterator[torch.Tensor]:
        return self

    def __next__(self) -> torch.Tensor:
        if self._closed:
            raise StopIteration
        try:
            return next(self._iterator)
        except StopIteration:
            self._close()
            raise

    def __enter__(self) -> _VideoChunkIterator:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._close()

    def __del__(self) -> None:
        # Safety net for abandoned iterators (no `with`, no full consumption).
        with suppress(Exception):
            self._close()

    def _close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            close = getattr(self._iterator, "close", None)
            if callable(close):
                close()
        finally:
            if not self._persist:
                try:
                    self._model.to("meta")
                except Exception:
                    logger.warning(
                        "VideoDecoder: failed to move model to meta on close.", exc_info=True
                    )
                cleanup_memory()


class VideoDecoder:
    """Owns video decoder lifecycle.
    Returns a :class:`_VideoChunkIterator` that cleans up the decoder after all
    chunks are consumed, explicit ``__exit__``, or iterator abandonment.
    """

    def __init__(
        self,
        checkpoint_path: str,
        dtype: torch.dtype,
        device: torch.device,
        registry: Registry | None = None,
        persist_between_calls: bool = False,
    ) -> None:
        self._checkpoint_path = checkpoint_path
        self._dtype = dtype
        self._device = device
        self._persist_between_calls = persist_between_calls
        self._decoder_builder = Builder(
            model_path=checkpoint_path,
            model_class_configurator=VideoDecoderConfigurator,
            model_sd_ops=VAE_DECODER_COMFY_KEYS_FILTER,
            registry=registry or DummyRegistry(),
        )
        self._decoder_slot: _ModelCacheSlot[torch.nn.Module] | None = (
            _ModelCacheSlot() if persist_between_calls else None
        )

    def _cache_key(self) -> tuple:
        return ("video_decoder", self._checkpoint_path, str(self._dtype), str(self._device))

    def close(self) -> None:
        """Release cached decoder, if any."""
        if self._decoder_slot is not None:
            self._decoder_slot.release()

    def __enter__(self) -> VideoDecoder:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _get_decoder(self) -> torch.nn.Module:
        if self._decoder_slot is not None:
            cached = self._decoder_slot.maybe_get(self._cache_key())
            if cached is not None:
                logger.info("VideoDecoder: reusing cached decoder (cache hit).")
                return cached
            logger.info("VideoDecoder: building decoder (persistent cache miss).")
            decoder = self._decoder_builder.build(device=self._device, dtype=self._dtype).to(self._device).eval()
            self._decoder_slot.store(self._cache_key(), decoder)
            return decoder
        return self._decoder_builder.build(device=self._device, dtype=self._dtype).to(self._device).eval()

    def __call__(
        self,
        latent: torch.Tensor,
        tiling_config: TilingConfig | None = None,
        generator: torch.Generator | None = None,
    ) -> _VideoChunkIterator:
        """Decode *latent* to pixel-space video chunks.

        Decoder is freed after iterator exhaustion, explicit ``__exit__``, or
        abandonment. When ``persist_between_calls=True``, the decoder stays
        cached and only the per-call tensor state is released.
        """
        decoder = self._get_decoder()
        return _VideoChunkIterator(
            decoder.decode_video(latent, tiling_config, generator),
            decoder,
            persist=self._persist_between_calls,
        )


# ---------------------------------------------------------------------------
# AudioDecoder
# ---------------------------------------------------------------------------


class AudioDecoder:
    """Owns audio decoder + vocoder lifecycle."""

    def __init__(
        self,
        checkpoint_path: str,
        dtype: torch.dtype,
        device: torch.device,
        registry: Registry | None = None,
        persist_between_calls: bool = False,
    ) -> None:
        self._checkpoint_path = checkpoint_path
        self._dtype = dtype
        self._device = device
        self._persist_between_calls = persist_between_calls
        self._decoder_builder = Builder(
            model_path=checkpoint_path,
            model_class_configurator=AudioDecoderConfigurator,
            model_sd_ops=AUDIO_VAE_DECODER_COMFY_KEYS_FILTER,
            registry=registry or DummyRegistry(),
        )
        self._vocoder_builder = Builder(
            model_path=checkpoint_path,
            model_class_configurator=VocoderConfigurator,
            model_sd_ops=VOCODER_COMFY_KEYS_FILTER,
            registry=registry or DummyRegistry(),
        )
        self._decoder_slot: _ModelCacheSlot[torch.nn.Module] | None = (
            _ModelCacheSlot() if persist_between_calls else None
        )
        self._vocoder_slot: _ModelCacheSlot[torch.nn.Module] | None = (
            _ModelCacheSlot() if persist_between_calls else None
        )

    def _decoder_key(self) -> tuple:
        return ("audio_decoder", self._checkpoint_path, str(self._dtype), str(self._device))

    def _vocoder_key(self) -> tuple:
        return ("audio_vocoder", self._checkpoint_path, str(self._dtype), str(self._device))

    def close(self) -> None:
        """Release cached decoder and vocoder, if any."""
        if self._decoder_slot is not None:
            self._decoder_slot.release()
        if self._vocoder_slot is not None:
            self._vocoder_slot.release()

    def __enter__(self) -> AudioDecoder:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __call__(self, latent: torch.Tensor) -> Audio:
        """Decode audio *latent* through VAE decoder + vocoder, then free both (or reuse if cached)."""
        with (
            _persist_ctx(
                self._decoder_slot,
                self._decoder_key(),
                lambda: (
                    self._decoder_builder.build(device=self._device, dtype=self._dtype).to(self._device).eval()
                ),
                label="AudioDecoder.decoder",
            ) as decoder,
            _persist_ctx(
                self._vocoder_slot,
                self._vocoder_key(),
                lambda: (
                    self._vocoder_builder.build(device=self._device, dtype=self._dtype).to(self._device).eval()
                ),
                label="AudioDecoder.vocoder",
            ) as vocoder,
        ):
            return vae_decode_audio(latent, decoder, vocoder)


# ---------------------------------------------------------------------------
# AudioEncoder
# ---------------------------------------------------------------------------


class AudioConditioner:
    """Owns audio encoder lifecycle.
    Builds the encoder, passes it to the user-supplied callable, then frees it.
    Mirrors :class:`ImageConditioner` for the audio modality.
    """

    def __init__(
        self,
        checkpoint_path: str,
        dtype: torch.dtype,
        device: torch.device,
        registry: Registry | None = None,
    ) -> None:
        self._dtype = dtype
        self._device = device
        self._encoder_builder = Builder(
            model_path=checkpoint_path,
            model_class_configurator=AudioEncoderConfigurator,
            model_sd_ops=AUDIO_VAE_ENCODER_COMFY_KEYS_FILTER,
            registry=registry or DummyRegistry(),
        )

    def __call__(self, fn: Callable[[torch.nn.Module], T]) -> T:
        """Build audio encoder → call *fn(encoder)* → free encoder."""
        with gpu_model(
            self._encoder_builder.build(device=self._device, dtype=self._dtype).to(self._device).eval()
        ) as encoder:
            return fn(encoder)
