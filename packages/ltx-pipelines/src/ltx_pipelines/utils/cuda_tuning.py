"""Blackwell / GB10 GEMM env tuning (plan §P1a, §P1b).

Two knobs, two numerics contracts:

* :func:`apply_p1a_blas_tuning` — *bit-exact*. Prefers cuBLASLt and documents the
  environment-variable knobs that callers must export **before** the Python
  process starts (we can only log, not set, vars that must be read at cuBLAS
  init time). Safe to enable by default.

* :func:`apply_p1b_bf16_reorder` — *bf16-reorder tolerant*. Allows reduced-
  precision bf16 reductions and disables TF32. Measurable delta vs eager
  baseline; per the plan, ship opt-in only.

Both functions are idempotent: repeat calls are no-ops in terms of end state.
The PyTorch backend flags are process-global — these functions mutate that
global state and log what they did.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

# Env vars read at cuBLAS initialization time. These MUST be set before the
# process starts (or at least before the first CUDA context op). We can only
# report their state, not retro-set them.
_PROCESS_INIT_ENV_VARS: tuple[str, ...] = (
    "TORCH_CUDABLAS_PREFER_CUBLASLT",
    "CUBLAS_WORKSPACE_CONFIG",
    "CUBLASLT_SPLIT_K_THRESHOLD",
)


def _log_process_init_env_state() -> None:
    """Emit an INFO line per process-init env var describing its state."""
    for key in _PROCESS_INIT_ENV_VARS:
        value = os.environ.get(key)
        if value is None:
            logger.info(
                "cuda_tuning: env %s not set; to take effect it must be exported "
                "before the Python process starts (cuBLAS reads it at init time).",
                key,
            )
        else:
            logger.info("cuda_tuning: env %s=%s", key, value)


def apply_p1a_blas_tuning() -> None:
    """Plan §P1a — bit-exact BLAS tuning for Blackwell / GB10.

    Sets ``torch.backends.cuda.preferred_blas_library = 'cublaslt'`` and logs
    the process-init env vars (``TORCH_CUDABLAS_PREFER_CUBLASLT``,
    ``CUBLAS_WORKSPACE_CONFIG``, ``CUBLASLT_SPLIT_K_THRESHOLD``). Numerics
    contract: bit-exact. Idempotent.
    """
    try:
        torch.backends.cuda.preferred_blas_library = "cublaslt"
        logger.info("cuda_tuning: set torch.backends.cuda.preferred_blas_library='cublaslt'")
    except (AttributeError, RuntimeError) as exc:
        # Older / build-variant PyTorch may not expose this knob; degrade gracefully.
        logger.warning("cuda_tuning: could not set preferred_blas_library: %s", exc)
    _log_process_init_env_state()


def apply_p1b_bf16_reorder() -> None:
    """Plan §P1b — bf16-reorder-tolerant BLAS tuning.

    Enables ``allow_bf16_reduced_precision_reduction`` and disables TF32 on
    matmul. Numerics contract: bf16-reorder tolerant (plan requires
    max-abs ≤ 1e-3, ΔLPIPS < 0.005 on a 3-prompt x 3-seed sweep to gate shipping).
    Idempotent.
    """
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cuda.matmul.allow_tf32 = False
    logger.info(
        "cuda_tuning: matmul.allow_bf16_reduced_precision_reduction=True, matmul.allow_tf32=False",
    )
