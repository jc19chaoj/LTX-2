"""CPU-only idempotency test for the P1a/P1b tuning helpers."""

from __future__ import annotations

import torch

from ltx_pipelines.utils.cuda_tuning import apply_p1a_blas_tuning, apply_p1b_bf16_reorder


def test_p1a_idempotent() -> None:
    apply_p1a_blas_tuning()
    # Re-apply; state should be stable and no exception.
    apply_p1a_blas_tuning()
    # The preferred_blas_library attribute is platform-gated; only assert we
    # survived two calls. If available, confirm the value took.
    try:
        lib = torch.backends.cuda.preferred_blas_library
        assert str(lib).lower().endswith("cublaslt") or "cublaslt" in str(lib).lower()
    except AttributeError:
        pass


def test_p1b_sets_matmul_flags() -> None:
    # Seed with the opposite state to prove we flipped it.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = True

    apply_p1b_bf16_reorder()

    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is True
    assert torch.backends.cuda.matmul.allow_tf32 is False

    # Idempotent.
    apply_p1b_bf16_reorder()
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is True
    assert torch.backends.cuda.matmul.allow_tf32 is False
