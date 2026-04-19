#!/usr/bin/env bash
# PR-2 US-2 deliverable: shell-exec wrapper that exports cuBLAS/cuBLASLt tuning
# env vars BEFORE Python starts. cuBLAS reads these at process init, so
# `torch.backends.cuda.preferred_blas_library=...` or runtime os.environ writes
# do NOT take effect unless the variable was already set at exec time.
#
# See `.omc/plans/ltx23-distilled-iter4-gemm.md` (PR-2 US-2) and
# `packages/ltx-pipelines/src/ltx_pipelines/utils/cuda_tuning.py::apply_p1a_blas_tuning`.
#
# Usage:
#   scripts/with_blas_tuning.sh python scripts/profile_distilled_iter4.py --us-label US-2 ...
#
# Optional overrides (exported only if unset):
#   BLAS_WORKSPACE_CONFIG   (default :4096:8)
#   BLAS_SPLIT_K_THRESHOLD  (default 1)
#   BLAS_PREFER_CUBLASLT    (default 1)
#   CUBLAS_LOG              (path to cuBLAS log; enables CUBLAS_LOGINFO_DBG if set)
#   TORCH_CUDA_ARCH          (e.g. "12.0"; only exported if caller sets BLAS_FORCE_ARCH=1)

set -eu

: "${BLAS_WORKSPACE_CONFIG:=:4096:8}"
: "${BLAS_SPLIT_K_THRESHOLD:=1}"
: "${BLAS_PREFER_CUBLASLT:=1}"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-$BLAS_WORKSPACE_CONFIG}"
export CUBLASLT_SPLIT_K_THRESHOLD="${CUBLASLT_SPLIT_K_THRESHOLD:-$BLAS_SPLIT_K_THRESHOLD}"
export TORCH_CUDABLAS_PREFER_CUBLASLT="${TORCH_CUDABLAS_PREFER_CUBLASLT:-$BLAS_PREFER_CUBLASLT}"

if [ -n "${CUBLAS_LOG:-}" ]; then
  export CUBLAS_LOGINFO_DBG=1
  export CUBLAS_LOGDEST_DBG="$CUBLAS_LOG"
fi

if [ "${BLAS_FORCE_ARCH:-0}" = "1" ] && [ -n "${TORCH_CUDA_ARCH:-}" ]; then
  # Opt-in per plan Principle 4 — plausibility-gated.
  export TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH"
  export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-LAZY}"
fi

echo "[with_blas_tuning] CUBLAS_WORKSPACE_CONFIG=$CUBLAS_WORKSPACE_CONFIG" >&2
echo "[with_blas_tuning] CUBLASLT_SPLIT_K_THRESHOLD=$CUBLASLT_SPLIT_K_THRESHOLD" >&2
echo "[with_blas_tuning] TORCH_CUDABLAS_PREFER_CUBLASLT=$TORCH_CUDABLAS_PREFER_CUBLASLT" >&2
echo "[with_blas_tuning] CUBLAS_LOGINFO_DBG=${CUBLAS_LOGINFO_DBG:-unset}" >&2
echo "[with_blas_tuning] TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-unset}" >&2

exec "$@"
