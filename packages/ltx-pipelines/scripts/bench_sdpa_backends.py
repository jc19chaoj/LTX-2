"""Standalone benchmark: SDPA backends on GB10 (sm_121) for Stage-2 attention shapes.

Compares:
  - FLASH_ATTENTION (current PyTorch-built FA2, baseline flash_fwd_kernel<128,128,64,4>)
  - CUDNN_ATTENTION (cuDNN 9.x native Blackwell path — candidate replacement)
  - EFFICIENT_ATTENTION (memory-efficient fallback)
  - MATH (reference for correctness only — intentionally slow)

Shapes derived from:
  - LTX-2.3 checkpoint: num_attention_heads=32, attention_head_dim=128, num_layers=48
  - Stage-2 at 1024x1024x20s: 61 latent frames x 32x32 = 62,464 video tokens

Output:
  - `.omc/artifacts/bench/sdpa_backends.json`
  - `.omc/artifacts/bench/REPORT.md`
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ARTIFACT_DIR = Path("/workspace/.omc/artifacts/bench")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16

# (name, batch, seqlen_q, seqlen_kv, num_heads, head_dim, freq_per_diffusion_step)
SHAPES: list[tuple[str, int, int, int, int, int, int]] = [
    # Stage 2 (1024x1024x20s, full resolution): 62,464 video tokens
    ("s2_self_attn_128",   1, 62464, 62464, 32, 128, 48),
    ("s2_text_cross_128",  1, 62464,   256, 32, 128, 48),
    ("s2_av_cross_128",    1, 62464,  1952, 32, 128, 48),
    # Stage 1 (512x512x20s, half resolution): 15,616 video tokens
    ("s1_self_attn_128",   1, 15616, 15616, 32, 128, 48),
    ("s1_text_cross_128",  1, 15616,   256, 32, 128, 48),
]

BACKENDS: list[tuple[str, SDPBackend]] = [
    ("flash",     SDPBackend.FLASH_ATTENTION),
    ("cudnn",     SDPBackend.CUDNN_ATTENTION),
    ("efficient", SDPBackend.EFFICIENT_ATTENTION),
    ("math",      SDPBackend.MATH),  # for numerical reference only on small shapes
]

WARMUP = 3
MEASURE = 10


def allocate(batch: int, s_q: int, s_kv: int, heads: int, d: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.randn(batch, heads, s_q,  d, device=DEVICE, dtype=DTYPE)
    k = torch.randn(batch, heads, s_kv, d, device=DEVICE, dtype=DTYPE)
    v = torch.randn(batch, heads, s_kv, d, device=DEVICE, dtype=DTYPE)
    return q, k, v


def run_once(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, backend: SDPBackend) -> torch.Tensor:
    with sdpa_kernel([backend]):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)


def benchmark(
    backend_name: str,
    backend: SDPBackend,
    shape_name: str,
    batch: int,
    s_q: int,
    s_kv: int,
    heads: int,
    d: int,
) -> dict:
    # Math backend: skip large shapes (OOM — materializes full attn matrix).
    if backend_name == "math" and s_q * s_kv > 10_000_000:
        return {"skipped": "math backend OOMs at large seqlen"}
    try:
        q, k, v = allocate(batch, s_q, s_kv, heads, d)
    except torch.cuda.OutOfMemoryError as e:  # noqa: BLE001
        return {"error": f"OOM on alloc: {e}"}

    # Warmup.
    try:
        for _ in range(WARMUP):
            out = run_once(q, k, v, backend)
        torch.cuda.synchronize()
    except RuntimeError as e:
        return {"error": f"warmup: {type(e).__name__}: {str(e)[:300]}"}

    # Measure.
    times_ms: list[float] = []
    for _ in range(MEASURE):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = run_once(q, k, v, backend)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    del q, k, v, out
    torch.cuda.empty_cache()

    mean_ms = statistics.mean(times_ms)
    median_ms = statistics.median(times_ms)
    stdev_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0

    flops = 4.0 * batch * heads * s_q * s_kv * d  # 2*QK^T + 2*PV, both counted per operand pair
    tflops_per_s = flops / (median_ms / 1000.0) / 1e12

    return {
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(median_ms, 3),
        "stdev_ms": round(stdev_ms, 3),
        "min_ms": round(min(times_ms), 3),
        "max_ms": round(max(times_ms), 3),
        "tflops_per_s": round(tflops_per_s, 1),
        "samples": len(times_ms),
    }


def correctness_check(shape_cfg: tuple[str, int, int, int, int, int, int]) -> dict:
    """Compare each backend's output to MATH reference on a smaller shape."""
    name, _b, _sq, _skv, h, d, _ = shape_cfg
    # Use a smaller shape for numerical check (math OOMs on 62k x 62k).
    s_q = min(_sq, 1024)
    s_kv = min(_skv, 1024)
    b = 1

    torch.manual_seed(42)
    q = torch.randn(b, h, s_q, d, device=DEVICE, dtype=DTYPE)
    k = torch.randn(b, h, s_kv, d, device=DEVICE, dtype=DTYPE)
    v = torch.randn(b, h, s_kv, d, device=DEVICE, dtype=DTYPE)

    results: dict[str, dict] = {}
    with sdpa_kernel([SDPBackend.MATH]):
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False).float()

    for name_b, backend in BACKENDS:
        if name_b == "math":
            continue
        try:
            with sdpa_kernel([backend]):
                out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False).float()
            diff = (out - ref).abs()
            rel = diff.mean().item() / (ref.abs().mean().item() + 1e-12)
            results[name_b] = {
                "max_abs": round(diff.max().item(), 6),
                "mean_abs": round(diff.mean().item(), 6),
                "rel_err_mean": round(rel, 6),
            }
        except RuntimeError as e:
            results[name_b] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    return {"shape": f"{name} (probed at s_q={s_q}, s_kv={s_kv})", "results": results}


def main() -> None:
    props = torch.cuda.get_device_properties(DEVICE)
    print(f"GPU: {props.name} (sm_{props.major}{props.minor}), {props.total_memory / 1024**3:.1f} GiB")
    print(f"Torch: {torch.__version__}, cuDNN: {torch.backends.cudnn.version()}")
    print(f"Total shapes: {len(SHAPES)}  |  backends: {len(BACKENDS)}")
    print()

    all_results: dict = {
        "gpu": f"{props.name} (sm_{props.major}{props.minor})",
        "torch": torch.__version__,
        "cudnn": torch.backends.cudnn.version(),
        "dtype": str(DTYPE),
        "warmup": WARMUP,
        "measure": MEASURE,
        "shapes": {},
    }

    print(f"{'shape':<22} {'backend':<10} {'median_ms':>10} {'stdev_ms':>10} {'tflops/s':>10}")
    print("-" * 72)
    for shape_cfg in SHAPES:
        name, b, sq, skv, h, d, freq = shape_cfg
        shape_results = {
            "batch": b, "seqlen_q": sq, "seqlen_kv": skv,
            "heads": h, "head_dim": d, "calls_per_step": freq,
            "backends": {},
        }
        for backend_name, backend in BACKENDS:
            r = benchmark(backend_name, backend, name, b, sq, skv, h, d)
            shape_results["backends"][backend_name] = r
            if "median_ms" in r:
                print(f"{name:<22} {backend_name:<10} {r['median_ms']:>10.3f} {r['stdev_ms']:>10.3f} {r['tflops_per_s']:>10.1f}")
            else:
                print(f"{name:<22} {backend_name:<10} {r.get('error') or r.get('skipped'):>40}")
        all_results["shapes"][name] = shape_results
        print()

    # Numerical correctness.
    print("=== Numerical equivalence check (vs MATH backend) ===")
    correctness = []
    for shape_cfg in SHAPES[:3]:  # probe first 3 shapes
        c = correctness_check(shape_cfg)
        correctness.append(c)
        print(f"\n{c['shape']}:")
        for name_b, r in c["results"].items():
            print(f"  {name_b:<10}: {r}")
    all_results["correctness"] = correctness

    out_json = ARTIFACT_DIR / "sdpa_backends.json"
    out_json.write_text(json.dumps(all_results, indent=2))
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
