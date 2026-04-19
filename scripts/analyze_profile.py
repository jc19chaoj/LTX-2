"""Re-analyze the profile trace, assigning each GPU kernel event to its
INNERMOST phase:* record_function window. Emits:

  .omc/artifacts/profile/phase_kernels.json    structured kernel stats per phase
  .omc/artifacts/profile/phase_summary.md      human-readable MD summary
  .omc/artifacts/profile/top_kernels.md        Top-N table for stage1/stage2 (union)
"""

from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

OUT = Path("/home/robin/agents/LTX-2/.omc/artifacts/profile")
TRACE = OUT / "trace.json.gz"


def classify(name: str) -> str:
    n = name.lower()
    # Attention-first so flash/fmha kernels (which contain "cutlass" substrings) don't get misclassified as GEMM.
    if any(k in n for k in ("flash_fwd", "flash_bwd", "pytorch_flash", "fmha_", "memefficient", "attentionkernel", "sdpa", "scaled_dot_product")):
        return "attention"
    if "cutlass" in n or "gemm" in n or "ampere_" in n or "sm80_" in n or "tensorop" in n or "matmul" in n or "nvjet" in n:
        return "GEMM"
    if "softmax" in n:
        return "softmax"
    if "layer_norm" in n or "layernorm" in n or "rms_norm" in n or "rmsnorm" in n:
        return "norm"
    if "reduce" in n or "reduction" in n or "row_sum" in n or "welford" in n:
        return "reduction"
    if "memcpy" in n or "memset" in n:
        return "memory"
    if "gather" in n or "scatter" in n or "index" in n or "cat_" in n or "split" in n or "permute" in n or "transpose" in n or "clone" in n or "contiguous" in n or "copy_" in n:
        return "reshape/copy"
    if any(k in n for k in ("elementwise", "vectorized", "binaryfunctor", "unaryfunctor", "cunn_", "gelu", "silu", "swish", "cast", "to_copy", "activation")):
        return "elementwise"
    if "conv" in n or "cudnn" in n:
        return "conv"
    return "other"


def short_name(name: str) -> str:
    """Collapse templated kernel names to a readable label."""
    n = name
    # CUTLASS: extract the config
    m = re.search(r"cutlass[^<]*<([^<>]+)>", n)
    if "cutlass" in n.lower() and m:
        return f"cutlass::{m.group(1)[:80]}"
    # elementwise binary/unary
    m = re.search(r"(BinaryFunctor|UnaryFunctor|binary_internal|unary_internal)[^<]*<[^<>]*(Mul|Add|Div|Sub|Neg|Abs|Exp|Log|Tanh|Gelu|Silu)Functor", n)
    if m:
        return f"elementwise::{m.group(2).lower()}"
    # Flash attn
    if "flash" in n.lower():
        m = re.search(r"(flash_fwd_kernel|flash_attn_fwd|flash_bwd_kernel)", n)
        return f"flash::{m.group(1) if m else 'attn'}"
    # SDPA
    if "scaled_dot_product" in n or "sdpa" in n.lower():
        return "sdpa"
    # softmax
    if "softmax" in n.lower():
        return "softmax"
    # layer_norm / rms_norm
    for key in ("layer_norm", "rms_norm", "LayerNorm", "RMSNorm"):
        if key in n:
            return f"norm::{key.lower()}"
    # memcpy / memset
    if "Memcpy" in n:
        return "Memcpy" + (("::HtoD" in n) * "HtoD" or ("::DtoH" in n) * "DtoH" or ("::DtoD" in n) * "DtoD")
    if "Memset" in n:
        return "Memset"
    # Fallback: strip template args for readability
    return re.sub(r"<[^<>]*>", "<...>", n)[:120]


def main() -> None:
    with gzip.open(TRACE, "rt") as f:
        data = json.load(f)
    events = data["traceEvents"]

    # Collect all phase windows (both CPU user_annotation and GPU gpu_user_annotation)
    windows: list[tuple[str, float, float, str]] = []
    for e in events:
        name = e.get("name")
        if isinstance(name, str) and name.startswith("phase:") and "dur" in e:
            ts = float(e["ts"])
            dur = float(e["dur"])
            src = "gpu" if e.get("cat") == "gpu_user_annotation" else "cpu"
            windows.append((name.split(":", 1)[1], ts, ts + dur, src))

    # For each event we will assign to the INNERMOST matching phase (shortest enclosing window).
    # Sort by duration ascending so the first match is innermost.
    windows.sort(key=lambda w: w[2] - w[1])

    def assign(ts: float) -> str:
        for name, t0, t1, _src in windows:
            if t0 <= ts <= t1 and name != "pipeline_total":
                return name
        return "pipeline_total"

    # Aggregate GPU kernel / memcpy / memset events by phase + short name
    stats: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: {"count": 0.0, "us": 0.0}))
    phase_total_gpu_us: dict[str, float] = defaultdict(float)

    for e in events:
        cat = e.get("cat")
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        full = str(e.get("name", "?"))
        sname = short_name(full)
        dur = float(e.get("dur", 0))
        ts = float(e.get("ts", 0))
        phase = assign(ts)
        stats[phase][sname]["count"] += 1
        stats[phase][sname]["us"] += dur
        stats[phase][sname].setdefault("_full", full)
        phase_total_gpu_us[phase] += dur

    # Build structured output
    out: dict[str, dict[str, object]] = {}
    for phase, kernels in stats.items():
        total = phase_total_gpu_us[phase]
        rows = []
        for sname, v in kernels.items():
            rows.append(
                {
                    "short_name": sname,
                    "type": classify(v.get("_full", sname)),
                    "count": int(v["count"]),
                    "us_total": round(v["us"], 1),
                    "us_avg": round(v["us"] / max(v["count"], 1), 2),
                    "pct_of_phase": round(100.0 * v["us"] / total, 2) if total else 0.0,
                }
            )
        rows.sort(key=lambda r: r["us_total"], reverse=True)
        out[phase] = {"total_gpu_us": round(total, 1), "rows": rows}

    (OUT / "phase_kernels.json").write_text(json.dumps(out, indent=2))

    # Phase wall-time (from CPU user_annotation windows)
    wall = {}
    for name, t0, t1, src in windows:
        if src == "cpu":
            wall[name] = (t1 - t0) / 1000.0  # ms

    # Markdown summary
    md = ["# LTX-2.3 Distilled Pipeline — Profile Summary\n"]
    md.append(f"- Profiled config: **512×768 × 25 frames** (Stage 1 @ 256×384, Stage 2 @ 512×768) · 8 + 3 denoise steps")
    md.append("- Hardware: NVIDIA GB10 · torch 2.10.0+cu130")
    md.append("- Mode: eager, no `--compile`, no quantization\n")

    md.append("## Phase wall-clock vs GPU kernel time\n")
    md.append("| Phase | Wall (ms) | GPU kernel Σ (ms) | Overlap/load factor |")
    md.append("|---|---:|---:|---:|")
    for phase in ("prompt_encode", "image_cond_s1", "stage1", "upsample", "image_cond_s2", "stage2", "video_decode", "audio_decode", "pipeline_total"):
        if phase in wall or phase in phase_total_gpu_us:
            w = wall.get(phase, float("nan"))
            g = phase_total_gpu_us.get(phase, 0.0) / 1000.0
            ratio = f"{g / w:.2f}x" if w and w > 0 else "-"
            md.append(f"| `{phase}` | {w:,.1f} | {g:,.1f} | {ratio} |")
    md.append("")

    md.append("## Per-phase kernel type breakdown\n")
    for phase in ("stage1", "stage2", "video_decode", "prompt_encode", "upsample"):
        if phase not in out:
            continue
        md.append(f"### `{phase}` — total GPU kernel time {out[phase]['total_gpu_us']/1000:.1f} ms")
        by_type: dict[str, dict[str, float]] = defaultdict(lambda: {"count": 0.0, "us": 0.0})
        for r in out[phase]["rows"]:
            by_type[r["type"]]["count"] += r["count"]
            by_type[r["type"]]["us"] += r["us_total"]
        rows = sorted(by_type.items(), key=lambda kv: kv[1]["us"], reverse=True)
        total = out[phase]["total_gpu_us"]
        md.append("| Type | GPU ms | % of phase | # calls |")
        md.append("|---|---:|---:|---:|")
        for t, v in rows:
            md.append(f"| {t} | {v['us']/1000:,.1f} | {100*v['us']/total:.1f}% | {int(v['count']):,} |")
        md.append("")

    md.append("## Top-30 kernels across Stage 1 + Stage 2 (denoiser)\n")
    merged: dict[str, dict[str, float]] = defaultdict(lambda: {"count": 0.0, "us": 0.0, "type": ""})
    for phase in ("stage1", "stage2"):
        for r in out.get(phase, {}).get("rows", []):
            merged[r["short_name"]]["count"] += r["count"]
            merged[r["short_name"]]["us"] += r["us_total"]
            merged[r["short_name"]]["type"] = r["type"]
    ms_total = sum(v["us"] for v in merged.values()) or 1.0
    md.append("| # | Type | Kernel | Calls | GPU ms | Avg µs | % of stage1+stage2 |")
    md.append("|---:|---|---|---:|---:|---:|---:|")
    for i, (sname, v) in enumerate(sorted(merged.items(), key=lambda kv: kv[1]["us"], reverse=True)[:30], 1):
        md.append(f"| {i} | {v['type']} | `{sname}` | {int(v['count']):,} | {v['us']/1000:,.2f} | {v['us']/max(v['count'],1):.1f} | {100*v['us']/ms_total:.2f}% |")
    md.append("")

    (OUT / "phase_summary.md").write_text("\n".join(md))

    print(f"Wrote {OUT/'phase_kernels.json'} and {OUT/'phase_summary.md'}")


if __name__ == "__main__":
    main()
