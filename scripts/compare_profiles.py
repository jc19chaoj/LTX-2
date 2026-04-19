"""Compare baseline vs iter2 profile artifacts, producing a delta report.

Baseline schema (``.omc/artifacts/profile/phase_kernels.json``):
  ``{phase: {"total_gpu_us": float, "rows": [{"short_name", "type", "count", "us_total", ...}]}}``

Iter2 schema (``.omc/artifacts/profile/iter2/events_summary.json``):
  ``{"r{run}_{phase}": [{"name"|"short_name", "type", "count", "us_total", ...}]}``

Note: due to a nested phase-wrapper bug, iter2 run2 is recorded under tags
``r0_stage3``/``r0_stage4``/... — the innermost wrapper wins. We map them as
"run2 (warm)" while ``r0_stage1``/``r0_stage2`` are "run1 (cold)".
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

OMC = Path("/home/robin/agents/LTX-2/.omc/artifacts/profile")
BASELINE_PHASE = OMC / "phase_kernels.json"
ITER2_EVENTS = OMC / "iter2" / "events_summary.json"
ITER2_META = OMC / "iter2" / "meta.json"
OUT = OMC / "iter2" / "COMPARE.md"

# Warm-run phase mapping (see file docstring).
WARM_MAP = {
    "prompt_encode": None,   # encoder rebuilt each run, but it is outside "stage*" and
                             # tag does not duplicate — we pull r1_prompt_encode separately
    "image_cond_s1": None,   # r0_image_cond_s3
    "stage1":        "r0_stage3",
    "upsample":      None,   # r0_upsample only appears for run1; run2 not re-tagged
    "image_cond_s2": None,   # r0_image_cond_s4
    "stage2":        "r0_stage4",
    "video_decode":  None,   # run2 not re-tagged
    "audio_decode":  None,   # run2 not re-tagged
}

# Explicit run2 mapping from meta.json phase_wall_ms inspection:
# r0_image_cond_s3 == r1_image_cond_s1 (4734 ms each)
# r0_stage3        == r1_stage1 (4986 ms)
# r0_image_cond_s4 == r1_image_cond_s2 (4425 ms)
# r0_stage4        == r1_stage2 (2980 ms)
# Everything else is only recorded under r0_ tag once (prompt_encode, upsample, decoders).
WARM_TAG = {
    "prompt_encode": "r1_prompt_encode",  # re-recorded with r1_ prefix
    "image_cond_s1": "r0_image_cond_s3",
    "stage1":        "r0_stage3",
    "upsample":      "r1_upsample",
    "image_cond_s2": "r0_image_cond_s4",
    "stage2":        "r0_stage4",
    "video_decode":  "r1_video_decode",
    "audio_decode":  "r1_audio_decode",
}

COLD_TAG = {p: f"r0_{p}" for p in WARM_TAG}


def classify(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("flash_fwd", "flash_bwd", "pytorch_flash", "fmha_", "memefficient", "scaled_dot")):
        return "attention"
    if "cutlass" in n or "gemm" in n or "sm80_" in n or "sm90_" in n or "sm120_" in n or "sm121_" in n or "tensorop" in n or "nvjet" in n or "matmul" in n:
        return "GEMM"
    if "layer_norm" in n or "layernorm" in n or "rms_norm" in n:
        return "norm"
    if "memcpy" in n or "memset" in n:
        return "memory"
    if any(k in n for k in ("gather", "scatter", "index", "cat_", "split", "permute", "transpose", "clone", "contiguous", "copy_")):
        return "reshape/copy"
    if any(k in n for k in ("elementwise", "vectorized", "binaryfunctor", "unaryfunctor", "gelu", "silu", "cast")):
        return "elementwise"
    if "conv" in n or "cudnn" in n:
        return "conv"
    return "other"


def short(name: str) -> str:
    m = re.search(r"cutlass[^<]*<([^<>]+)>", name)
    if m:
        return f"cutlass::{m.group(1)[:80]}"
    if "flash_fwd" in name:
        return "flash_fwd_kernel"
    if "Memcpy" in name:
        return "Memcpy"
    return re.sub(r"<[^<>]*>", "<...>", name)[:100]


def phase_total_ms(rows: list) -> float:
    return sum(r.get("us_total", 0.0) for r in rows) / 1000.0


def baseline_phase_rows(baseline: dict, phase: str) -> list:
    p = baseline.get(phase, {})
    if isinstance(p, dict):
        return p.get("rows", [])
    return []


def iter2_phase_rows(events: dict, tag: str) -> list:
    v = events.get(tag, [])
    return v if isinstance(v, list) else []


def kernel_bucket(rows: list) -> dict:
    agg: dict[str, dict] = defaultdict(lambda: {"count": 0.0, "us": 0.0, "type": ""})
    for r in rows:
        name = r.get("name") or r.get("short_name") or "?"
        t = r.get("type") or classify(name)
        if t == "memory":
            continue
        key = r.get("short_name") or short(name)
        agg[key]["count"] += r.get("count", 0)
        agg[key]["us"] += r.get("us_total", 0.0)
        agg[key]["type"] = t
    return dict(agg)


def bucket_by_type(kernels: dict) -> dict:
    out: dict[str, dict] = defaultdict(lambda: {"us": 0.0, "count": 0.0})
    for _, v in kernels.items():
        out[v["type"]]["us"] += v["us"]
        out[v["type"]]["count"] += v["count"]
    return dict(out)


def fmt_ms(us: float) -> str:
    return f"{us/1000:,.1f}"


def pct_delta(baseline_ms: float, iter2_ms: float) -> str:
    if baseline_ms <= 0:
        return "-"
    delta = (iter2_ms - baseline_ms) / baseline_ms * 100
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.1f}%"


def main() -> None:
    baseline = json.loads(BASELINE_PHASE.read_text())
    iter2 = json.loads(ITER2_EVENTS.read_text())
    meta = json.loads(ITER2_META.read_text()) if ITER2_META.exists() else {}

    phases = ["prompt_encode", "image_cond_s1", "stage1", "upsample",
              "image_cond_s2", "stage2", "video_decode", "audio_decode"]

    md: list[str] = ["# Iter-2 vs Baseline — Delta Report", ""]
    md.append("## Run configuration (iter-2)")
    md.append("```json")
    md.append(json.dumps(meta.get("config", {}), indent=2))
    md.append("```")
    md.append(
        f"- torch `{meta.get('torch_version')}` · cuda `{meta.get('cuda_version')}` · GPU `{meta.get('gpu_name')}`"
    )
    md.append(f"- per-run wall: `{meta.get('per_run_wall_s')}` s")
    md.append(f"- peak VRAM: `{meta.get('peak_vram_gib')} GiB`")
    md.append("")
    md.append(
        "_Note_: due to a nested phase-wrapper bug in `scripts/profile_distilled_iter2.py`, "
        "run-2 of stage1/stage2/image_cond_s{1,2} are recorded under `r0_stage3`/`r0_stage4`/`r0_image_cond_s{3,4}`. "
        "Other phases (prompt_encode, upsample, decoders) re-use the `r1_` prefix correctly. "
        "Total wall-times are unaffected."
    )
    md.append("")

    md.append("## Phase-wall comparison (GPU kernel time, ms)")
    md.append("| Phase | Baseline | Iter2 run1 (cold) | Iter2 run2 (warm) | warm vs baseline |")
    md.append("|---|---:|---:|---:|---:|")
    bsum = cold_sum = warm_sum = 0.0
    for p in phases:
        brows = baseline_phase_rows(baseline, p)
        b = phase_total_ms(brows)
        cold_rows = iter2_phase_rows(iter2, COLD_TAG[p])
        warm_rows = iter2_phase_rows(iter2, WARM_TAG[p])
        cold = phase_total_ms(cold_rows)
        warm = phase_total_ms(warm_rows)
        bsum += b
        cold_sum += cold
        warm_sum += warm
        md.append(f"| `{p}` | {b:,.1f} | {cold:,.1f} | {warm:,.1f} | {pct_delta(b, warm)} |")
    md.append(f"| **Total (listed phases)** | **{bsum:,.1f}** | **{cold_sum:,.1f}** | **{warm_sum:,.1f}** | **{pct_delta(bsum, warm_sum)}** |")
    md.append("")

    # Denoise (stage1 + stage2) kernel breakdown
    base_denoise = baseline_phase_rows(baseline, "stage1") + baseline_phase_rows(baseline, "stage2")
    cold_denoise = iter2_phase_rows(iter2, COLD_TAG["stage1"]) + iter2_phase_rows(iter2, COLD_TAG["stage2"])
    warm_denoise = iter2_phase_rows(iter2, WARM_TAG["stage1"]) + iter2_phase_rows(iter2, WARM_TAG["stage2"])

    base_k = kernel_bucket(base_denoise)
    cold_k = kernel_bucket(cold_denoise)
    warm_k = kernel_bucket(warm_denoise)

    base_b = bucket_by_type(base_k)
    cold_b = bucket_by_type(cold_k)
    warm_b = bucket_by_type(warm_k)

    md.append("## Denoise compute breakdown (stage1+stage2, memory excluded)")
    md.append("| Type | Baseline ms | run1 ms | run2 ms | warm vs baseline | #calls base→warm |")
    md.append("|---|---:|---:|---:|---:|---|")
    types = sorted(set(base_b) | set(warm_b) | set(cold_b))
    for t in types:
        b = base_b.get(t, {"us": 0, "count": 0})
        c = cold_b.get(t, {"us": 0, "count": 0})
        w = warm_b.get(t, {"us": 0, "count": 0})
        md.append(
            f"| {t} | {fmt_ms(b['us'])} | {fmt_ms(c['us'])} | {fmt_ms(w['us'])} | "
            f"{pct_delta(b['us']/1000, w['us']/1000)} | "
            f"{int(b['count']):,} → {int(w['count']):,} |"
        )
    md.append("")

    md.append("## Top-15 denoise kernels — baseline (memory excluded)")
    md.append("| # | Type | Kernel | Calls | GPU ms | Avg µs |")
    md.append("|---:|---|---|---:|---:|---:|")
    base_rows = sorted(base_k.items(), key=lambda kv: kv[1]["us"], reverse=True)[:15]
    for i, (name, v) in enumerate(base_rows, 1):
        md.append(f"| {i} | {v['type']} | `{name}` | {int(v['count']):,} | {v['us']/1000:,.2f} | {v['us']/max(v['count'],1):.1f} |")
    md.append("")

    md.append("## Top-15 denoise kernels — iter2 warm run (memory excluded)")
    md.append("| # | Type | Kernel | Calls | GPU ms | Avg µs |")
    md.append("|---:|---|---|---:|---:|---:|")
    warm_rows = sorted(warm_k.items(), key=lambda kv: kv[1]["us"], reverse=True)[:15]
    for i, (name, v) in enumerate(warm_rows, 1):
        md.append(f"| {i} | {v['type']} | `{name}` | {int(v['count']):,} | {v['us']/1000:,.2f} | {v['us']/max(v['count'],1):.1f} |")
    md.append("")

    # Kernel-family tag check: Blackwell-native (nvjet_sm121) vs Ampere-sm80 cutlass
    def family_totals(kernels: dict) -> dict[str, float]:
        out = {"nvjet_sm121": 0.0, "cutlass_sm80": 0.0, "cutlass_other": 0.0, "flash_attn": 0.0}
        for name, v in kernels.items():
            n = name.lower()
            if "nvjet_sm121" in n or "sm121_" in n:
                out["nvjet_sm121"] += v["us"]
            elif "cutlass_80_" in n or "sm80_" in n:
                out["cutlass_sm80"] += v["us"]
            elif "cutlass" in n:
                out["cutlass_other"] += v["us"]
            elif "flash_fwd" in n or "fmha" in n:
                out["flash_attn"] += v["us"]
        return out

    md.append("## GEMM family attribution (stage1+stage2, compute only)")
    md.append("| Family | Baseline ms | run1 (cold) ms | run2 (warm) ms |")
    md.append("|---|---:|---:|---:|")
    bf = family_totals(base_k)
    cf = family_totals(cold_k)
    wf = family_totals(warm_k)
    for fam in ("nvjet_sm121", "cutlass_sm80", "cutlass_other", "flash_attn"):
        md.append(f"| {fam} | {fmt_ms(bf[fam])} | {fmt_ms(cf[fam])} | {fmt_ms(wf[fam])} |")
    md.append("")

    OUT.write_text("\n".join(md))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
