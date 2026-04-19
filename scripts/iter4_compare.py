"""Generate iter-4 COMPARE.md from baseline + per-US kernel snapshots.

Inputs (all under ``.omc/artifacts/profile/iter4/``):
  - ``baseline.json``  -- required anchor
  - ``{us-label}/{us-label}.json`` or ``{us-label}.json`` -- optional per US (us4_compile, us5_fp8, …)

Emits ``iter4/COMPARE.md`` with:
  - Warm-wall phase table across runs (from meta.json)
  - Top-10 kernel delta table (baseline vs each US)
  - Gate verdict summary (from iter4_gate.run_gate_check)

Usage:
  python scripts/iter4_compare.py
  python scripts/iter4_compare.py --out .omc/artifacts/profile/iter4/COMPARE.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from iter4_gate import run_gate_check

ARTIFACT_ROOT = Path(".omc/artifacts/profile/iter4")


def load_snapshot(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_meta(path: Path) -> dict[str, Any] | None:
    p = path / "meta.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def fmt_us(us: float) -> str:
    if us >= 1e6:
        return f"{us/1e6:.2f} s"
    if us >= 1e3:
        return f"{us/1e3:.1f} ms"
    return f"{us:.0f} µs"


def build_phase_table(baseline_meta: dict[str, Any], us_metas: list[tuple[str, dict[str, Any]]]) -> str:
    """Warm-run (r1_*) GPU time per phase, baseline vs each US."""
    phases = ["r1_stage1", "r1_stage2", "r1_upsample", "r1_video_decode", "r1_audio_decode"]
    labels = [("baseline", baseline_meta), *us_metas]
    header = "| Phase | " + " | ".join(f"{lbl} (GPU ms)" for lbl, _ in labels) + " |"
    sep = "|---|" + "|".join(["---:"] * len(labels)) + "|"
    lines = [header, sep]
    for phase in phases:
        cells = []
        for _lbl, meta in labels:
            v = meta.get("phase_gpu_ms", {}).get(phase)
            cells.append(f"{v:.1f}" if isinstance(v, (int, float)) else "—")
        lines.append(f"| {phase} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_kernel_table(baseline: dict[str, Any], us_snapshots: list[tuple[str, dict[str, Any]]]) -> str:
    """Top-10 baseline kernels, self-CUDA delta vs each US."""
    top = baseline["kernels"][:10]
    labels = [("baseline", baseline), *us_snapshots]
    header = "| Kernel | " + " | ".join(f"{lbl} (s)" for lbl, _ in labels) + " | Best Δ% |"
    sep = "|---|" + "|".join(["---:"] * len(labels)) + "|---:|"
    lines = [header, sep]
    for b in top:
        name = b["name"][:80]
        b_us = b["us_total"]
        row_cells: list[str] = [f"{b_us/1e6:.3f}"]
        deltas: list[float] = []
        for lbl, snap in us_snapshots:
            curr = next((k for k in snap["kernels"] if k["name"] == b["name"]), None)
            if curr is None:
                row_cells.append("—")
                continue
            row_cells.append(f"{curr['us_total']/1e6:.3f}")
            deltas.append(100.0 * (b_us - curr["us_total"]) / b_us if b_us else 0.0)
        best = max(deltas) if deltas else 0.0
        lines.append(f"| `{name}` | " + " | ".join(row_cells) + f" | {best:+.1f}% |")
    return "\n".join(lines)


def build_verdict_table(baseline_path: Path, us_snapshots: list[tuple[str, dict[str, Any]]]) -> str:
    lines = ["| US-label | Verdict | top-kernel drop % | sm121 count | regressions |",
             "|---|---|---:|---:|---|"]
    for lbl, snap in us_snapshots:
        verdict = run_gate_check(snap["kernels"], baseline_path)
        regs = len(verdict.get("top10_regressions_over_10pct", []))
        lines.append(
            f"| {lbl} | **{verdict['verdict']}** | "
            f"{verdict['top_kernel_drop_pct']:+.1f} | "
            f"{verdict['nvjet_sm121_kernel_count']} | "
            f"{regs} |"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(ARTIFACT_ROOT))
    p.add_argument("--out", default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    out_path = Path(args.out) if args.out else root / "COMPARE.md"

    baseline = load_snapshot(root / "baseline.json")
    if baseline is None:
        print(f"[iter4_compare] ERROR: {root}/baseline.json not found")
        return 1
    baseline_meta = load_meta(root) or {}

    us_snapshots: list[tuple[str, dict[str, Any]]] = []
    us_metas: list[tuple[str, dict[str, Any]]] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        for candidate in (sub / f"{sub.name}.json", sub / "baseline.json"):
            if candidate.exists():
                snap = load_snapshot(candidate)
                meta = load_meta(sub) or {}
                us_snapshots.append((sub.name, snap))
                us_metas.append((sub.name, meta))
                break

    doc = [
        "# Iter-4 DistilledPipeline COMPARE",
        "",
        f"Baseline: `{root}/baseline.json` "
        f"(torch={baseline_meta.get('torch_version','?')}, "
        f"cuda={baseline_meta.get('cuda_version','?')}, "
        f"gpu={baseline_meta.get('gpu_name','?')})",
        "",
        "## Warm-run (r1_*) GPU time per phase",
        "",
        build_phase_table(baseline_meta, us_metas),
        "",
        "## Top-10 baseline kernel deltas",
        "",
        build_kernel_table(baseline, us_snapshots),
        "",
        "## Gate verdicts",
        "",
        build_verdict_table(root / "baseline.json", us_snapshots) if us_snapshots else "_No US snapshots yet._",
        "",
    ]
    out_path.write_text("\n".join(doc))
    print(f"[iter4_compare] wrote {out_path} ({len(us_snapshots)} US snapshots)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
