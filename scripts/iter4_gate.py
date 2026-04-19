"""Pure-Python iter-4 gate helpers (no torch/cuda imports).

Split out from ``profile_distilled_iter4.py`` so the unit tests
(``test_iter4_gemm_gate.py``) can exercise the gate logic on CPU-only hosts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TOP_KERNEL_PATTERN = "cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_32x1"
SM121_PATTERN = "nvjet_sm121"


def build_kernel_snapshot(per_phase: dict[str, Any]) -> list[dict[str, Any]]:
    """Aggregate per-kernel counts across all warm-run (``r1_*``) phases."""
    acc: dict[str, dict[str, Any]] = {}
    for phase, rows in per_phase.items():
        if not isinstance(phase, str) or not phase.startswith("r1_"):
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            nm = row["name"]
            slot = acc.setdefault(nm, {"name": nm, "type": row["type"], "count": 0, "us_total": 0.0})
            slot["count"] += row["count"]
            slot["us_total"] += row["us_total"]
    out = []
    for slot in acc.values():
        c = max(int(slot["count"]), 1)
        out.append(
            {
                "name": slot["name"],
                "type": slot["type"],
                "count": int(slot["count"]),
                "us_total": round(slot["us_total"], 2),
                "us_avg": round(slot["us_total"] / c, 3),
            }
        )
    out.sort(key=lambda r: r["us_total"], reverse=True)
    return out


def run_gate_check(current: list[dict[str, Any]], baseline_path: Path | str) -> dict[str, Any]:
    """Compare ``current`` snapshot against ``baseline_path`` and return verdict.

    Gate (US-1): BOTH (a) top-kernel self-CUDA drops >=20% AND (b)
    ``nvjet_sm121_*`` kernels emerge in current run.
    Guard (pre-mortem S2): FAIL if any top-10 baseline kernel regresses >10%.
    """
    baseline = json.loads(Path(baseline_path).read_text())["kernels"]
    base_by_name = {k["name"]: k for k in baseline}
    curr_by_name = {k["name"]: k for k in current}

    def match_prefix(snapshot: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
        return [k for k in snapshot if prefix in k["name"]]

    base_top = match_prefix(baseline, TOP_KERNEL_PATTERN)
    base_top_us = sum(k["us_total"] for k in base_top) or 1.0
    curr_top = match_prefix(current, TOP_KERNEL_PATTERN)
    curr_top_us = sum(k["us_total"] for k in curr_top)
    top_drop_pct = 100.0 * (base_top_us - curr_top_us) / base_top_us

    sm121_count = len(match_prefix(current, SM121_PATTERN))
    sm121_us = sum(k["us_total"] for k in match_prefix(current, SM121_PATTERN))

    regressions: list[dict[str, Any]] = []
    for base_k in baseline[:10]:
        nm = base_k["name"]
        curr_k = curr_by_name.get(nm)
        if not curr_k:
            continue
        if base_k["us_total"] <= 0:
            continue
        delta_pct = 100.0 * (curr_k["us_total"] - base_k["us_total"]) / base_k["us_total"]
        if delta_pct > 10.0:
            regressions.append(
                {
                    "name": nm,
                    "baseline_us_total": base_k["us_total"],
                    "current_us_total": curr_k["us_total"],
                    "regression_pct": round(delta_pct, 2),
                }
            )

    top_drop_pass = top_drop_pct >= 20.0
    sm121_pass = sm121_count > 0
    no_regression = len(regressions) == 0

    verdict_pass = top_drop_pass and sm121_pass and no_regression
    return {
        "verdict": "PASS" if verdict_pass else "FAIL",
        "top_kernel_pattern": TOP_KERNEL_PATTERN,
        "baseline_top_kernel_us": round(base_top_us, 2),
        "current_top_kernel_us": round(curr_top_us, 2),
        "top_kernel_drop_pct": round(top_drop_pct, 2),
        "top_kernel_drop_gate": "PASS (>=20%)" if top_drop_pass else "FAIL (<20%)",
        "nvjet_sm121_kernel_count": sm121_count,
        "nvjet_sm121_us_total": round(sm121_us, 2),
        "nvjet_sm121_gate": "PASS (>0)" if sm121_pass else "FAIL (==0)",
        "top10_regressions_over_10pct": regressions,
        "regression_guard": "PASS (none)" if no_regression else "FAIL (regression present)",
        "baseline_top10_names": [k["name"] for k in baseline[:10]],
        "current_top10_names": [k["name"] for k in current[:10]],
        "baseline_kernel_count": len(base_by_name),
        "current_kernel_count": len(curr_by_name),
    }
