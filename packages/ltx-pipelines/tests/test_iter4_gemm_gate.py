"""Unit tests for iter-4 GEMM gate check logic (CPU-only).

Covers the ``run_gate_check()`` helper in ``scripts/profile_distilled_iter4.py``:
  - PASS when top-kernel drops ≥20% AND nvjet_sm121 kernels present AND no
    regression >10% in top-10 baseline kernels.
  - FAIL for each individual gate failure.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load_module() -> Any:
    """Load the pure-Python iter4_gate helpers (no torch imports required)."""
    spec = importlib.util.spec_from_file_location("iter4_gate", SCRIPTS_DIR / "iter4_gate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # required for @dataclass module resolution
    spec.loader.exec_module(mod)
    return mod


def _make_baseline(tmp_path: Path) -> Path:
    payload = {
        "us_label": "baseline",
        "kernels": [
            {"name": "cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_32x1_tn_align8",
             "type": "GEMM", "count": 832, "us_total": 5_543_000.0, "us_avg": 6663.0},
            {"name": "cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x3",
             "type": "GEMM", "count": 11_900, "us_total": 3_504_000.0, "us_avg": 294.0},
            {"name": "sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_n",
             "type": "GEMM", "count": 250, "us_total": 815_000.0, "us_avg": 3261.0},
        ],
    }
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps(payload))
    return p


def test_gate_pass_when_top_kernel_drops_and_sm121_emerges(tmp_path: Path) -> None:
    mod = _load_module()
    baseline_path = _make_baseline(tmp_path)
    current = [
        # top kernel dropped from 5.5M -> 2.0M us (-64%, passes ≥20% gate)
        {"name": "cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_32x1_tn_align8",
         "type": "GEMM", "count": 832, "us_total": 2_000_000.0, "us_avg": 2404.0},
        # new sm121 kernels replace some of the Ampere fallback
        {"name": "nvjet_sm121_bf16_s16816gemm_128x256_64x4",
         "type": "GEMM", "count": 420, "us_total": 2_200_000.0, "us_avg": 5238.0},
        # other top-10 kernels unchanged
        {"name": "cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x3",
         "type": "GEMM", "count": 11_900, "us_total": 3_504_000.0, "us_avg": 294.0},
        {"name": "sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_n",
         "type": "GEMM", "count": 250, "us_total": 815_000.0, "us_avg": 3261.0},
    ]
    verdict = mod.run_gate_check(current, baseline_path)
    assert verdict["verdict"] == "PASS", verdict
    assert verdict["nvjet_sm121_kernel_count"] == 1
    assert verdict["top_kernel_drop_pct"] > 20.0


def test_gate_fail_when_sm121_absent_even_if_top_drops(tmp_path: Path) -> None:
    mod = _load_module()
    baseline_path = _make_baseline(tmp_path)
    current = [
        {"name": "cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_32x1_tn_align8",
         "type": "GEMM", "count": 832, "us_total": 2_000_000.0, "us_avg": 2404.0},
        {"name": "cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x3",
         "type": "GEMM", "count": 11_900, "us_total": 3_504_000.0, "us_avg": 294.0},
        {"name": "sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_n",
         "type": "GEMM", "count": 250, "us_total": 815_000.0, "us_avg": 3261.0},
    ]
    verdict = mod.run_gate_check(current, baseline_path)
    assert verdict["verdict"] == "FAIL"
    assert verdict["nvjet_sm121_gate"].startswith("FAIL")
    assert verdict["top_kernel_drop_gate"].startswith("PASS")


def test_gate_fail_when_top_kernel_drops_less_than_20pct(tmp_path: Path) -> None:
    mod = _load_module()
    baseline_path = _make_baseline(tmp_path)
    current = [
        # only 10% drop — fails the ≥20% gate
        {"name": "cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_32x1_tn_align8",
         "type": "GEMM", "count": 832, "us_total": 4_988_700.0, "us_avg": 5997.0},
        {"name": "nvjet_sm121_bf16_s16816gemm_128x256_64x4",
         "type": "GEMM", "count": 420, "us_total": 100_000.0, "us_avg": 238.0},
        {"name": "cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x3",
         "type": "GEMM", "count": 11_900, "us_total": 3_504_000.0, "us_avg": 294.0},
        {"name": "sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_n",
         "type": "GEMM", "count": 250, "us_total": 815_000.0, "us_avg": 3261.0},
    ]
    verdict = mod.run_gate_check(current, baseline_path)
    assert verdict["verdict"] == "FAIL"
    assert verdict["top_kernel_drop_gate"].startswith("FAIL")
    assert verdict["nvjet_sm121_gate"].startswith("PASS")


def test_gate_fail_when_top10_kernel_regresses_over_10pct(tmp_path: Path) -> None:
    mod = _load_module()
    baseline_path = _make_baseline(tmp_path)
    current = [
        {"name": "cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_32x1_tn_align8",
         "type": "GEMM", "count": 832, "us_total": 2_000_000.0, "us_avg": 2404.0},
        {"name": "nvjet_sm121_bf16_s16816gemm_128x256_64x4",
         "type": "GEMM", "count": 420, "us_total": 2_200_000.0, "us_avg": 5238.0},
        # regressed by 30%: 3_504k -> 4_555k
        {"name": "cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x3",
         "type": "GEMM", "count": 11_900, "us_total": 4_555_200.0, "us_avg": 382.0},
        {"name": "sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_n",
         "type": "GEMM", "count": 250, "us_total": 815_000.0, "us_avg": 3261.0},
    ]
    verdict = mod.run_gate_check(current, baseline_path)
    assert verdict["verdict"] == "FAIL"
    assert len(verdict["top10_regressions_over_10pct"]) == 1
    assert verdict["top10_regressions_over_10pct"][0]["name"].startswith(
        "cutlass_80_tensorop_bf16_s16816gemm_relu"
    )
    assert verdict["top10_regressions_over_10pct"][0]["regression_pct"] > 10.0


def test_gate_snapshot_exposes_baseline_top10_names(tmp_path: Path) -> None:
    mod = _load_module()
    baseline_path = _make_baseline(tmp_path)
    verdict = mod.run_gate_check(
        [
            {"name": "nvjet_sm121_x", "type": "GEMM", "count": 1, "us_total": 1.0, "us_avg": 1.0},
        ],
        baseline_path,
    )
    assert "baseline_top10_names" in verdict
    assert verdict["baseline_top10_names"][0].startswith("cutlass_80_wmma")
