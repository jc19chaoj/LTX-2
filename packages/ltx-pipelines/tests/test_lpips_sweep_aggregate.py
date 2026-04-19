"""Unit tests for iter-4 FP8 quality-gate aggregate logic (CPU-only).

Covers ``lpips_sweep_iter4.aggregate_verdict()`` and ``SampleResult.verdict()``
so the FP8 gate decision can be validated without a GPU.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "lpips_sweep_iter4", SCRIPTS_DIR / "lpips_sweep_iter4.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # required for @dataclass module resolution
    spec.loader.exec_module(mod)
    return mod


def _pass_sample(mod: Any) -> Any:
    return mod.SampleResult(
        prompt="p", seed=0, height=512, width=512,
        lpips_bf16=0.10, lpips_fp8=0.105, lpips_delta=0.005,
        ssim_bf16=0.92, ssim_fp8=0.915, ssim_delta=-0.005,
        psnr_bf16=28.0, psnr_fp8=27.8,
        tlpips_worst_bf16=0.02, tlpips_worst_fp8=0.022, tlpips_delta=0.002,
        warp_error_bf16=0.04, warp_error_fp8=0.041, warp_error_delta_pct=2.5,
    )


def test_sample_verdict_pass() -> None:
    mod = _load_module()
    assert _pass_sample(mod).verdict() == "PASS"


def test_sample_verdict_fail_lpips() -> None:
    mod = _load_module()
    s = _pass_sample(mod)
    s.lpips_delta = 0.02  # >= 0.015 gate
    assert s.verdict().startswith("FAIL")
    assert "lpips_delta" in s.verdict()


def test_sample_verdict_fail_tlpips() -> None:
    mod = _load_module()
    s = _pass_sample(mod)
    s.tlpips_delta = 0.006  # >= 0.005 gate
    assert s.verdict().startswith("FAIL")
    assert "tlpips_delta" in s.verdict()


def test_sample_verdict_fail_warp() -> None:
    mod = _load_module()
    s = _pass_sample(mod)
    s.warp_error_delta_pct = 7.0  # >= 5.0 gate
    assert s.verdict().startswith("FAIL")
    assert "warp_delta_pct" in s.verdict()


def test_aggregate_all_pass() -> None:
    mod = _load_module()
    samples = [_pass_sample(mod) for _ in range(3)]
    agg = mod.aggregate_verdict(samples)
    assert agg["overall_verdict"] == "PASS"
    assert agg["pass_count"] == 3
    assert agg["fail_count"] == 0


def test_aggregate_mixed_fails_overall() -> None:
    mod = _load_module()
    bad = _pass_sample(mod)
    bad.ssim_delta = 0.02  # >= 0.01 gate
    samples = [_pass_sample(mod), bad]
    agg = mod.aggregate_verdict(samples)
    assert agg["overall_verdict"] == "FAIL"
    assert agg["pass_count"] == 1
    assert agg["fail_count"] == 1
    assert agg["worst_ssim_delta"] >= 0.01


def test_aggregate_empty() -> None:
    mod = _load_module()
    agg = mod.aggregate_verdict([])
    assert agg["total_samples"] == 0
    assert agg["overall_verdict"] == "PASS"  # vacuously
