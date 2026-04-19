"""Unit tests for iter-5 profile gate logic (CPU-only, no CUDA imports).

Exercises the gate helpers in ``scripts/iter5_gate.py`` via importlib so that
tests can run on a CPU-only host without installing the ltx_pipelines package.

All ten acceptance cases are covered (9 original + 1 new segment-extraction test):
  1. test_wallclock_10pct_gate_passes
  2. test_wallclock_5pct_gate_fails_no_kernel_win
  3. test_top3_kernel_15pct_gate_passes
  4. test_new_kernel_emerges_post_lever
  5. test_regression_flips_verdict
  6. test_missing_baseline_field_graceful_error
  7. test_legacy_shape_parses
  8. test_explicit_schema_parses
  9. test_cached_count_reconciles_against_top_20
 10. test_segment_extraction_from_events
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Module loader (CPU-safe; iter5_gate.py has no torch.cuda dependency)
# ---------------------------------------------------------------------------

_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "packages" / "ltx-pipelines" / "scripts"
# Fallback: try root-level scripts dir (monorepo layout where scripts/ lives next to packages/)
if not (_SCRIPTS_DIR / "iter5_gate.py").exists():
    _SCRIPTS_DIR = Path(__file__).resolve().parents[4] / "scripts"


def _load_gate_module() -> types.ModuleType:
    """Load iter5_gate.py without triggering any CUDA/torch.cuda code paths."""
    gate_path = _SCRIPTS_DIR / "iter5_gate.py"
    spec = importlib.util.spec_from_file_location("iter5_gate", gate_path)
    assert spec is not None, f"Cannot find iter5_gate.py at {gate_path}"
    assert spec.loader is not None, f"Cannot load iter5_gate.py at {gate_path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _make_kernel(name: str, self_cuda_us: int, calls: int = 100) -> dict[str, Any]:
    return {"name": name, "self_cuda_us": self_cuda_us, "calls": calls, "self_cuda_pct": 10.0}


def _make_baseline(
    wall_clock_total_s: float = 65.0,
    top_20_kernels: list[dict[str, Any]] | None = None,
    sm121_count_top_10: int | None = None,
    include_stage2_ran: bool = True,
) -> dict[str, Any]:
    """Build a minimal valid baseline dict for gate testing."""
    if top_20_kernels is None:
        top_20_kernels = [
            _make_kernel("cutlass_80_wmma_s161616gemm", 5_000_000),
            _make_kernel("cutlass_80_tensorop_bf16_s16816gemm", 3_000_000),
            _make_kernel("sm80_xmma_fprop_implicit_gemm", 800_000),
            _make_kernel("nvjet_sm121_bf16_s16816gemm_128x256", 2_000_000),
            _make_kernel("volta_fp16_s884gemm", 500_000),
        ]

    # Default sm121_count reconciles with top_20[:10]
    if sm121_count_top_10 is None:
        sm121_count_top_10 = sum(1 for k in top_20_kernels[:10] if "nvjet_sm121" in k["name"])

    stage_2: dict[str, Any] = {"wall_clock_s": 8.0, "top_kernels": []}
    if include_stage2_ran:
        stage_2["ran"] = True

    return {
        "iter": 5,
        "captured_at": "2026-04-18T00:00:00+00:00",
        "resolution": "1024x1024",
        "seconds": 20,
        "persist_tier": "safe",
        "torch_compile": True,
        "wall_clock_total_s": wall_clock_total_s,
        "peak_vram_gib": 70.0,
        "segments": {
            "prompt_encoder": {"wall_clock_s": 0.5, "top_kernels": []},
            "image_conditioner": {"wall_clock_s": 0.2, "top_kernels": []},
            "stage_1": {"wall_clock_s": 21.0, "top_kernels": [], "ran": True},
            "video_upsampler_encoder": {"wall_clock_s": 5.0, "top_kernels": []},
            "video_upsampler_upsampler": {"wall_clock_s": 30.0, "top_kernels": []},
            "stage_2": stage_2,
            "video_decoder": {"wall_clock_s": 7.0, "top_kernels": []},
            "audio_decoder": {"wall_clock_s": 2.0, "top_kernels": []},
        },
        "top_20_kernels": top_20_kernels,
        "sm121_count_top_10": sm121_count_top_10,
        "cutlass_80_count_top_10": 2,
        "flash_attn_count_top_10": 0,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_wallclock_10pct_gate_passes() -> None:
    """65.0s baseline → 58.0s post (10.8% drop) → PASS via wall-clock gate."""
    mod = _load_gate_module()
    baseline = mod.parse_baseline(_make_baseline(wall_clock_total_s=65.0))
    post = mod.parse_baseline(_make_baseline(wall_clock_total_s=58.0))
    result = mod.run_iter5_gate(baseline, post)
    assert result["verdict"] == "PASS", result
    assert result["wall_clock_gate"] == "PASS"
    assert result["wall_clock_drop_pct"] == pytest.approx(10.77, abs=0.1)


def test_wallclock_5pct_gate_fails_no_kernel_win() -> None:
    """65.0s → 62.0s (4.6% drop) with no top-3 kernel >=15% drop → FAIL."""
    mod = _load_gate_module()
    # Build post where top-3 kernels are unchanged (no >=15% drop).
    top20 = [
        _make_kernel("cutlass_80_wmma_s161616gemm", 5_000_000),        # baseline
        _make_kernel("cutlass_80_tensorop_bf16_s16816gemm", 3_000_000),
        _make_kernel("sm80_xmma_fprop_implicit_gemm", 800_000),
        _make_kernel("nvjet_sm121_bf16_s16816gemm_128x256", 2_000_000),
    ]
    # Post has only 5% reduction on top-3 (not >=15%)
    post_top20 = [
        _make_kernel("cutlass_80_wmma_s161616gemm", 4_750_000),        # 5% drop
        _make_kernel("cutlass_80_tensorop_bf16_s16816gemm", 2_850_000),  # 5% drop
        _make_kernel("sm80_xmma_fprop_implicit_gemm", 760_000),        # 5% drop
        _make_kernel("nvjet_sm121_bf16_s16816gemm_128x256", 2_000_000),
    ]
    baseline = mod.parse_baseline(_make_baseline(wall_clock_total_s=65.0, top_20_kernels=top20))
    post = mod.parse_baseline(_make_baseline(wall_clock_total_s=62.0, top_20_kernels=post_top20))
    result = mod.run_iter5_gate(baseline, post)
    assert result["verdict"] == "FAIL", result
    assert result["wall_clock_gate"] == "FAIL"
    assert result["top3_kernel_gate"] == "FAIL"


def test_top3_kernel_15pct_gate_passes() -> None:
    """Wall-clock flat but all top-3 kernels drop >=15% each → PASS via kernel gate."""
    mod = _load_gate_module()
    top20_base = [
        _make_kernel("cutlass_80_wmma_s161616gemm", 5_000_000),
        _make_kernel("cutlass_80_tensorop_bf16_s16816gemm", 3_000_000),
        _make_kernel("sm80_xmma_fprop_implicit_gemm", 800_000),
        _make_kernel("nvjet_sm121_bf16_s16816gemm_128x256", 2_000_000),
    ]
    top20_post = [
        _make_kernel("cutlass_80_wmma_s161616gemm", 4_000_000),         # -20%
        _make_kernel("cutlass_80_tensorop_bf16_s16816gemm", 2_400_000), # -20%
        _make_kernel("sm80_xmma_fprop_implicit_gemm", 600_000),         # -25%
        _make_kernel("nvjet_sm121_bf16_s16816gemm_128x256", 2_000_000),
    ]
    baseline = mod.parse_baseline(_make_baseline(wall_clock_total_s=65.0, top_20_kernels=top20_base))
    post = mod.parse_baseline(_make_baseline(wall_clock_total_s=65.0, top_20_kernels=top20_post))
    result = mod.run_iter5_gate(baseline, post)
    assert result["verdict"] == "PASS", result
    assert result["top3_kernel_gate"] == "PASS"
    assert result["wall_clock_gate"] == "FAIL"  # wall-clock flat


def test_new_kernel_emerges_post_lever() -> None:
    """Post-baseline has a kernel not in baseline -- must NOT crash; treated neutrally."""
    mod = _load_gate_module()
    top20_base = [
        _make_kernel("cutlass_80_wmma_s161616gemm", 5_000_000),
        _make_kernel("cutlass_80_tensorop_bf16_s16816gemm", 3_000_000),
        _make_kernel("sm80_xmma_fprop_implicit_gemm", 800_000),
    ]
    # Post has a brand-new kernel that wasn't in the baseline top-3.
    top20_post = [
        _make_kernel("cutlass_80_wmma_s161616gemm", 4_000_000),         # -20%
        _make_kernel("brand_new_kernel_xyz", 2_500_000),                # not in baseline
        _make_kernel("sm80_xmma_fprop_implicit_gemm", 600_000),         # -25%
    ]
    baseline = mod.parse_baseline(_make_baseline(wall_clock_total_s=65.0, top_20_kernels=top20_base))
    post = mod.parse_baseline(_make_baseline(wall_clock_total_s=58.0, top_20_kernels=top20_post))
    # Must not raise; new kernel treated neutrally.
    result = mod.run_iter5_gate(baseline, post)
    assert isinstance(result["verdict"], str)
    # Check the missing-baseline-kernel entry is marked neutrally.
    missing = [d for d in result["top3_drops"] if d.get("status") == "not_in_post"]
    # "cutlass_80_tensorop..." is in base top-3 but not in post → flagged as not_in_post.
    assert len(missing) == 1
    assert missing[0]["name"] == "cutlass_80_tensorop_bf16_s16816gemm"


def test_regression_flips_verdict() -> None:
    """Top-1 kernel worsens 12% even though wall-clock drops 11% → FAIL (regression dominates)."""
    mod = _load_gate_module()
    top20_base = [
        _make_kernel("cutlass_80_wmma_s161616gemm", 5_000_000),
        _make_kernel("cutlass_80_tensorop_bf16_s16816gemm", 3_000_000),
        _make_kernel("sm80_xmma_fprop_implicit_gemm", 800_000),
        _make_kernel("nvjet_sm121_bf16_s16816gemm_128x256", 2_000_000),
    ]
    top20_post = [
        # Top-1 regresses by 12% (5_000_000 * 1.12 = 5_600_000)
        _make_kernel("cutlass_80_wmma_s161616gemm", 5_600_000),
        _make_kernel("cutlass_80_tensorop_bf16_s16816gemm", 2_400_000),  # -20%
        _make_kernel("sm80_xmma_fprop_implicit_gemm", 600_000),           # -25%
        _make_kernel("nvjet_sm121_bf16_s16816gemm_128x256", 2_000_000),
    ]
    baseline = mod.parse_baseline(_make_baseline(wall_clock_total_s=65.0, top_20_kernels=top20_base))
    # 11% wall-clock improvement (65 → 57.85)
    post = mod.parse_baseline(_make_baseline(wall_clock_total_s=57.85, top_20_kernels=top20_post))
    result = mod.run_iter5_gate(baseline, post)
    assert result["verdict"] == "FAIL", result
    assert result["regression_guard"] == "FAIL"
    assert result["wall_clock_gate"] == "PASS"   # wall-clock gate would pass alone
    assert len(result["regressions"]) >= 1
    assert result["regressions"][0]["name"] == "cutlass_80_wmma_s161616gemm"
    assert result["regressions"][0]["regression_pct"] == pytest.approx(12.0, abs=0.5)


def test_missing_baseline_field_graceful_error() -> None:
    """Malformed JSON missing top_20_kernels → raises ValueError (not KeyError)."""
    mod = _load_gate_module()
    bad_data: dict[str, Any] = {
        "iter": 5,
        "wall_clock_total_s": 65.0,
        # top_20_kernels intentionally omitted
    }
    with pytest.raises(ValueError, match="top_20_kernels"):
        mod.parse_baseline(bad_data)


def test_legacy_shape_parses() -> None:
    """JSON without explicit stage_2.ran/wall_clock_s is still parseable.

    Legacy rule: ran=True if wall_clock_s present and >0; ran=False if absent/0.
    """
    mod = _load_gate_module()
    # Legacy: stage_2 only has wall_clock_s (no explicit 'ran')
    data_with_wc = _make_baseline(include_stage2_ran=False)
    data_with_wc["segments"]["stage_2"]["wall_clock_s"] = 8.0
    parsed = mod.parse_baseline(data_with_wc)
    assert parsed["segments"]["stage_2"]["ran"] is True

    # Legacy: stage_2 has wall_clock_s == 0.0 → ran=False
    data_zero = _make_baseline(include_stage2_ran=False)
    data_zero["segments"]["stage_2"]["wall_clock_s"] = 0.0
    parsed_zero = mod.parse_baseline(data_zero)
    assert parsed_zero["segments"]["stage_2"]["ran"] is False

    # Legacy: stage_2 has no wall_clock_s at all → ran=False
    data_absent = _make_baseline(include_stage2_ran=False)
    data_absent["segments"]["stage_2"].pop("wall_clock_s", None)
    parsed_absent = mod.parse_baseline(data_absent)
    assert parsed_absent["segments"]["stage_2"]["ran"] is False


def test_explicit_schema_parses() -> None:
    """Full v2 schema with explicit stage_2.ran / stage_2.wall_clock_s parses without coercion."""
    mod = _load_gate_module()
    # Explicit schema: stage_2.ran=True, wall_clock_s=7.5
    data = _make_baseline(include_stage2_ran=True)
    data["segments"]["stage_2"]["ran"] = True
    data["segments"]["stage_2"]["wall_clock_s"] = 7.5
    parsed = mod.parse_baseline(data)
    assert parsed["segments"]["stage_2"]["ran"] is True
    assert parsed["segments"]["stage_2"]["wall_clock_s"] == pytest.approx(7.5)

    # Explicit schema: stage_2.ran=False, wall_clock_s=null
    data_no_s2 = _make_baseline(include_stage2_ran=True)
    data_no_s2["segments"]["stage_2"]["ran"] = False
    data_no_s2["segments"]["stage_2"]["wall_clock_s"] = None
    parsed_no = mod.parse_baseline(data_no_s2)
    assert parsed_no["segments"]["stage_2"]["ran"] is False
    assert parsed_no["segments"]["stage_2"]["wall_clock_s"] is None


def test_cached_count_reconciles_against_top_20() -> None:
    """If sm121_count_top_10 disagrees with count from top_20_kernels[0:10], gate raises."""
    mod = _load_gate_module()
    top20 = [
        _make_kernel("nvjet_sm121_bf16_s16816gemm_128x256", 5_000_000),
        _make_kernel("cutlass_80_wmma_s161616gemm", 3_000_000),
        _make_kernel("sm80_xmma_fprop_implicit_gemm", 800_000),
    ]
    # Claim 3 sm121 kernels but only 1 present in top-10 → mismatch
    data = _make_baseline(top_20_kernels=top20, sm121_count_top_10=3)
    with pytest.raises(ValueError, match="sm121_count_top_10 mismatch"):
        mod.parse_baseline(data)

    # Correct count (1 sm121 kernel in top-10) → no error
    data_ok = _make_baseline(top_20_kernels=top20, sm121_count_top_10=1)
    parsed = mod.parse_baseline(data_ok)
    assert parsed is not None


def test_segment_extraction_from_events() -> None:
    """extract_segment_durations_from_events handles real monkey-patch event patterns.

    Validates:
    - Simple per-block events sum correctly to wall_clock_s.
    - The two DiffusionStage invocations (named "stage_1" and "stage_2" by the
      harness patch) produce separate, non-zero segment durations.
    - Unknown segment names are silently ignored.
    - VideoUpsampler split (encoder + upsampler emitted as separate events) sums
      correctly per sub-segment.
    - stage_2.ran and stage_2.wall_clock_s are both non-null when stage_2 event
      is present (verifies plan D2 acceptance criterion).
    """
    mod = _load_gate_module()

    # Synthetic events as the monkey-patch wrapper would emit them.
    events: list[dict[str, Any]] = [
        {"name": "prompt_encoder",           "cpu_time_s": 0.45},
        {"name": "image_conditioner",        "cpu_time_s": 0.12},
        {"name": "stage_1",                  "cpu_time_s": 21.3},
        {"name": "video_upsampler_encoder",  "cpu_time_s": 5.5},
        {"name": "video_upsampler_upsampler","cpu_time_s": 5.5},
        {"name": "stage_2",                  "cpu_time_s": 8.7},   # D2: must be non-null
        {"name": "video_decoder",            "cpu_time_s": 6.8},
        {"name": "audio_decoder",            "cpu_time_s": 1.9},
        # Unknown names are silently ignored.
        {"name": "some_internal_hook",       "cpu_time_s": 99.0},
        {"name": "",                         "cpu_time_s": 1.0},
    ]

    durations = mod.extract_segment_durations_from_events(events)

    # All eight canonical segments are present.
    for seg_name in mod.SEGMENT_NAMES:
        assert seg_name in durations, f"Missing segment: {seg_name}"

    # Check individual values.
    assert durations["prompt_encoder"]           == pytest.approx(0.45)
    assert durations["image_conditioner"]        == pytest.approx(0.12)
    assert durations["stage_1"]                  == pytest.approx(21.3)
    assert durations["video_upsampler_encoder"]  == pytest.approx(5.5)
    assert durations["video_upsampler_upsampler"]== pytest.approx(5.5)
    assert durations["stage_2"]                  == pytest.approx(8.7)
    assert durations["video_decoder"]            == pytest.approx(6.8)
    assert durations["audio_decoder"]            == pytest.approx(1.9)

    # Unknown events must NOT appear in the result.
    assert "some_internal_hook" not in durations
    assert "" not in durations

    # Plan D2 acceptance: stage_2 is a positive float → ran=True can be set.
    stage_2_wall = durations.get("stage_2")
    assert stage_2_wall is not None, "stage_2.wall_clock_s must not be None on the run of record (plan D2)"
    assert stage_2_wall > 0.0, "stage_2.wall_clock_s must be a positive float on the run of record (plan D2)"

    # Multiple events for same segment accumulate (e.g. if block called twice unexpectedly).
    double_events: list[dict[str, Any]] = [
        {"name": "stage_2", "cpu_time_s": 4.0},
        {"name": "stage_2", "cpu_time_s": 4.0},
    ]
    double_durations = mod.extract_segment_durations_from_events(double_events)
    assert double_durations["stage_2"] == pytest.approx(8.0)
