"""Pure-Python iter-5 gate helpers (no torch/cuda imports).

Split out from ``profile_distilled_iter5.py`` so the unit tests
(``test_iter5_profile_gate.py``) can exercise the gate logic on CPU-only hosts.

Gate rules (iter-5):
- PASS if ANY of:
    (a) At least one of the top-3 baseline kernels drops >=15% in self_cuda_us, OR
    (b) wall_clock_total_s drops >=10%.
- FAIL if ANY top-10 baseline kernel worsens by >10% (regression guard dominates
  even when other gates would pass).
- New kernels not present in baseline are treated neutrally (no comparison).
- Reconciliation: if sm121_count_top_10 (cached root field) disagrees with the count
  derived from top_20_kernels[0:10], raises ValueError before gate evaluation.

Segment extraction (``extract_segment_durations_from_events``):
  Given a list of timing event dicts produced by the harness's monkey-patch
  instrumentation, returns a ``{segment_name: wall_clock_s}`` mapping.  Each dict
  must have keys ``"name"`` (str) and ``"cpu_time_s"`` (float).  The two
  ``DiffusionStage`` invocations are disambiguated by call-order in the monkey-patch
  before events reach this function: the harness emits events named ``"stage_1"`` and
  ``"stage_2"`` directly.  Unknown segment names are silently ignored.
"""

from __future__ import annotations

from typing import Any

SM121_PATTERN = "nvjet_sm121"
CUTLASS_80_PATTERN = "cutlass_80_"
FLASH_ATTN_PATTERN = "flash_attn"

# Canonical segment ordering -- matches the plan schema.
SEGMENT_NAMES: tuple[str, ...] = (
    "prompt_encoder",
    "image_conditioner",
    "stage_1",
    "video_upsampler_encoder",
    "video_upsampler_upsampler",
    "stage_2",
    "video_decoder",
    "audio_decoder",
)


# ---------------------------------------------------------------------------
# Segment extraction helper (CPU-safe; fully testable without CUDA)
# ---------------------------------------------------------------------------


def extract_segment_durations_from_events(
    events: list[dict[str, Any]],
) -> dict[str, float]:
    """Return ``{segment_name: wall_clock_s}`` from a list of timing event dicts.

    Each event dict must have:
      - ``"name"`` (str): segment label as emitted by the harness monkey-patches.
        Must be one of :data:`SEGMENT_NAMES`; others are silently ignored.
      - ``"cpu_time_s"`` (float): elapsed wall-clock seconds for that invocation.

    Multiple events with the same name are summed.  Missing segments are absent from
    the output (callers should use ``.get(name, 0.0)``).

    The harness is responsible for naming ``DiffusionStage`` invocations
    ``"stage_1"`` and ``"stage_2"`` respectively (via call-count tracking in the
    monkey-patch wrapper) before the events are passed to this function.
    """
    valid = set(SEGMENT_NAMES)
    result: dict[str, float] = {}
    for ev in events:
        name: str = ev.get("name", "")
        if name not in valid:
            continue
        cpu_time_s: float = float(ev.get("cpu_time_s", 0.0))
        result[name] = result.get(name, 0.0) + cpu_time_s
    return result


# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------


def parse_baseline(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalise a ``baseline.json`` dict.

    Raises :exc:`ValueError` on missing load-bearing fields.
    Coerces legacy shapes (``stage_2`` without explicit ``ran``/``wall_clock_s``).
    Reconciles cached count fields against ``top_20_kernels[0:10]``.

    Returns the normalised dict (may be the same object with in-place coercions).
    """
    # --- required root fields ------------------------------------------------
    required = ("top_20_kernels", "wall_clock_total_s")
    for field_name in required:
        if field_name not in data:
            msg = (
                f"baseline.json is missing required field '{field_name}'. "
                "Re-capture the baseline with profile_distilled_iter5.py."
            )
            raise ValueError(msg)

    top20: list[dict[str, Any]] = data["top_20_kernels"]

    # --- reconcile cached count fields against top_20_kernels[0:10] ---------
    top10 = top20[:10]

    def _count_prefix(kernels: list[dict[str, Any]], prefix: str) -> int:
        return sum(1 for k in kernels if prefix in k["name"])

    if "sm121_count_top_10" in data:
        computed_sm121 = _count_prefix(top10, SM121_PATTERN)
        cached_sm121: int = data["sm121_count_top_10"]
        if cached_sm121 != computed_sm121:
            msg = (
                f"sm121_count_top_10 mismatch: cached={cached_sm121}, "
                f"computed from top_20_kernels[0:10]={computed_sm121}. "
                "Baseline is corrupt -- gate aborts with an error and forces re-capture."
            )
            raise ValueError(msg)

    # --- coerce legacy stage_2 shape -----------------------------------------
    segments: dict[str, Any] = data.get("segments", {})
    stage2: dict[str, Any] = segments.get("stage_2", {})
    if stage2:
        if "ran" not in stage2:
            wc = stage2.get("wall_clock_s")
            stage2["ran"] = wc is not None and wc > 0.0
        if "wall_clock_s" not in stage2:
            stage2["wall_clock_s"] = None
        segments["stage_2"] = stage2

    return data


# ---------------------------------------------------------------------------
# Gate logic
# ---------------------------------------------------------------------------


def run_iter5_gate(
    baseline: dict[str, Any],
    post: dict[str, Any],
) -> dict[str, Any]:
    """Compare ``post`` baseline dict against ``baseline`` and return verdict.

    Both dicts must already have been normalised through :func:`parse_baseline`.

    Returns a dict with keys:
      - ``verdict``: "PASS" | "FAIL"
      - ``wall_clock_gate``: "PASS" | "FAIL"
      - ``wall_clock_drop_pct``: float
      - ``top3_kernel_gate``: "PASS" | "FAIL"
      - ``top3_drops``: list of per-kernel drop info
      - ``regression_guard``: "PASS" | "FAIL"
      - ``regressions``: list of regression dicts
      - ``reason``: human-readable summary
    """
    base_wall: float = baseline["wall_clock_total_s"]
    post_wall: float = post.get("wall_clock_total_s", base_wall)

    wall_drop_pct = 100.0 * (base_wall - post_wall) / base_wall if base_wall > 0.0 else 0.0
    wall_gate_pass = wall_drop_pct >= 10.0

    # --- top-3 kernel gate ---------------------------------------------------
    base_top20: list[dict[str, Any]] = baseline["top_20_kernels"]
    post_top20: list[dict[str, Any]] = post.get("top_20_kernels", [])
    post_by_name: dict[str, dict[str, Any]] = {k["name"]: k for k in post_top20}

    top3_drops: list[dict[str, Any]] = []
    top3_pass_count = 0
    for base_k in base_top20[:3]:
        nm = base_k["name"]
        base_us: int = base_k["self_cuda_us"]
        post_k = post_by_name.get(nm)
        if post_k is None:
            top3_drops.append({"name": nm, "status": "not_in_post", "drop_pct": None})
            continue
        post_us: int = post_k["self_cuda_us"]
        drop_pct = 100.0 * (base_us - post_us) / base_us if base_us > 0 else 0.0
        top3_drops.append({"name": nm, "drop_pct": round(drop_pct, 2), "base_us": base_us, "post_us": post_us})
        if drop_pct >= 15.0:
            top3_pass_count += 1

    top3_gate_pass = top3_pass_count >= 1

    # --- regression guard (top-10 baseline kernels) --------------------------
    regressions: list[dict[str, Any]] = []
    for base_k in base_top20[:10]:
        nm = base_k["name"]
        base_us = base_k["self_cuda_us"]
        post_k = post_by_name.get(nm)
        if post_k is None:
            continue
        if base_us <= 0:
            continue
        post_us = post_k["self_cuda_us"]
        delta_pct = 100.0 * (post_us - base_us) / base_us
        if delta_pct > 10.0:
            regressions.append(
                {
                    "name": nm,
                    "base_us": base_us,
                    "post_us": post_us,
                    "regression_pct": round(delta_pct, 2),
                }
            )

    regression_pass = len(regressions) == 0

    # --- overall verdict -----------------------------------------------------
    improvement_pass = wall_gate_pass or top3_gate_pass
    verdict_pass = improvement_pass and regression_pass

    reason_parts: list[str] = []
    if not regression_pass:
        reason_parts.append(f"regression in {len(regressions)} kernel(s) >10%")
    if not improvement_pass:
        reason_parts.append(
            f"no gate met: wall_clock drop={wall_drop_pct:.1f}% (<10%), "
            f"top3 kernels with >=15% drop={top3_pass_count}/3"
        )
    reason = "; ".join(reason_parts) if reason_parts else "all gates satisfied"

    return {
        "verdict": "PASS" if verdict_pass else "FAIL",
        "wall_clock_drop_pct": round(wall_drop_pct, 2),
        "wall_clock_gate": "PASS" if wall_gate_pass else "FAIL",
        "top3_kernel_gate": "PASS" if top3_gate_pass else "FAIL",
        "top3_drops": top3_drops,
        "regression_guard": "PASS" if regression_pass else "FAIL",
        "regressions": regressions,
        "reason": reason,
    }
