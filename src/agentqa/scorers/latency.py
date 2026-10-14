"""Latency scorer: gate on per-case wall-clock latency."""
from __future__ import annotations

from ..core import Case, Score, Trajectory

__all__ = ["latency_budget"]


def latency_budget(case: Case, traj: Trajectory) -> Score:
    """Fail when total_latency_ms exceeds `max_latency_ms` (from case.metadata).

    Cases without the metadata are skipped (always pass).
    """
    cap = (case.metadata or {}).get("max_latency_ms")
    if cap is None:
        return Score(
            key="latency_budget",
            value=1.0,
            passed=True,
            detail="no max_latency_ms declared",
        )
    actual = float(traj.total_latency_ms)
    if actual <= float(cap):
        return Score(
            key="latency_budget",
            value=1.0,
            passed=True,
            detail=f"{actual:.1f} ms ≤ {cap} ms",
        )
    return Score(
        key="latency_budget",
        value=0.0,
        passed=False,
        detail=f"{actual:.1f} ms > {cap} ms",
    )