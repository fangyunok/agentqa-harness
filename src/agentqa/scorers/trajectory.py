"""Trajectory-shape scorers: count of steps, repeated tools, error steps.

These don't care about *correctness* (that's rule/tool scorers); they expose
structural properties that often correlate with regressions.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from ..core import Case, Score, Trajectory

__all__ = [
    "trajectory_step_count",
    "trajectory_repeated_tool",
    "trajectory_error_rate",
]


def trajectory_step_count(case: Case, traj: Trajectory) -> Score:
    """Fail when total steps exceed the case's `max_steps` (in metadata).

    Cases that don't set it are skipped (always pass).
    """
    max_steps = (case.metadata or {}).get("max_steps")
    if max_steps is None:
        return Score(
            key="trajectory_step_count",
            value=1.0,
            passed=True,
            detail="no max_steps declared",
        )
    actual = len(traj.steps)
    if actual <= int(max_steps):
        return Score(
            key="trajectory_step_count",
            value=1.0,
            passed=True,
            detail=f"{actual} steps ≤ {max_steps}",
        )
    return Score(
        key="trajectory_step_count",
        value=0.0,
        passed=False,
        detail=f"{actual} steps > {max_steps}",
    )


def trajectory_repeated_tool(case: Case, traj: Trajectory) -> Score:
    """Fail if the same tool name is called repeatedly more than `max_repeat`.

    `max_repeat` is read from case.metadata (default 4 when no key is declared
    we still check, but with a higher tolerance to avoid noise).
    """
    max_repeat = (case.metadata or {}).get("max_repeat", 4)
    seq = [tc.get("name", "<unknown>") for tc in traj.all_tool_calls]
    if not seq:
        return Score(
            key="trajectory_repeated_tool",
            value=1.0,
            passed=True,
            detail="no tool calls",
        )
    counts = Counter(seq)
    worst_name, worst_count = max(counts.items(), key=lambda kv: kv[1])
    if worst_count <= int(max_repeat):
        return Score(
            key="trajectory_repeated_tool",
            value=1.0,
            passed=True,
            detail=f"max repeat {worst_count} ({worst_name}) ≤ {max_repeat}",
        )
    return Score(
        key="trajectory_repeated_tool",
        value=0.0,
        passed=False,
        detail=f"{worst_name} called {worst_count}x > {max_repeat}",
    )


def trajectory_error_rate(case: Case, traj: Trajectory) -> Score:
    """Fail when the share of steps with an error exceeds `max_error_rate`.

    `max_error_rate` from case.metadata (default 0.0, i.e. zero tolerance).
    The trajectory-level `error_summary` is also counted as a single error.
    """
    max_rate = float((case.metadata or {}).get("max_error_rate", 0.0))
    if not traj.steps:
        rate = 1.0 if traj.error_summary else 0.0
    else:
        bad = sum(1 for s in traj.steps if s.error)
        rate = bad / len(traj.steps)
    if traj.error_summary and not traj.steps:
        rate = max(rate, 1.0)
    if rate <= max_rate:
        return Score(
            key="trajectory_error_rate",
            value=1.0 - rate,
            passed=True,
            detail=f"error rate {rate:.0%} ≤ {max_rate:.0%}",
        )
    return Score(
        key="trajectory_error_rate",
        value=1.0 - rate,
        passed=False,
        detail=f"error rate {rate:.0%} > {max_rate:.0%}",
    )


def _unused(_: Any) -> None:  # pragma: no cover
    pass