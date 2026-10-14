"""Cost scorer: gate on token spend per case."""
from __future__ import annotations

from ..core import Case, Score, Trajectory

__all__ = ["cost_budget"]


def cost_budget(case: Case, traj: Trajectory) -> Score:
    """Fail when total tokens (prompt + completion) exceed `max_tokens`.

    `max_tokens` is read from case.metadata. Cases without the metadata are
    skipped (always pass).
    """
    max_tokens = (case.metadata or {}).get("max_tokens")
    if max_tokens is None:
        return Score(
            key="cost_budget",
            value=1.0,
            passed=True,
            detail="no max_tokens declared",
        )
    spent = int(traj.total_prompt_tokens) + int(traj.total_completion_tokens)
    cap = int(max_tokens)
    if spent <= cap:
        return Score(
            key="cost_budget",
            value=1.0,
            passed=True,
            detail=f"{spent} tokens ≤ {cap}",
        )
    return Score(
        key="cost_budget",
        value=0.0,
        passed=False,
        detail=f"{spent} tokens > {cap}",
    )