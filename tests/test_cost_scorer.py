"""Tests for the cost scorer."""
from __future__ import annotations

from agentqa.core import Case, ExpectedFinal, Trajectory
from agentqa.scorers.cost import cost_budget


def _traj(prompt: int, completion: int) -> Trajectory:
    return Trajectory(
        case_id="x",
        steps=[],
        final_output="OK",
        agent_name="t",
        agent_version="1",
        total_prompt_tokens=prompt,
        total_completion_tokens=completion,
    )


def test_cost_budget_passes_under_cap() -> None:
    case = Case(id="x", input="x", expected_final=ExpectedFinal(), scoring=[], metadata={"max_tokens": 100})
    s = cost_budget(case, _traj(40, 30))
    assert s.passed is True
    assert "70 tokens" in s.detail


def test_cost_budget_fails_over_cap() -> None:
    case = Case(id="x", input="x", expected_final=ExpectedFinal(), scoring=[], metadata={"max_tokens": 50})
    s = cost_budget(case, _traj(40, 30))
    assert s.passed is False


def test_cost_budget_skips_without_metadata() -> None:
    case = Case(id="x", input="x", expected_final=ExpectedFinal(), scoring=[])
    s = cost_budget(case, _traj(1_000_000, 1_000_000))
    assert s.passed is True
    assert "no max_tokens" in s.detail