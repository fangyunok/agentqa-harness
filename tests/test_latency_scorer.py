"""Tests for the latency scorer."""
from __future__ import annotations

from agentqa.core import Case, ExpectedFinal, Trajectory
from agentqa.scorers.latency import latency_budget


def _traj(ms: float) -> Trajectory:
    return Trajectory(
        case_id="x", steps=[], final_output="OK",
        agent_name="t", agent_version="1", total_latency_ms=ms,
    )


def test_latency_budget_passes_under_cap() -> None:
    case = Case(id="x", input="x", expected_final=ExpectedFinal(), scoring=[], metadata={"max_latency_ms": 200})
    s = latency_budget(case, _traj(120.0))
    assert s.passed is True


def test_latency_budget_fails_over_cap() -> None:
    case = Case(id="x", input="x", expected_final=ExpectedFinal(), scoring=[], metadata={"max_latency_ms": 100})
    s = latency_budget(case, _traj(150.0))
    assert s.passed is False


def test_latency_budget_skips_without_metadata() -> None:
    case = Case(id="x", input="x", expected_final=ExpectedFinal(), scoring=[])
    s = latency_budget(case, _traj(99999.0))
    assert s.passed is True
    assert "no max_latency_ms" in s.detail