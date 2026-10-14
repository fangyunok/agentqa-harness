"""Tests for the trajectory-shape scorers."""
from __future__ import annotations

from agentqa.core import Case, ExpectedFinal, Step, Trajectory
from agentqa.scorers.trajectory import (
    trajectory_error_rate,
    trajectory_repeated_tool,
    trajectory_step_count,
)


def _traj(steps: list[Step], **kw: object) -> Trajectory:
    return Trajectory(
        case_id="x",
        steps=steps,
        final_output="OK",
        agent_name="t",
        agent_version="1",
        **kw,
    )


def _step(i: int, tool_name: str | None = None, error: str | None = None) -> Step:
    tcs = [{"name": tool_name, "args": {}}] if tool_name else []
    return Step(index=i, role="assistant", tool_calls=tcs, error=error)


def _case(meta: dict[str, object] | None = None) -> Case:
    return Case(
        id="x",
        input="x",
        expected_final=ExpectedFinal(),
        scoring=[],
        metadata=meta or {},
    )


def test_trajectory_step_count_passes_under_max() -> None:
    case = _case({"max_steps": 3})
    traj = _traj([_step(0), _step(1, "foo")])
    s = trajectory_step_count(case, traj)
    assert s.passed is True
    assert "2 steps" in s.detail


def test_trajectory_step_count_fails_over_max() -> None:
    case = _case({"max_steps": 2})
    traj = _traj([_step(0), _step(1), _step(2, "foo")])
    s = trajectory_step_count(case, traj)
    assert s.passed is False
    assert "3 steps" in s.detail


def test_trajectory_step_count_skips_without_metadata() -> None:
    case = _case()
    traj = _traj([_step(0)] * 50)
    s = trajectory_step_count(case, traj)
    assert s.passed is True
    assert "no max_steps" in s.detail


def test_trajectory_repeated_tool_passes_when_repeats_within_tolerance() -> None:
    case = _case({"max_repeat": 3})
    traj = _traj([_step(0, "a"), _step(1, "a"), _step(2, "b"), _step(3, "c")])
    s = trajectory_repeated_tool(case, traj)
    assert s.passed is True


def test_trajectory_repeated_tool_fails_when_one_tool_dominates() -> None:
    case = _case({"max_repeat": 3})
    traj = _traj([_step(0, "a"), _step(1, "a"), _step(2, "a"), _step(3, "a"), _step(4, "a")])
    s = trajectory_repeated_tool(case, traj)
    assert s.passed is False
    assert "a" in s.detail


def test_trajectory_repeated_tool_skips_when_no_calls() -> None:
    case = _case()
    traj = _traj([_step(0)])
    s = trajectory_repeated_tool(case, traj)
    assert s.passed is True
    assert "no tool calls" in s.detail


def test_trajectory_error_rate_zero_tolerance() -> None:
    case = _case({"max_error_rate": 0.0})
    traj = _traj([_step(0), _step(1, error="boom")])
    s = trajectory_error_rate(case, traj)
    assert s.passed is False
    assert "50%" in s.detail


def test_trajectory_error_rate_loose_tolerance() -> None:
    case = _case({"max_error_rate": 0.5})
    traj = _traj([_step(0, error="x"), _step(1), _step(2), _step(3)])
    s = trajectory_error_rate(case, traj)
    assert s.passed is True
    assert "25%" in s.detail


def test_trajectory_error_rate_loose_tolerance_still_fails_above() -> None:
    case = _case({"max_error_rate": 0.5})
    traj = _traj([_step(0, error="x"), _step(1, error="x"), _step(2)])
    s = trajectory_error_rate(case, traj)
    assert s.passed is False


def test_trajectory_error_rate_records_top_level_error_summary() -> None:
    case = _case({"max_error_rate": 0.0})
    traj = _traj([], error_summary="top")
    assert trajectory_error_rate(case, traj).passed is False