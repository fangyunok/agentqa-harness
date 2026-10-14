"""Unit tests for tool-call scorers."""
from agentqa.core import Case, ExpectedToolCall, Step, Trajectory
from agentqa.scorers.tool import (
    tool_called_at_least_once,
    tool_called_with_args,
    tool_call_sequence,
    tool_efficiency,
)


def _traj(tool_calls):
    steps = [Step(index=0, role="assistant", tool_calls=[tc]) for tc in tool_calls]
    return Trajectory(
        case_id="c",
        steps=steps,
        final_output="",
        tool_call_count=len(tool_calls),
        agent_name="t",
        agent_version="1",
    )


def test_at_least_once_hits():
    c = Case(
        id="c",
        input="x",
        expected_tool_calls=[ExpectedToolCall(name="calc", args={}, min_count=1)],
    )
    t = _traj([{"name": "calc", "args": {}}])
    s = tool_called_at_least_once(c, t)
    assert s.passed is True


def test_at_least_once_min_count():
    c = Case(
        id="c",
        input="x",
        expected_tool_calls=[ExpectedToolCall(name="calc", args={}, min_count=3)],
    )
    t = _traj([{"name": "calc", "args": {}}, {"name": "calc", "args": {}}])
    assert tool_called_at_least_once(c, t).passed is False


def test_with_args_match():
    c = Case(
        id="c",
        input="x",
        expected_tool_calls=[ExpectedToolCall(name="calc", args={"expr": "1+1"})],
    )
    t = _traj([{"name": "calc", "args": {"expr": "1+1", "extra": 1}}])
    s = tool_called_with_args(c, t)
    assert s.passed is True


def test_with_args_mismatch():
    c = Case(
        id="c",
        input="x",
        expected_tool_calls=[ExpectedToolCall(name="calc", args={"expr": "1+1"})],
    )
    t = _traj([{"name": "calc", "args": {"expr": "2+2"}}])
    assert tool_called_with_args(c, t).passed is False


def test_sequence_ordering():
    c = Case(
        id="c",
        input="x",
        expected_tool_calls=[
            ExpectedToolCall(name="a", args={}, min_count=1),
            ExpectedToolCall(name="b", args={}, min_count=1, must_appear_before=["c"]),
            ExpectedToolCall(name="c", args={}, min_count=1),
        ],
    )
    good = _traj([{"name": "a", "args": {}}, {"name": "b", "args": {}}, {"name": "c", "args": {}}])
    bad = _traj([{"name": "a", "args": {}}, {"name": "c", "args": {}}, {"name": "b", "args": {}}])
    assert tool_call_sequence(c, good).passed is True
    assert tool_call_sequence(c, bad).passed is False


def test_efficiency_within_budget():
    c = Case(
        id="c",
        input="x",
        expected_tool_calls=[ExpectedToolCall(name="a", args={})],
        metadata={"max_calls": 2},
    )
    t = _traj([{"name": "a", "args": {}}, {"name": "a", "args": {}}])
    assert tool_efficiency(c, t).passed is True
    t2 = _traj([{"name": "a", "args": {}}] * 5)
    assert tool_efficiency(c, t2).passed is False
