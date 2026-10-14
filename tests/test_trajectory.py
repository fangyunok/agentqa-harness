"""Unit tests for Trajectory and Step."""
from agentqa.core import Step, Trajectory


def _build():
    return Trajectory(
        case_id="c1",
        steps=[
            Step(index=0, role="assistant", tool_calls=[{"name": "calc", "args": {"x": 1}}]),
            Step(index=1, role="tool", tool_results=[{"ok": True}]),
            Step(
                index=2,
                role="assistant",
                tool_calls=[{"name": "search", "args": {"q": "hi"}}],
                latency_ms=10.0,
                prompt_tokens=5,
                completion_tokens=3,
            ),
        ],
        final_output="answer",
        total_latency_ms=12.0,
        total_prompt_tokens=5,
        total_completion_tokens=3,
        tool_call_count=2,
        agent_name="t",
        agent_version="1",
    )


def test_tool_call_sequence():
    t = _build()
    assert t.tool_call_sequence() == ["calc", "search"]


def test_all_tool_calls():
    t = _build()
    assert len(t.all_tool_calls) == 2
    assert t.all_tool_calls[1]["args"]["q"] == "hi"


def test_digest_is_stable():
    t1 = _build()
    t2 = _build()
    assert t1.digest() == t2.digest()
    # Mutate content -> digest changes
    t2.final_output = "different"
    assert t1.digest() != t2.digest()


def test_failed_factory():
    t = Trajectory.failed(case_id="c1", agent_name="x", agent_version="1", error="boom")
    assert t.error_summary == "boom"
    assert t.final_output == ""
    assert t.tool_call_count == 0
