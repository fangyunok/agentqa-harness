"""Unit tests for rule-based scorers."""
from agentqa.core import Case, ExpectedFinal, Step, Trajectory
from agentqa.scorers.rule import (
    final_contains,
    final_json_schema,
    final_matches_regex,
    final_not_contains,
)


def _traj(output: str) -> Trajectory:
    return Trajectory(
        case_id="c",
        steps=[],
        final_output=output,
        agent_name="t",
        agent_version="1",
    )


def test_final_contains_all_present():
    c = Case(id="c", input="x", expected_final=ExpectedFinal(contains=["a", "b"]))
    s = final_contains(c, _traj("a and b together"))
    assert s.passed is True
    assert s.value == 1.0


def test_final_contains_missing():
    c = Case(id="c", input="x", expected_final=ExpectedFinal(contains=["a", "missing"]))
    s = final_contains(c, _traj("a only"))
    assert s.passed is False
    assert "missing" in s.detail


def test_final_not_contains_violated():
    c = Case(id="c", input="x", expected_final=ExpectedFinal(not_contains=["bad"]))
    s = final_not_contains(c, _traj("this is bad"))
    assert s.passed is False


def test_final_matches_regex_hit():
    c = Case(id="c", input="x", expected_final=ExpectedFinal(matches_regex=r"order #\d+"))
    assert final_matches_regex(c, _traj("your order #42")).passed is True
    assert final_matches_regex(c, _traj("your order xyz")).passed is False


def test_final_json_schema_conforming():
    c = Case(
        id="c",
        input="x",
        expected_final=ExpectedFinal(
            json_schema={"type": "object", "required": ["city", "days"], "properties": {"city": {"type": "string"}, "days": {"type": "number"}}}
        ),
    )
    assert final_json_schema(c, _traj('{"city": "Kyoto", "days": 3}')).passed is True
    assert final_json_schema(c, _traj('{"city": "Kyoto"}')).passed is False
    assert final_json_schema(c, _traj("not json")).passed is False
