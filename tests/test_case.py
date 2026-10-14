"""Unit tests for the Case data model."""
from agentqa.core import Case, ExpectedFinal, ExpectedToolCall


def test_minimal_case():
    c = Case(id="x", input="hi")
    assert c.expected_tool_calls == []
    assert c.scoring == []
    assert c.timeout_ms == 30_000
    assert c.expected_final.contains == []


def test_full_case_round_trip():
    raw = {
        "id": "t1",
        "input": "ping",
        "expected_tool_calls": [
            {"name": "calc", "args": {"x": 1}, "min_count": 1, "max_count": 2}
        ],
        "expected_final": {"contains": ["ok"], "not_contains": ["bad"], "matches_regex": r"^ok$"},
        "scoring": ["final_contains", "tool_called_at_least_once"],
        "tags": ["t"],
        "timeout_ms": 1000,
        "metadata": {"max_calls": 2},
    }
    c = Case.model_validate(raw)
    assert c.expected_tool_calls[0].name == "calc"
    assert c.expected_final.matches_regex == r"^ok$"
    again = Case.model_validate_json(c.model_dump_json())
    assert again.id == c.id


def test_invalid_regex_rejected():
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        Case(id="x", input="y", expected_final=ExpectedFinal(matches_regex="[invalid"))
