"""End-to-end runner tests."""
import asyncio
import json
from pathlib import Path

import pytest

from agentqa.adapters.function import ReferenceAgent
from agentqa.core import Case, ExpectedFinal, ExpectedToolCall
from agentqa.runner import load_cases, run_suite, write_report

DATA = Path(__file__).resolve().parent.parent / "data" / "cases"


def test_load_cases_from_dir():
    cases = load_cases(DATA)
    assert len(cases) >= 5
    assert {c.tags[0] for c in cases if c.tags} >= {"tool_use", "rag_qa", "planning"}


def test_deterministic_agent_passes_everything():
    report = asyncio.run(
        run_suite(DATA, ReferenceAgent.deterministic(), progress=False)
    )
    assert report.summary["pass_rate"] == 1.0
    assert report.summary["case_count"] == len(load_cases(DATA))


def test_flaky_agent_fails_some():
    report = asyncio.run(
        run_suite(DATA, ReferenceAgent.flaky(seed=7, miss_rate=0.5), progress=False)
    )
    # At least one tool-calling scorer should be below 100%
    scorers = report.summary["scorers"]
    tool_scorers = ["tool_called_at_least_once", "tool_called_with_args"]
    tool_pass = [scorers[s]["pass_rate"] for s in tool_scorers if s in scorers]
    assert any(p < 1.0 for p in tool_pass), "flaky agent should drop at least one tool call"
    assert report.summary["pass_rate"] < 1.0


def test_write_report_round_trip(tmp_path: Path):
    report = asyncio.run(run_suite(DATA, ReferenceAgent.deterministic(), progress=False))
    out = write_report(report, tmp_path / "r.json")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["summary"]["pass_rate"] == 1.0
    assert "run_id" in payload


def test_case_filter_only_runs_named():
    report = asyncio.run(
        run_suite(
            DATA,
            ReferenceAgent.deterministic(),
            case_filter=["calc_001"],
            progress=False,
        )
    )
    assert report.summary["case_count"] == 1
    assert report.cases[0].case_id == "calc_001"


def test_unknown_scorer_raises():
    bad_case = Case(
        id="bad",
        input="x",
        expected_final=ExpectedFinal(contains=["ok"]),
        scoring=["does_not_exist"],
    )
    from agentqa.scorers.base import default_registry
    reg = default_registry()
    with pytest.raises(KeyError):
        reg.run(bad_case, None)  # type: ignore[arg-type]
