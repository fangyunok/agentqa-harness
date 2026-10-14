"""Tests for the LLM-as-judge scorer with a fake JudgeAdapter."""
from __future__ import annotations

from agentqa.core import Case, ExpectedFinal, Trajectory
from agentqa.scorers.judge import JudgeAdapter, build_rubric_prompt, llm_judge


class _FakeJudge:
    def __init__(self, text: str, fail: bool = False) -> None:
        self.text = text
        self.fail = fail
        self.prompts = []

    def complete(self, prompt: str, *, timeout_s: float = 30.0) -> str:
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("simulated outage")
        return self.text


def _traj() -> Trajectory:
    return Trajectory(
        case_id="x", steps=[], final_output="hello world",
        agent_name="t", agent_version="1",
    )


def _case() -> Case:
    return Case(
        id="x",
        input="Say hi",
        expected_final=ExpectedFinal(),
        scoring=[],
        metadata={"judge_rubric": "is it friendly?", "judge_threshold": 0.6},
    )


def test_llm_judge_passes_high_score() -> None:
    s = llm_judge(_case(), _traj(), judge=_FakeJudge('{"score": 5, "reason": "great"}'))
    assert s.passed is True
    assert abs(s.value - 1.0) < 1e-9


def test_llm_judge_fails_low_score() -> None:
    s = llm_judge(_case(), _traj(), judge=_FakeJudge('{"score": 1, "reason": "bad"}'))
    assert s.passed is False
    assert s.value == 0.0


def test_llm_judge_tolerates_prose_around_json() -> None:
    raw = 'Sure! ```json\n{"score": 4, "reason": "ok"}\n```'
    s = llm_judge(_case(), _traj(), judge=_FakeJudge(raw))
    assert s.passed is True


def test_llm_judge_skips_when_transport_fails() -> None:
    s = llm_judge(_case(), _traj(), judge=_FakeJudge("", fail=True))
    # SKIP, not FAIL — judge outage shouldn't fail the whole run.
    assert s.passed is True
    assert s.value == 0.0
    assert "judge unavailable" in s.detail


def test_build_rubric_prompt_includes_input_and_output() -> None:
    prompt = build_rubric_prompt(_case(), _traj(), "is it accurate?")
    assert "hello world" in prompt
    assert "Say hi" in prompt
    assert "is it accurate?" in prompt