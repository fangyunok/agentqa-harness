"""Tests for compare_reports + render_markdown."""
from __future__ import annotations

from agentqa.compare import compare_reports, render_markdown
from agentqa.core import CaseScore, Score


def _cs(case_id: str, passed: bool, scorer: str = "x") -> CaseScore:
    return CaseScore(
        case_id=case_id,
        scores=[Score(key=scorer, value=1.0 if passed else 0.0, passed=passed)],
        aggregate=1.0 if passed else 0.0,
        passed=passed,
        trajectory_digest="d",
        agent_name="a",
        agent_version="1",
    )


def test_compare_reports_detects_regression_on_common_cases() -> None:
    baseline = [_cs(f"c{i}", True) for i in range(8)]
    candidate = [_cs(f"c{i}", False) for i in range(8)]
    cmp = compare_reports(
        baseline_cases=baseline,
        candidate_cases=candidate,
        baseline_label="b",
        candidate_label="c",
        n_resamples=1000,
        seed=0,
    )
    assert cmp.n_cases == 8
    assert cmp.candidate_pass_rate == 0.0
    assert sorted(cmp.flipped_to_fail) == sorted(f"c{i}" for i in range(8))
    assert cmp.flipped_to_pass == []
    # The x scorer should be marked as regressed (CI excludes zero, diff<0).
    row = next(s for s in cmp.scorers if s.scorer_key == "x")
    assert row.diff < 0
    assert row.significant is True
    assert row.verdict() == "regressed"


def test_compare_reports_no_change_when_identical() -> None:
    v = [_cs(f"c{i}", True) for i in range(8)]
    cmp = compare_reports(
        baseline_cases=v,
        candidate_cases=v,
        baseline_label="b",
        candidate_label="c",
        n_resamples=200,
        seed=0,
    )
    assert cmp.diff == 0.0
    assert cmp.significant is False
    row = next(s for s in cmp.scorers if s.scorer_key == "x")
    assert row.significant is False
    assert row.verdict() == "no-change"


def test_compare_reports_handles_only_in_baseline() -> None:
    baseline = [_cs("c1", True), _cs("c2", True)]
    candidate = [_cs("c1", True)]
    cmp = compare_reports(
        baseline_cases=baseline,
        candidate_cases=candidate,
        baseline_label="b",
        candidate_label="c",
        n_resamples=100,
        seed=0,
    )
    assert cmp.n_cases == 1
    assert any("only in baseline" in n for n in cmp.notes)


def test_scorer_pairs_require_both_case_id_and_key() -> None:
    # Both reports use x twice, but only b has an x score on both sides.
    cmp = compare_reports(
        [_cs("a", True), _cs("b", False), _cs("c", True, "y")],
        [_cs("c", False), _cs("a", True, "y"), _cs("b", False)],
        baseline_label="b",
        candidate_label="c",
    )
    assert cmp.n_cases == 3
    assert [row.scorer_key for row in cmp.scorers] == ["x"]
    row = cmp.scorers[0]
    assert row.n_pairs == 1
    assert row.baseline_pass_rate == row.candidate_pass_rate == 0.0
    assert row.diff == row.ci_low == row.ci_high == 0.0
    assert row.verdict() == "no-change"
    assert any(note.startswith("x: excluded 2 unpaired") for note in cmp.notes)
    assert any(note.startswith("y: excluded 2 unpaired") for note in cmp.notes)
    assert "| `x` | 1 |" in render_markdown(cmp)


def test_scorer_keeps_later_pair_when_candidate_omits_early_score() -> None:
    cmp = compare_reports(
        [_cs("a", False), _cs("b", True)],
        [_cs("a", False, "y"), _cs("b", False)],
        baseline_label="b",
        candidate_label="c",
    )
    assert len(cmp.scorers) == 1
    row = cmp.scorers[0]
    assert row.scorer_key == "x"
    assert row.n_pairs == 1
    assert row.diff == -1.0
    assert row.verdict() == "regressed"


def test_render_markdown_contains_table_and_verdict() -> None:
    baseline = [_cs("c1", True), _cs("c2", False)]
    candidate = [_cs("c1", False), _cs("c2", True)]
    cmp = compare_reports(
        baseline_cases=baseline,
        candidate_cases=candidate,
        baseline_label="b",
        candidate_label="c",
        n_resamples=100,
        seed=0,
    )
    md = render_markdown(cmp)
    assert "# Agent run comparison" in md
    assert "| `x`" in md  # per-scorer table row
    assert "Flipped to fail" in md
    assert "Newly passing" in md
