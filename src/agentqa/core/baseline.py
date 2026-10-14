"""Baseline + comparison models for golden-set regression.

A baseline pins the per-case scorers of a known-good run so that subsequent
candidate runs can be diffed against it with paired bootstrap CIs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class BaselineCaseScore(BaseModel):
    """One case's score as recorded in the baseline file."""

    case_id: str
    passed: bool
    aggregate: float
    # Per-scorer pass status (key -> bool) and value (key -> float).
    # Storing both lets us compute per-scorer regression without re-running.
    scorer_passed: dict[str, bool] = Field(default_factory=dict)
    scorer_value: dict[str, float] = Field(default_factory=dict)
    trajectory_digest: str = ""
    tags: list[str] = Field(default_factory=list)


class GoldenBaseline(BaseModel):
    """A pinned, known-good run to compare against."""

    name: str  # e.g. "main@2026-10-14"
    agent_name: str
    agent_version: str
    created_at: str
    suite_path: str
    cases: list[BaselineCaseScore]
    summary: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_report(
        cls,
        report,  # RunReport, but we don't import to avoid cycles
        name: str,
        created_at: str,
    ) -> "GoldenBaseline":
        cases: list[BaselineCaseScore] = []
        for cs in report.cases:
            cases.append(
                BaselineCaseScore(
                    case_id=cs.case_id,
                    passed=cs.passed,
                    aggregate=cs.aggregate,
                    scorer_passed={s.key: bool(s.passed) for s in cs.scores},
                    scorer_value={s.key: float(s.value) for s in cs.scores},
                    trajectory_digest=cs.trajectory_digest,
                    tags=getattr(cs, "tags", []) or [],
                )
            )
        return cls(
            name=name,
            agent_name=report.agent_name,
            agent_version=report.agent_version,
            created_at=created_at,
            suite_path=report.suite_path,
            cases=cases,
            summary=report.summary,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "GoldenBaseline":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class ScorerComparison(BaseModel):
    """Per-scorer regression: baseline vs candidate with a paired bootstrap CI."""

    scorer_key: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    diff: float  # candidate - baseline
    ci_low: float
    ci_high: float
    n_pairs: int
    significant: bool  # CI does not cross zero

    def verdict(self) -> str:
        if not self.significant:
            return "no-change"
        if self.diff > 0:
            return "improved"
        return "regressed"


class RunComparison(BaseModel):
    """Full comparison between a baseline and a candidate run."""

    baseline_name: str
    candidate_name: str
    n_cases: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    diff: float
    ci_low: float
    ci_high: float
    significant: bool
    scorers: list[ScorerComparison] = Field(default_factory=list)
    # Cases where verdict flipped from pass to fail or vice versa
    flipped_to_fail: list[str] = Field(default_factory=list)
    flipped_to_pass: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)