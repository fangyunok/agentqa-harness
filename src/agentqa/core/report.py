"""RunReport: the full output of a single evaluation run."""
from __future__ import annotations

import statistics
import time
import uuid
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from .case import Case
from .score import CaseScore, Score
from .trajectory import Trajectory


class RunReport(BaseModel):
    """Everything we want to know about a single evaluation run."""

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: str = ""
    finished_at: str = ""
    agent_name: str = ""
    agent_version: str = ""
    suite_path: str = ""
    cases: list[CaseScore] = Field(default_factory=list)
    # Aggregate metrics computed from the per-case scores
    summary: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_run(
        cls,
        cases: list[Case],
        trajectories: list[Trajectory],
        case_scores: list[CaseScore],
        suite_path: str,
        started_at: str,
        finished_at: str,
    ) -> "RunReport":
        assert len(cases) == len(trajectories) == len(case_scores), "lengths must match"
        summary = _summarise(case_scores, trajectories)
        agent_name = trajectories[0].agent_name if trajectories else ""
        agent_version = trajectories[0].agent_version if trajectories else ""
        return cls(
            started_at=started_at,
            finished_at=finished_at,
            agent_name=agent_name,
            agent_version=agent_version,
            suite_path=suite_path,
            cases=case_scores,
            summary=summary,
        )


def _summarise(case_scores: list[CaseScore], trajectories: list[Trajectory]) -> dict[str, Any]:
    if not case_scores:
        return {"case_count": 0, "pass_rate": 0.0}

    case_count = len(case_scores)
    passed = sum(1 for cs in case_scores if cs.passed)
    pass_rate = passed / case_count

    by_scorer: dict[str, list[Score]] = {}
    for cs in case_scores:
        for s in cs.scores:
            by_scorer.setdefault(s.key, []).append(s)

    scorer_summary: dict[str, dict[str, float]] = {}
    for name, scores in sorted(by_scorer.items()):
        rate = sum(1 for s in scores if s.passed) / len(scores)
        value_mean = statistics.fmean(s.value for s in scores) if scores else 0.0
        scorer_summary[name] = {
            "count": float(len(scores)),
            "pass_rate": rate,
            "value_mean": value_mean,
        }

    latencies = [t.total_latency_ms for t in trajectories if t.total_latency_ms > 0]
    total_prompt_tokens = sum(t.total_prompt_tokens for t in trajectories)
    total_completion_tokens = sum(t.total_completion_tokens for t in trajectories)
    total_tool_calls = sum(t.tool_call_count for t in trajectories)

    tag_pass: Counter[str] = Counter()
    tag_total: Counter[str] = Counter()
    for cs, traj in zip(case_scores, trajectories):
        # tags are not on the score, recover from the trajectory metadata if present
        for tag in getattr(traj, "case_tags", []) or []:
            tag_total[tag] += 1
            if cs.passed:
                tag_pass[tag] += 1

    return {
        "case_count": float(case_count),
        "passed": float(passed),
        "pass_rate": pass_rate,
        "scorers": scorer_summary,
        "total_prompt_tokens": float(total_prompt_tokens),
        "total_completion_tokens": float(total_completion_tokens),
        "total_tool_calls": float(total_tool_calls),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "tag_pass_rate": {
            tag: (tag_pass[tag] / tag_total[tag]) for tag in sorted(tag_total)
        }
        if tag_total
        else {},
    }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return float(s[f])
    return float(s[f] + (s[c] - s[f]) * (k - f))
