"""Score, CaseScore: per-scorer and per-case verdicts."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Score(BaseModel):
    """Outcome of a single scorer on a single case."""

    key: str  # scorer name, e.g. "final_contains"
    value: float  # 0.0..1.0; some scorers return partial scores
    passed: bool
    threshold: float = 1.0
    detail: str = ""


class CaseScore(BaseModel):
    """Aggregate outcome of one case: all per-scorer scores plus a rollup."""

    case_id: str
    scores: list[Score] = Field(default_factory=list)
    # Mean of passed flags (1.0 for pass, 0.0 for fail) across required scorers
    aggregate: float = 0.0
    passed: bool = False
    # Digest of the trajectory at the time this score was computed.
    # Lets us correlate "metric changed" with "trajectory changed" in regression analysis.
    trajectory_digest: str = ""
    # Agent identification (for filtering in the report)
    agent_name: str = ""
    agent_version: str = ""

    @classmethod
    def from_scores(
        cls,
        case_id: str,
        scores: list[Score],
        trajectory_digest: str,
        agent_name: str,
        agent_version: str,
    ) -> "CaseScore":
        if not scores:
            return cls(
                case_id=case_id,
                scores=scores,
                aggregate=0.0,
                passed=False,
                trajectory_digest=trajectory_digest,
                agent_name=agent_name,
                agent_version=agent_version,
            )
        aggregate = sum(1.0 if s.passed else 0.0 for s in scores) / len(scores)
        return cls(
            case_id=case_id,
            scores=scores,
            aggregate=aggregate,
            passed=all(s.passed for s in scores),
            trajectory_digest=trajectory_digest,
            agent_name=agent_name,
            agent_version=agent_version,
        )
