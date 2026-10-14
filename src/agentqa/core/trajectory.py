"""Trajectory: the full record of an agent run on a single case."""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from pydantic import BaseModel, Field


def _fingerprint(payload: Any) -> str:
    """Stable SHA-256 of a JSON-serialisable payload (sorted keys, no whitespace)."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class Step(BaseModel):
    """One step in the agent's trajectory."""

    index: int
    role: str  # "user" | "assistant" | "tool" | "system"
    content: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None

    def fingerprint(self) -> str:
        return _fingerprint(
            {
                "role": self.role,
                "content": self.content,
                "tool_calls": self.tool_calls,
                "error": self.error,
            }
        )


class Trajectory(BaseModel):
    """The full run of an agent on one case."""

    case_id: str
    steps: list[Step] = Field(default_factory=list)
    final_output: str = ""
    total_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    tool_call_count: int = 0
    retry_count: int = 0
    started_at: str = ""
    finished_at: str = ""
    agent_name: str = ""
    agent_version: str = ""

    @property
    def all_tool_calls(self) -> list[dict[str, Any]]:
        """Flat list of every tool call in order across all assistant steps."""
        out: list[dict[str, Any]] = []
        for s in self.steps:
            out.extend(s.tool_calls)
        return out

    def tool_call_sequence(self) -> list[str]:
        """Just the tool names in call order."""
        return [tc.get("name", "<unknown>") for tc in self.all_tool_calls]

    def digest(self) -> str:
        """Short fingerprint of the trajectory content (ignoring wall-clock fields)."""
        return _fingerprint(
            {
                "case_id": self.case_id,
                "agent": f"{self.agent_name}@{self.agent_version}",
                "steps": [s.fingerprint() for s in self.steps],
                "final": self.final_output,
            }
        )

    @classmethod
    def failed(cls, case_id: str, agent_name: str, agent_version: str, error: str) -> "Trajectory":
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        return cls(
            case_id=case_id,
            steps=[],
            final_output="",
            started_at=ts,
            finished_at=ts,
            agent_name=agent_name,
            agent_version=agent_version,
            error_summary=error,
        )

    error_summary: str | None = None
