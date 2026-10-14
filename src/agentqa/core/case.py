"""Case data model: input, expected tool calls, expected final state, scoring config."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class ExpectedToolCall(BaseModel):
    """A tool invocation the agent is expected to perform."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    min_count: int = 1
    max_count: int | None = None
    # Other tool names that MUST appear after this one (ordering constraint)
    must_appear_before: list[str] = Field(default_factory=list)


class ExpectedFinal(BaseModel):
    """The expected shape of the agent's final answer."""

    contains: list[str] = Field(default_factory=list)
    not_contains: list[str] = Field(default_factory=list)
    matches_regex: str | None = None
    # A minimal subset of JSON Schema (draft-07-ish). Supported keys:
    #   type: "object" | "array" | "string" | "number" | "boolean"
    #   required: list[str] (object only)
    #   properties: dict[name, sub-schema] (object only, shallow)
    json_schema: dict[str, Any] | None = None

    @field_validator("matches_regex")
    @classmethod
    def _validate_regex(cls, v: str | None) -> str | None:
        if v is None:
            return None
        import re
        try:
            re.compile(v)
        except re.error as e:
            raise ValueError(f"matches_regex is not a valid regex: {e}") from e
        return v


class Case(BaseModel):
    """A single evaluation case: input + ground truth + scoring config."""

    id: str
    input: str
    expected_tool_calls: list[ExpectedToolCall] = Field(default_factory=list)
    expected_final: ExpectedFinal = Field(default_factory=ExpectedFinal)
    # Names of scorers to run, looked up in the global registry.
    scoring: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    timeout_ms: int = 30_000
    metadata: dict[str, Any] = Field(default_factory=dict)
