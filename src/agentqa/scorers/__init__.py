"""Scorers: every scoring function takes a Case and Trajectory and returns a Score."""
from .base import Scorer, ScorerRegistry, default_registry
from .rule import (
    final_contains,
    final_json_schema,
    final_matches_regex,
    final_not_contains,
)
from .tool import (
    tool_called_at_least_once,
    tool_called_with_args,
    tool_call_sequence,
    tool_efficiency,
)

__all__ = [
    "Scorer",
    "ScorerRegistry",
    "default_registry",
    "final_contains",
    "final_not_contains",
    "final_matches_regex",
    "final_json_schema",
    "tool_called_at_least_once",
    "tool_called_with_args",
    "tool_call_sequence",
    "tool_efficiency",
]
