"""Tool-call scorers: examine the trajectory's tool invocations."""
from __future__ import annotations

from ..core import Case, Score, Trajectory

__all__ = [
    "tool_called_at_least_once",
    "tool_called_with_args",
    "tool_call_sequence",
    "tool_efficiency",
]


def tool_called_at_least_once(case: Case, traj: Trajectory) -> Score:
    """Each declared expected tool call must appear at least min_count times.

    A single Score is emitted that summarises across every declared expectation.
    """
    if not case.expected_tool_calls:
        return Score(
            key="tool_called_at_least_once",
            value=1.0,
            passed=True,
            detail="no expected tool calls declared",
        )
    counts: dict[str, int] = {}
    for tc in traj.all_tool_calls:
        name = tc.get("name", "<unknown>")
        counts[name] = counts.get(name, 0) + 1
    misses: list[str] = []
    for expected in case.expected_tool_calls:
        n = counts.get(expected.name, 0)
        if n < expected.min_count:
            misses.append(f"{expected.name} (saw {n}, need ≥{expected.min_count})")
    if not misses:
        return Score(
            key="tool_called_at_least_once",
            value=1.0,
            passed=True,
            detail=f"all {len(case.expected_tool_calls)} expected tools invoked",
        )
    return Score(
        key="tool_called_at_least_once",
        value=0.0,
        passed=False,
        detail=f"{len(misses)}/{len(case.expected_tool_calls)} expectations not met: {misses[:3]}",
    )


def tool_called_with_args(case: Case, traj: Trajectory) -> Score:
    """At least one call to each expected tool must have matching args."""
    if not case.expected_tool_calls:
        return Score(
            key="tool_called_with_args",
            value=1.0,
            passed=True,
            detail="no expected tool calls declared",
        )
    misses: list[str] = []
    for expected in case.expected_tool_calls:
        if not _any_call_matches_args(traj, expected.name, expected.args):
            misses.append(f"{expected.name}(args={expected.args})")
    if not misses:
        return Score(
            key="tool_called_with_args",
            value=1.0,
            passed=True,
            detail=f"all {len(case.expected_tool_calls)} expected calls had matching args",
        )
    return Score(
        key="tool_called_with_args",
        value=0.0,
        passed=False,
        detail=f"{len(misses)}/{len(case.expected_tool_calls)} mismatched: {misses[:3]}",
    )


def tool_call_sequence(case: Case, traj: Trajectory) -> Score:
    """The first occurrence of each expected tool must respect before/after ordering."""
    if not case.expected_tool_calls:
        return Score(
            key="tool_call_sequence",
            value=1.0,
            passed=True,
            detail="no ordering constraints declared",
        )
    seq = traj.tool_call_sequence()
    first_idx: dict[str, int] = {}
    for i, name in enumerate(seq):
        first_idx.setdefault(name, i)
    violations: list[str] = []
    for expected in case.expected_tool_calls:
        idx = first_idx.get(expected.name)
        if idx is None:
            continue  # absence is tool_called_at_least_once's job
        for after in expected.must_appear_before:
            other_idx = first_idx.get(after)
            if other_idx is None:
                continue
            if idx >= other_idx:
                violations.append(f"{expected.name} (at {idx}) should appear before {after} (at {other_idx})")
    if not violations:
        return Score(
            key="tool_call_sequence",
            value=1.0,
            passed=True,
            detail="ordering constraints satisfied",
        )
    return Score(
        key="tool_call_sequence",
        value=0.0,
        passed=False,
        detail=f"{len(violations)} ordering violation(s): {violations[:3]}",
    )


def tool_efficiency(case: Case, traj: Trajectory) -> Score:
    """If the case declares a max tool calls, fail when the agent uses more.

    'max_calls' is read from `case.metadata` (e.g. {"max_calls": 4}).
    """
    max_calls = case.metadata.get("max_calls") if hasattr(case, "metadata") else None
    if max_calls is None:
        return Score(
            key="tool_efficiency",
            value=1.0,
            passed=True,
            detail="no max_calls declared",
        )
    actual = traj.tool_call_count
    if actual <= max_calls:
        return Score(
            key="tool_efficiency",
            value=1.0,
            passed=True,
            detail=f"used {actual} calls (≤{max_calls})",
        )
    return Score(
        key="tool_efficiency",
        value=0.0,
        passed=False,
        detail=f"used {actual} calls (>{max_calls})",
    )


def _any_call_matches_args(traj: Trajectory, name: str, expected_args: dict) -> bool:
    for tc in traj.all_tool_calls:
        if tc.get("name") != name:
            continue
        if _args_match(tc.get("args") or {}, expected_args):
            return True
    return False


def _args_match(actual: dict, expected: dict) -> bool:
    """Actual must contain every key in expected with the same value.

    Allows extra keys in actual (e.g. agent adds metadata) but flags mismatches.
    """
    for k, v in expected.items():
        if k not in actual:
            return False
        if isinstance(v, dict) and isinstance(actual[k], dict):
            if not _args_match(actual[k], v):
                return False
        elif actual[k] != v:
            return False
    return True
