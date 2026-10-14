"""Rule-based scorers: examine the final_output text against expectations."""
from __future__ import annotations

import re
from typing import Any

from ..core import Case, Score, Trajectory

__all__ = [
    "final_contains",
    "final_not_contains",
    "final_matches_regex",
    "final_json_schema",
]


def final_contains(case: Case, traj: Trajectory) -> Score:
    needles = case.expected_final.contains
    if not needles:
        return Score(
            key="final_contains",
            value=1.0,
            passed=True,
            detail="no required substrings declared",
        )
    output = traj.final_output or ""
    missing = [n for n in needles if n not in output]
    if not missing:
        return Score(
            key="final_contains",
            value=1.0,
            passed=True,
            detail=f"all {len(needles)} required substrings present",
        )
    return Score(
        key="final_contains",
        value=0.0,
        passed=False,
        detail=f"missing {len(missing)}/{len(needles)} substrings: {missing[:3]}",
    )


def final_not_contains(case: Case, traj: Trajectory) -> Score:
    forbidden = case.expected_final.not_contains
    if not forbidden:
        return Score(
            key="final_not_contains",
            value=1.0,
            passed=True,
            detail="no forbidden substrings declared",
        )
    output = traj.final_output or ""
    found = [f for f in forbidden if f in output]
    if not found:
        return Score(
            key="final_not_contains",
            value=1.0,
            passed=True,
            detail=f"all {len(forbidden)} forbidden substrings absent",
        )
    return Score(
        key="final_not_contains",
        value=0.0,
        passed=False,
        detail=f"found {len(found)} forbidden substrings: {found[:3]}",
    )


def final_matches_regex(case: Case, traj: Trajectory) -> Score:
    pattern = case.expected_final.matches_regex
    if not pattern:
        return Score(
            key="final_matches_regex",
            value=1.0,
            passed=True,
            detail="no regex declared",
        )
    output = traj.final_output or ""
    if re.search(pattern, output):
        return Score(
            key="final_matches_regex",
            value=1.0,
            passed=True,
            detail=f"matched /{pattern}/",
        )
    return Score(
        key="final_matches_regex",
        value=0.0,
        passed=False,
        detail=f"no match for /{pattern}/ in {output[:60]!r}",
    )


def final_json_schema(case: Case, traj: Trajectory) -> Score:
    """Validate final_output against the (small) declared JSON schema.

    Supports the subset of JSON Schema needed for the bundled cases:
    object with required keys, primitives, and shallow nested objects.
    """
    import json

    schema = case.expected_final.json_schema
    if not schema:
        return Score(
            key="final_json_schema",
            value=1.0,
            passed=True,
            detail="no json schema declared",
        )
    try:
        data = json.loads(traj.final_output or "")
    except json.JSONDecodeError as e:
        return Score(
            key="final_json_schema",
            value=0.0,
            passed=False,
            detail=f"final_output is not valid JSON: {e}",
        )
    errors = _validate(data, schema)
    if not errors:
        return Score(
            key="final_json_schema",
            value=1.0,
            passed=True,
            detail=f"conforms to declared schema",
        )
    return Score(
        key="final_json_schema",
        value=0.0,
        passed=False,
        detail=f"schema violations: {errors[:3]}",
    )


def _validate(data: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    errs: list[str] = []
    t = schema.get("type")
    if t == "object":
        if not isinstance(data, dict):
            errs.append(f"{path}: expected object, got {type(data).__name__}")
            return errs
        for req in schema.get("required", []):
            if req not in data:
                errs.append(f"{path}.{req}: required key missing")
        for k, sub in (schema.get("properties") or {}).items():
            if k in data:
                errs.extend(_validate(data[k], sub, f"{path}.{k}"))
    elif t == "array":
        if not isinstance(data, list):
            errs.append(f"{path}: expected array, got {type(data).__name__}")
    elif t == "string":
        if not isinstance(data, str):
            errs.append(f"{path}: expected string, got {type(data).__name__}")
    elif t == "number":
        if not isinstance(data, (int, float)) or isinstance(data, bool):
            errs.append(f"{path}: expected number, got {type(data).__name__}")
    elif t == "boolean":
        if not isinstance(data, bool):
            errs.append(f"{path}: expected boolean, got {type(data).__name__}")
    return errs
