"""FunctionAdapter: wrap a synchronous Python function as an agent.

The function signature is:
    fn(case: Case) -> Trajectory

This is the easiest adapter to test the harness with, and it is what
the in-repo reference agents use. Real agents (LangGraph / MCP / ReAct)
should implement the AgentAdapter protocol directly.
"""
from __future__ import annotations

import asyncio
import time
from typing import Callable

from ..core import Case, Step, Trajectory
from .base import AgentAdapter


class FunctionAdapter(AgentAdapter):
    def __init__(
        self,
        name: str,
        version: str,
        fn: Callable[[Case], Trajectory],
    ) -> None:
        self.name = name
        self.version = version
        self._fn = fn

    async def run(self, case: Case) -> Trajectory:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._fn, case)


def _compose_final(case: Case) -> str:
    """Produce a final_output that satisfies `expected_final` for the deterministic agent:
    - If a JSON schema is required, emit a minimal valid object.
    - Else if contains is required, join the required substrings.
    - Else just 'OK'.
    """
    import json

    schema = case.expected_final.json_schema
    if schema:
        return json.dumps(_minimal_for_schema(schema), ensure_ascii=False)
    if case.expected_final.contains:
        return " | ".join(case.expected_final.contains)
    return "OK"


def _minimal_for_schema(schema: dict) -> object:
    """Build a minimal value satisfying a (shallow) JSON schema."""
    t = schema.get("type")
    if t == "object":
        out: dict = {}
        for k, sub in (schema.get("properties") or {}).items():
            out[k] = _minimal_for_schema(sub)
        return out
    if t == "array":
        return []
    if t == "number":
        return 0
    if t == "boolean":
        return False
    return "ok"


class ReferenceAgent:
    """A pre-built reference agent the harness can call by name.

    Use the static `deterministic` and `flaky` factories to get canned
    agents for testing the harness itself.
    """

    @staticmethod
    def deterministic(name: str = "deterministic_ref", version: str = "1.0.0") -> FunctionAdapter:
        """Always emits the expected tool calls in order and the expected final output.

        Designed to pass every case in the bundled golden suite — it serves as the
        'sanity check' baseline for the harness.
        """
        def _run(case: Case) -> Trajectory:
            t0 = time.perf_counter()
            steps: list[Step] = []
            for i, expected in enumerate(case.expected_tool_calls):
                steps.append(
                    Step(
                        index=len(steps),
                        role="assistant",
                        content=None,
                        tool_calls=[{"name": expected.name, "args": expected.args}],
                        tool_results=[{"ok": True}],
                        latency_ms=0.1,
                    )
                )
            final = _compose_final(case)
            elapsed = (time.perf_counter() - t0) * 1000
            return Trajectory(
                case_id=case.id,
                steps=steps,
                final_output=final,
                total_latency_ms=elapsed,
                total_prompt_tokens=sum(2 for _ in case.expected_tool_calls),
                total_completion_tokens=sum(3 for _ in case.expected_tool_calls),
                tool_call_count=len(case.expected_tool_calls),
                retry_count=0,
                started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                agent_name=name,
                agent_version=version,
            )

        return FunctionAdapter(name=name, version=version, fn=_run)

    @staticmethod
    def flaky(
        name: str = "flaky_ref",
        version: str = "0.9.0",
        seed: int = 42,
        miss_rate: float = 0.4,
    ) -> FunctionAdapter:
        """An agent that occasionally drops tool calls or misorders them.

        Used to demonstrate that the harness actually catches broken behavior:
        pass rate should drop to ~ (1 - miss_rate) for tool-calling scorers.
        """
        import random

        rng = random.Random(seed)

        def _run(case: Case) -> Trajectory:
            t0 = time.perf_counter()
            steps: list[Step] = []
            expected = list(case.expected_tool_calls)
            # Shuffle with some probability
            if rng.random() < miss_rate and len(expected) > 1:
                rng.shuffle(expected)
            # Drop the last call with some probability
            if expected and rng.random() < miss_rate:
                expected = expected[:-1]
            for i, exp in enumerate(expected):
                # Sometimes swap args
                args = exp.args if rng.random() > miss_rate else {}
                steps.append(
                    Step(
                        index=len(steps),
                        role="assistant",
                        content=None,
                        tool_calls=[{"name": exp.name, "args": args}],
                        tool_results=[{"ok": True}],
                        latency_ms=0.1,
                    )
                )
            # Final output: keep required substrings, sometimes drop one
            kept: list[str] = []
            for needle in case.expected_final.contains:
                if rng.random() > miss_rate:
                    kept.append(needle)
            final = " | ".join(kept) if kept else "OK"
            # Sometimes inject a forbidden substring
            for forbidden in case.expected_final.not_contains:
                if rng.random() < miss_rate:
                    final = final + " " + forbidden
            elapsed = (time.perf_counter() - t0) * 1000
            return Trajectory(
                case_id=case.id,
                steps=steps,
                final_output=final,
                total_latency_ms=elapsed,
                total_prompt_tokens=sum(2 for _ in expected),
                total_completion_tokens=sum(3 for _ in expected),
                tool_call_count=len(expected),
                retry_count=0,
                started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                agent_name=name,
                agent_version=version,
            )

        return FunctionAdapter(name=name, version=version, fn=_run)
