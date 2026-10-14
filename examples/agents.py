"""Reference agents the harness ships with.

These exist to demonstrate two scenarios:
  - DeterministicAgent: should pass every case. Use it as the smoke test that
    the harness itself is wired up correctly.
  - FlakyAgent: drops tool calls and scrambles args with fixed probability.
    Use it to see the scorers actually distinguish bad runs from good ones.

The same logic is exposed via the built-in `ref:deterministic` and `ref:flaky`
CLI shortcuts. The classes here are useful when you want to import the agent
directly (e.g. in a unit test or a long-lived benchmark).
"""
from __future__ import annotations

import random
import time

from agentqa.adapters.function import FunctionAdapter, ReferenceAgent
from agentqa.core import Case, Step, Trajectory


def build_deterministic(name: str = "deterministic_demo", version: str = "1.0.0") -> FunctionAdapter:
    return ReferenceAgent.deterministic(name=name, version=version)


def build_flaky(
    name: str = "flaky_demo",
    version: str = "0.9.0",
    seed: int = 42,
    miss_rate: float = 0.4,
) -> FunctionAdapter:
    return ReferenceAgent.flaky(name=name, version=version, seed=seed, miss_rate=miss_rate)


# Convenience aliases for `examples.agents:DeterministicAgent` style imports
DeterministicAgent = build_deterministic
FlakyAgent = build_flaky
