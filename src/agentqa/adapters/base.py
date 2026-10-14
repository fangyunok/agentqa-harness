"""AgentAdapter protocol: anything that turns a Case into a Trajectory."""
from __future__ import annotations

from typing import Protocol

from ..core import Case, Trajectory


class AgentAdapter(Protocol):
    """The minimal contract between an agent under test and the harness."""

    name: str
    version: str

    async def run(self, case: Case) -> Trajectory: ...
