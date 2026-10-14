"""Adapter spec resolver + the public AgentAdapter type."""
from __future__ import annotations

from typing import Protocol

from ..core import Case, Trajectory


class AgentAdapter(Protocol):
    """The contract every adapter must satisfy."""

    name: str
    version: str

    async def run(self, case: Case) -> Trajectory: ...