"""Adapters that wrap agent implementations behind a uniform protocol."""
from .base import AgentAdapter
from .function import FunctionAdapter, ReferenceAgent

__all__ = ["AgentAdapter", "FunctionAdapter", "ReferenceAgent"]
