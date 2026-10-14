"""Tests for the FinScope HTTP adapter (offline: service not running)."""
from __future__ import annotations

import asyncio

from agentqa.adapters.finscope import FinScopeHTTPAdapter
from agentqa.core import Case


def test_finscope_adapter_records_error_when_service_unreachable() -> None:
    a = FinScopeHTTPAdapter(base_url="http://127.0.0.1:1", chat_path="/api/chat", timeout_s=0.5)
    case = Case(id="t1", input="hello")
    traj = asyncio.run(a.run(case))
    assert traj.error_summary is not None
    assert traj.case_id == "t1"
    assert traj.agent_name == "finscope_http"


def test_finscope_adapter_has_version() -> None:
    a = FinScopeHTTPAdapter(base_url="http://127.0.0.1:1")
    assert a.name == "finscope_http"
    assert a.version