"""finscope-agent adapter (HTTP).

finscope-agent ships an ASGI serve mode (`python -m finscope serve --mode fixture`)
listening on 127.0.0.1:7862. This adapter posts the case.input to its `/api/chat`
endpoint (the canonical ask the project exposes) and maps the response back to a
Trajectory so agentqa can score it like any other adapter.

The endpoint path here is a placeholder. Real deployment:
  1. start the service: `python -m finscope serve --mode fixture`
  2. confirm the chat path in finscope-agent's docs/API.md
  3. set AGENTQA_FINSCOPE_URL / AGENTQA_FINSCOPE_CHAT_PATH to match. If your
     fork exposes a different path, override `chat_path` at construction time.

If the service is not running, this adapter returns a Trajectory with
`error_summary` set so the harness records a clean FAIL instead of crashing.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from ..core import Case, Step, Trajectory
from .base import AgentAdapter


def _build_chat_payload(case: Case) -> dict[str, Any]:
    """Map an agentqa Case into a chat request body."""
    return {
        "input": case.input,
        "session_id": f"agentqa:{case.id}",
        "metadata": {"case_id": case.id, "source": "agentqa-harness"},
    }


def _parse_chat_response(body: dict[str, Any]) -> tuple[str, list[dict[str, Any]], int, int]:
    """Map a chat response body into (final_output, tool_calls, prompt_tokens, completion_tokens).

    Expected shape (the adapter is forgiving about exact field names):
        { "output": "...",
          "tool_calls": [{"name":"...", "args":{...}}, ...],
          "usage": {"prompt_tokens": N, "completion_tokens": M} }
    """
    final = str(body.get("output") or body.get("answer") or "")
    raw_calls = body.get("tool_calls") or body.get("steps") or []
    tool_calls: list[dict[str, Any]] = []
    for c in raw_calls:
        if not isinstance(c, dict):
            continue
        tool_calls.append(
            {"name": c.get("name", "<unknown>"), "args": c.get("args") or c.get("arguments") or {}}
        )
    usage = body.get("usage") or {}
    return final, tool_calls, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


class FinScopeHTTPAdapter(AgentAdapter):
    """Talk to a running finscope-agent serve instance over HTTP."""

    def __init__(
        self,
        base_url: str | None = None,
        chat_path: str | None = None,
        timeout_s: float = 30.0,
        name: str = "finscope_http",
        agent_version: str = "0.1.0",
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("AGENTQA_FINSCOPE_URL") or "http://127.0.0.1:7862"
        ).rstrip("/")
        self.chat_path = chat_path or os.environ.get("AGENTQA_FINSCOPE_CHAT_PATH") or "/api/chat"
        self.timeout_s = float(os.environ.get("AGENTQA_FINSCOPE_TIMEOUT_S") or timeout_s)
        self.name = name
        self.version = agent_version

    async def run(self, case: Case) -> Trajectory:
        import asyncio

        return await asyncio.get_running_loop().run_in_executor(None, self._sync_run, case)

    def _sync_run(self, case: Case) -> Trajectory:
        url = self.base_url + self.chat_path
        payload = _build_chat_payload(case)
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            elapsed = (time.perf_counter() - t0) * 1000
            return Trajectory.failed(
                case_id=case.id,
                agent_name=self.name,
                agent_version=self.version,
                error=f"{type(e).__name__}: {e}",
            )
        elapsed = (time.perf_counter() - t0) * 1000
        final, tool_calls, pt, ct = _parse_chat_response(body)
        steps: list[Step] = []
        # emit one assistant step per declared tool call so scorers can verify ordering
        for i, tc in enumerate(tool_calls):
            steps.append(
                Step(
                    index=i,
                    role="assistant",
                    content=None,
                    tool_calls=[tc],
                    tool_results=[{"ok": True}],
                    latency_ms=elapsed / max(1, len(tool_calls)),
                )
            )
        return Trajectory(
            case_id=case.id,
            steps=steps,
            final_output=final,
            total_latency_ms=elapsed,
            total_prompt_tokens=pt,
            total_completion_tokens=ct,
            tool_call_count=len(tool_calls),
            agent_name=self.name,
            agent_version=self.version,
        )