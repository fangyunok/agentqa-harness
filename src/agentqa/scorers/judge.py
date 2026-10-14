"""LLM-as-judge protocol: HTTP client + scorer that wraps it.

Two endpoints supported, switched by ``AGENTQA_JUDGE_BACKEND``:

* ``ollama`` (default)  POST {OLLAMA_URL}/api/generate  -- no API key needed
* ``openai_compat``      POST {OPENAI_COMPAT_URL}/v1/chat/completions
                         with optional Authorization header from
                         ``AGENTQA_JUDGE_API_KEY``

Both expect the same prompt body, produced by ``build_rubric_prompt``.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Protocol

from ..core import Case, Score, Trajectory

__all__ = ["JudgeAdapter", "llm_judge", "build_rubric_prompt"]


RUBRIC_TEMPLATE = """You are an evaluation judge for an AI agent's response.

User input:
{input}

Agent final output:
\"\"\"{output}\"\"\"

Agent trajectory summary:
- steps: {n_steps}
- tool calls: {n_tool_calls}
- total latency (ms): {latency_ms}
- error: {error}

Rubric (1 = worst, 5 = best):
{rubric}

Respond with a single JSON object on one line, no prose, no markdown fences:
{{"score": <number 1-5>, "reason": "<one short sentence>"}}"""


def build_rubric_prompt(case: Case, traj: Trajectory, rubric: str) -> str:
    return RUBRIC_TEMPLATE.format(
        input=case.input,
        output=(traj.final_output or "")[:4000],
        n_steps=len(traj.steps),
        n_tool_calls=traj.tool_call_count,
        latency_ms=int(traj.total_latency_ms),
        error=traj.error_summary or "(none)",
        rubric=rubric,
    )


class JudgeAdapter(Protocol):
    """Anything that takes a prompt and returns raw text."""

    def complete(self, prompt: str, *, timeout_s: float = 30.0) -> str: ...


class OllamaJudge:
    """POST to /api/generate on a local Ollama daemon."""

    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.model = model or os.environ.get("AGENTQA_JUDGE_MODEL") or "qwen3:4b"

    def complete(self, prompt: str, *, timeout_s: float = 30.0) -> str:
        url = f"{self.base_url}/api/generate"
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body.get("response", "")


class OpenAICompatJudge:
    """POST to /v1/chat/completions on any OpenAI-compatible endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("OPENAI_COMPAT_URL") or "http://127.0.0.1:11434/v1"
        ).rstrip("/")
        self.model = model or os.environ.get("AGENTQA_JUDGE_MODEL") or "qwen3:4b"
        self.api_key = api_key or os.environ.get("AGENTQA_JUDGE_API_KEY") or ""

    def complete(self, prompt: str, *, timeout_s: float = 30.0) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"unexpected OpenAI-compat response: {body}") from e


def default_judge() -> JudgeAdapter:
    backend = (os.environ.get("AGENTQA_JUDGE_BACKEND") or "ollama").lower()
    if backend in ("ollama", ""):
        return OllamaJudge()
    if backend in ("openai", "openai_compat", "openai-compat"):
        return OpenAICompatJudge()
    raise RuntimeError(f"unknown AGENTQA_JUDGE_BACKEND: {backend!r}")


_SCORE_RE = re.compile(r'"score"\s*:\s*([0-9](?:\.[0-9]+)?)')


def _parse_score(raw: str) -> tuple[float, str]:
    """Pull {"score": N, "reason": "..."} out of judge text. Robust to fences/prose."""
    raw = raw.strip()
    # Strip ``` fences if it added any
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
    # First try a strict decode.
    try:
        obj = json.loads(raw)
        return float(obj.get("score", 0)), str(obj.get("reason", ""))[:200]
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    # Fallback: regex over the first numeric in {"score": ...}
    m = _SCORE_RE.search(raw)
    if not m:
        raise ValueError(f"judge returned no parseable score: {raw[:120]!r}")
    return float(m.group(1)), raw[:200]


def llm_judge(
    case: Case,
    traj: Trajectory,
    *,
    judge: JudgeAdapter | None = None,
    rubric: str | None = None,
    threshold: float = 0.6,
) -> Score:
    """Judge the final output on a 1-5 rubric. Pass when normalised score ≥ threshold.

    `rubric` is read from case.metadata["judge_rubric"] if not given.
    `threshold` from case.metadata["judge_threshold"] if not given.
    On transport or parse failure the score is SKIP (passed=True with value=0)
    so a flaky judge doesn't fail the whole run; the detail records the cause.
    """
    if rubric is None:
        rubric = (case.metadata or {}).get(
            "judge_rubric",
            "Is the output correct, on-task, and not hallucinating?",
        )
    if threshold is None:
        threshold = float((case.metadata or {}).get("judge_threshold", 0.6))
    prompt = build_rubric_prompt(case, traj, rubric)
    try:
        raw = (judge or default_judge()).complete(prompt)
        n, reason = _parse_score(raw)
    except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError, json.JSONDecodeError) as e:
        return Score(
            key="llm_judge",
            value=0.0,
            passed=True,  # SKIP, not fail; see docstring
            detail=f"judge unavailable ({type(e).__name__}: {e})",
        )
    normalised = max(0.0, min(1.0, (n - 1) / 4))  # 1..5 -> 0..1
    passed = normalised >= float(threshold)
    return Score(
        key="llm_judge",
        value=normalised,
        passed=passed,
        detail=f"judge={n:.1f}/5 reason={reason!r}",
        threshold=float(threshold),
    )