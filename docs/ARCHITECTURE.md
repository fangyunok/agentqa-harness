# Architecture

## Data model

```
Case
├── id
├── input
├── expected_tool_calls: list[ExpectedToolCall]
│   ├── name
│   ├── args
│   ├── min_count, max_count
│   └── must_appear_before: list[str]   # ordering constraints
├── expected_final: ExpectedFinal
│   ├── contains: list[str]
│   ├── not_contains: list[str]
│   ├── matches_regex: str | None
│   └── json_schema: dict | None
├── scoring: list[str]                  # scorer names to run
├── tags
├── timeout_ms
└── metadata
    └── max_calls                       # read by tool_efficiency scorer

Trajectory
├── case_id
├── steps: list[Step]
│   ├── index, role, content
│   ├── tool_calls: list[{name, args}]
│   ├── tool_results: list[{...}]
│   ├── latency_ms, prompt_tokens, completion_tokens
│   └── error
├── final_output
├── total_latency_ms
├── total_prompt_tokens, total_completion_tokens
├── tool_call_count
├── retry_count
├── started_at, finished_at
├── agent_name, agent_version
└── digest()  -> short sha256 of the content (for regression detection)

Score
├── key       (scorer name)
├── value     (0.0..1.0)
├── passed    (bool)
├── threshold (default 1.0)
└── detail    (human-readable failure reason)

CaseScore
├── case_id
├── scores: list[Score]
├── aggregate            (mean of pass flags)
├── passed               (all scorers passed)
├── trajectory_digest    (links the score to the trajectory it scored)
└── agent_name, agent_version

RunReport
├── run_id, started_at, finished_at
├── agent_name, agent_version
├── suite_path
├── cases: list[CaseScore]
└── summary              (case_count, pass_rate, per-scorer, tokens, latency)
```

## Scorer interface

```python
Scorer = Callable[[Case, Trajectory], Score]
```

A scorer reads what it needs from the Case and Trajectory and returns a Score. It must:

- Be deterministic given the same (Case, Trajectory).
- Return `passed=True` when there is nothing to check (e.g. no declared expected calls).
- Include a short `detail` for failures (truncated, no PII).

`ScorerRegistry` is a name → scorer map. `default_registry()` returns the eight scorers shipped in v0.1. Cases reference scorers by name in `scoring: list[str]`.

## Adapter interface

```python
class AgentAdapter(Protocol):
    name: str
    version: str
    async def run(self, case: Case) -> Trajectory: ...
```

Three ways to plug in an agent:

1. `FunctionAdapter`: wrap a sync `fn(case) -> Trajectory`. Best for tests and canned agents.
2. `ReferenceAgent.deterministic()` / `ReferenceAgent.flaky()`: built-in sanity agents.
3. Your own class: implement the three attributes above.

The runner always times out the call at `case.timeout_ms`, so adapters should not bake in their own timeout unless they also surface it in the trajectory's `error` field.

## Report

`RunReport` is the entire run output. It is dumped to JSON via Pydantic's `model_dump()`. The summary contains:

- `case_count`, `passed`, `pass_rate`
- `scorers`: per-scorer pass rate, count, mean value
- `total_prompt_tokens`, `total_completion_tokens`, `total_tool_calls`
- `latency_p50_ms`, `latency_p95_ms`
- `tag_pass_rate`: pass rate grouped by case tag

## CLI

`agentqa run` is the only subcommand in v0.1. Future commands (`compare`, `golden`, `gate`) will sit next to it.

The `--agent` argument accepts either a built-in spec (`ref:deterministic`, `ref:flaky`) or a Python import path (`my_module:Adapter` or `my_module:factory_function`).
