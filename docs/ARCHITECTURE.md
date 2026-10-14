# Architecture

## Goal

Keep one-line additions, one-line runs.

## `core/` — data model

| Type | Responsibility |
| --- | --- |
| `Case` | input + `expected_tool_calls` + `expected_final` (contains / not_contains / matches_regex / json_schema) + scoring list + metadata |
| `Trajectory` / `Step` | per-step content + tool calls + results + latency + token counts; stable `digest()` for regression correlation |
| `Score` / `CaseScore` | per-scorer verdict (key, passed, value, threshold, detail) + case-level rollup |
| `RunReport` | the full run: agent, suite, all CaseScores, summary dict |
| `BaselineCaseScore` / `GoldenBaseline` / `RunComparison` / `ScorerComparison` | pinned baseline + paired-bootstrap diff output |

Adding a field to `Case` is one Pydantic line; making it a scorer passable is one `metadata` entry plus a scorer function. The model stays JSON-serialisable so reports are also the CI inputs.

## `adapters/` — how a case becomes a trajectory

```
AgentAdapter.run(case) -> Trajectory
```

| Adapter | Responsibility |
| --- | --- |
| `FunctionAdapter` | wrap any `fn(case) -> Trajectory` (sync function, runner turns it async via `run_in_executor`) |
| `ReferenceAgent.deterministic` | smoke baseline that emits exactly what `Case.expected_*` declares; passes every case in `golden/baseline.json` |
| `ReferenceAgent.flaky` | drops tool calls, scrambles args, injects forbidden substrings with fixed seed; used to demonstrate the harness distinguishes bad runs |
| `FinScopeHTTPAdapter` | POSTs `Case.input` to `AGENTQA_FINSCOPE_URL` + `AGENTQA_FINSCOPE_CHAT_PATH`; service unreachable ⇒ clean error trajectory |

CLI invocation: `--agent ref:deterministic` / `ref:flaky` / `module.path:attr` (imports and calls a `FunctionAdapter` factory).

## `scorers/` — how a trajectory becomes a verdict

```
Scorer = (Case, Trajectory) -> Score
```

| Module | Scorers |
| --- | --- |
| `rule` | `final_contains` / `final_not_contains` / `final_matches_regex` / `final_json_schema` |
| `tool` | `tool_called_at_least_once` / `tool_called_with_args` / `tool_call_sequence` / `tool_efficiency` |
| `trajectory` | `trajectory_step_count` / `trajectory_repeated_tool` / `trajectory_error_rate` (read `case.metadata`) |
| `cost` | `cost_budget` (reads `case.metadata.max_tokens`) |
| `latency` | `latency_budget` (reads `case.metadata.max_latency_ms`) |
| `judge` | `llm_judge` (1-5 rubric → 0-1 normalised → threshold via `case.metadata.judge_threshold`; transport failure ⇒ SKIP) |

`ScorerRegistry` is just a `{name: scorer}` dict. `default_registry()` auto-loads every function listed in each module's `__all__`.

## `runner.py` — orchestration

```
run_suite(suite_path, adapter, registry, case_filter, progress) -> RunReport
  -> load_cases()  -> for each Case: traj/adapter.run(); if TimeoutError / Exception: Trajectory.failed()
                     -> Reg.fields().run() -> CaseScore
                     -> RunReport.from_run
write_report(report, output_path)
```

Timeouts and exceptions are recorded in `Trajectory.error_summary` so the case becomes a FAIL with cause, not a crashed run.

## `stats.py` — paired bootstrap CI

```
paired_bootstrap(baseline_pass_arr, candidate_pass_arr, n_resamples, seed, ci)
  -> { diff, ci_low, ci_high, n, significant }
```

Per-case 0/1 arrays resampled with replacement; percentile CI. Significance iff `ci_low ≤ 0 ≤ ci_high` is **not** true. Deterministic via seed.

## `compare.py` — diff two runs

```
compare_reports(baseline_cases, candidate_cases, baseline_label, candidate_label, n_resamples, seed)
  -> RunComparison (overall diff + per-scorer diffs + flipped_to_* + notes)
render_markdown(comparison) -> str (PR comment)
```

Pairs cases by `case_id` (ignoring singletons). Per-scorer 0/1 arrays built from per-scorer passed status. Verdict = `improved` (diff>0, significant) / `no-change` (not significant) / `regressed` (diff<0, significant).

## `cli.py` — `agentqa` entry point

```
agentqa run   --suite <dir|file> --agent <spec> --output <path> [--progress] [--pin-baseline <path>]
agentqa compare --baseline <path> --candidate <path> [--output-json <path>] [--output-md <path>]
                  [--fail-on-regression] [--n-resamples N] [--seed S]
```

Exit codes:
- `agentqa run` — `0` if `pass_rate == 1.0`, else `1`
- `agentqa compare --fail-on-regression` — `0` unless any scorer regressed or any case flipped to fail, else `1`

## Extension points

1. **New scorer** — write `(Case, Trajectory) -> Score`, add to the relevant module's `__all__`. Done.
2. **New adapter** — implement `AgentAdapter` (or wrap a function with `FunctionAdapter`), import via `module.path:attr` in `--agent`.
3. **New judge backend** — implement `JudgeAdapter`, set `AGENTQA_JUDGE_BACKEND` selector in `default_judge()`.
4. **New failure-mode cases** — drop a JSONL file in `data/cases/`; the runner picks it up automatically.