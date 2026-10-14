# State

## v0.2.0 — bootstrap CI + comparison + 30 cases + LLM judge + finscope adapter

Delivered on top of v0.1.0:

- **4 new scorer modules** — `trajectory` (3 scorers), `cost` (1), `latency` (1), `judge` (1) → total 16 scorers in default registry
- **Paired bootstrap CI** in `agentqa.stats.paired_bootstrap` (1000 resamples, percentile CI, deterministic via seed)
- **`compare_reports` + `render_markdown`** in `agentqa.compare` — pairs cases by id, computes per-scorer 0/1 CI, emits per-scorer verdict (`improved` / `no-change` / `regressed`)
- **GoldenBaseline / RunComparison** Pydantic models in `core/baseline.py`
- **CLI `agentqa compare`** — `--baseline golden/baseline.json --candidate <report>.json --fail-on-regression --n-resamples 1000`
- **CLI `--pin-baseline`** on `agentqa run` writes a GoldenBaseline JSON
- **`FinScopeHTTPAdapter`** — POSTs to `AGENTQA_FINSCOPE_URL` + `AGENTQA_FINSCOPE_CHAT_PATH` (default `127.0.0.1:7862/api/chat`); service unreachable ⇒ clean error trajectory, no crash
- **LLM-as-judge** (`OllamaJudge` + `OpenAICompatJudge`) — selectable via `AGENTQA_JUDGE_BACKEND`, transport failure ⇒ SKIP not FAIL
- **24 new cases across 4 failure modes** — `multi_tool` (6) / `refusal` (6) / `timeout` (6) / `schema_error` (6); total 30 cases
- **31 new unit tests** — 55/55

## v0.1.0 — initial release

Delivered:

- Data model: `Case`, `Trajectory`, `Step`, `Score`, `CaseScore`, `RunReport` (Pydantic v2)
- Adapter protocol + `FunctionAdapter` + two built-in reference agents (`deterministic`, `flaky`)
- 8 scorers: `final_contains`, `final_not_contains`, `final_matches_regex`, `final_json_schema`, `tool_called_at_least_once`, `tool_called_with_args`, `tool_call_sequence`, `tool_efficiency`
- `ScorerRegistry` with `default_registry()` constructor
- Runner with timeout, per-case error capture, JSON report
- CLI: `python -m agentqa run --suite <dir|file> --agent <spec> --output <path> [--progress]`
- 24 unit tests covering data model, scorers, runner, error paths
- 6 real cases across 3 tags: `tool_use`, `rag_qa`, `planning`
- CI workflow: `pytest` + deterministic eval smoke test

## File map (v0.2.0)

```
src/agentqa/
  core/        Case, Trajectory, Score, RunReport + baseline (GoldenBaseline, RunComparison, ScorerComparison)
  adapters/    AgentAdapter protocol + FunctionAdapter + ReferenceAgent + FinScopeHTTPAdapter
  scorers/     rule (4) + tool (4) + trajectory (3) + cost (1) + latency (1) + judge (1) = 14
  stats.py     paired_bootstrap CI (1000 resamples, percentile CI, seeded RNG)
  compare.py   compare_reports + render_markdown
  runner.py    run_suite + write_report
  cli.py       argparse CLI: `run` (with --pin-baseline) + `compare` (with --fail-on-regression)

data/cases/
  tool_use.jsonl     calc_001, calc_002
  rag_qa.jsonl       rag_001, rag_002
  planning.jsonl     plan_001, plan_002
  multi_tool.jsonl   mt_001..mt_006
  refusal.jsonl      rf_001..rf_006
  timeout.jsonl      tm_001..tm_006
  schema_error.jsonl se_001..se_006

golden/
  baseline.json      pinned v0.2.0 baseline (deterministic, 30/30 pass)

examples/agents.py   DeterministicAgent, FlakyAgent (importable)

tests/               55 tests across 12 files
```

## Verified locally (Windows / Python 3.13 / pydantic 2.14)

```
$ python -m pytest tests/
55 passed in 1.42s

$ python -m agentqa run --suite data/cases --agent ref:deterministic --pin-baseline golden/baseline.json
deterministic_ref@1.0.0: 30/30 cases passed (100%)
pinned baseline: golden/baseline.json (30 cases)

$ python -m agentqa run --suite data/cases --agent ref:flaky --output outputs/report_flaky.json
flaky_ref@0.9.0: 5/30 cases passed (17%)

$ python -m agentqa compare --baseline golden/baseline.json --candidate outputs/report_flaky.json \
      --output-json outputs/comparison.json --output-md outputs/comparison.md --n-resamples 1000
Overall pass rate  100.0% → 16.7%  Δ = -83.3%  (95% CI [-93.3%, -70.0%]) ↓  ✅ significant
| `final_json_schema` | 100.0% → 0.0% | -100.0% | [-100.0%, -100.0%] | ❌ regressed |
| `final_not_contains` | 100.0% → 37.5% | -62.5% | [-87.5%, -25.0%] | ❌ regressed |
| `final_contains` | 100.0% → 50.0% | -50.0% | [-70.8%, -29.2%] | ❌ regressed |
| `tool_called_with_args` | 100.0% → 18.2% | -81.8% | [-100.0%, -54.5%] | ❌ regressed |
| `tool_called_at_least_once` | 100.0% → 77.8% | -22.2% | [-44.4%, -5.6%] | ❌ regressed |
| `latency_budget` | 100.0% → 100.0% | +0.0% | [+0.0%, +0.0%] | · no-change |
| `tool_call_sequence` | 100.0% → 80.0% | -20.0% | [-60.0%, +0.0%] | · no-change (degenerate) |
| `trajectory_step_count` | 100.0% → 100.0% | +0.0% | [+0.0%, +0.0%] | · no-change |

$ python -m agentqa compare ... --fail-on-regression
exit=1   # CI gate triggered by 5 regressed scorers + 25 flipped_to_fail cases
```

## Design choices

- **stdlib + pydantic only** — judge module uses `urllib.request` instead of `httpx`/`openai` so a thin Python install still works offline
- **Reference agents ship in-repo** — every test that runs the runner exercises a real adapter, so the path from "case loaded" to "report written" is end-to-end covered
- **Scorers are plain functions** `(Case, Trajectory) -> Score` — adding a new one is a 5-line diff + name in `module.__all__`
- **Bootstrap CI** — per-sample (not per-case) so cases missing on one side don't bias the diff; CI excludes zero ⇒ significant
- **Judge failures SKIP, not FAIL** — transport outage shouldn't fail the regression gate; the detail records the cause for triage
- **GoldenBaseline stores per-scorer pass verdicts** — comparison doesn't need the original trajectory to reproduce the per-scorer diff
- **Service-down is a clean error trajectory** — `Trajectory.failed(case_id, agent_name, agent_version, error=...)` so the scorer chain still runs and the case is marked FAIL with cause

## Test numbers (verified)

| Item | Source of truth |
| --- | --- |
| 55 unit tests | `pytest tests/` |
| 14 scorers in default registry | `agentqa.scorers.base.default_registry().names()` |
| 30 cases | `wc -l data/cases/*.jsonl` |
| 100% / 17% pass rates | `outputs/report_deterministic.json` / `outputs/report_flaky.json` |
| Bootstrap CI reproducibility | `agentqa.stats.paired_bootstrap(..., seed=0)` deterministic output |
| `--fail-on-regression` exit 1 | `agentqa compare ... --fail-on-regression` after flaky regression |