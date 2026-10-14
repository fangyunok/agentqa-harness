# State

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

Verified locally on Windows / Python 3.13 / pydantic 2.14:

- `pytest tests/` → 24/24 pass
- `agentqa run --agent ref:deterministic` → 6/6 cases pass (100%)
- `agentqa run --agent ref:flaky` → 1/6 cases pass (17%); per-scorer rates match expectations (tool_called_with_args 20%, final_not_contains 0%, tool_called_at_least_once 67%)

## File map

```
src/agentqa/
  core/        data model (Case, Trajectory, Score, Report)
  adapters/    AgentAdapter protocol + FunctionAdapter + ReferenceAgent
  scorers/     ScorerRegistry + rule (4) + tool (4) scorers
  runner.py    run_suite + write_report
  cli.py       argparse CLI

data/cases/
  tool_use.jsonl   calc_001, calc_002
  rag_qa.jsonl     rag_001, rag_002
  planning.jsonl   plan_001, plan_002

examples/agents.py   DeterministicAgent, FlakyAgent (importable)

tests/             24 tests across 5 files
```

## Design choices

- **stdlib + pydantic only**: no httpx, no openai, no langchain. The harness itself is testable offline in under a second.
- **Reference agents ship in-repo**: every test that runs the runner exercises a real adapter, so the path from "case loaded" to "report written" is end-to-end covered.
- **Pydantic v2 for free `model_dump()`**: reports are JSON-serialisable without custom code; `Case.model_validate_json` makes loading JSONL one line.
- **scorers are plain functions**: no class hierarchy, no plugins. A scorer is `(Case, Trajectory) -> Score`. This keeps adding a new scorer a 5-line diff.

## Test numbers (verified)

| Item | Source of truth |
| --- | --- |
| 24 unit tests | `grep -cE "def test_" tests/*.py` sum |
| 8 scorers | `agentqa.scorers.__all__` + `agentqa.scorers.tool.__all__` |
| 6 cases | `wc -l data/cases/*.jsonl` |
| 100% / 17% pass rates | `outputs/report_deterministic.json` / `outputs/report_flaky.json` |
