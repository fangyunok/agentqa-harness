# agentqa-harness

**Agent evaluation harness: golden set regression + multi-dimensional scorers + CI gate for LLM-based agents.**

A small, dependency-light Python harness for running a fixed suite of cases against any agent (ReAct, LangGraph, MCP tool chain, function-based) and producing machine- and human-readable reports. Designed to plug into GitHub Actions as a merge gate.

## 先看结论

| 指标 | 值 | 备注 |
| --- | --- | --- |
| Python 单元测试 | 24 / 24 通过 | `pytest tests/` |
| 内置 case | 6 | `data/cases/` 覆盖 tool_use / rag_qa / planning |
| 内置 scorer | 8 | rule（4） + tool（4） |
| Deterministic agent | 6 / 6 (100%) | 验证 harness 自身工作正常 |
| Flaky agent（seed=42, miss=0.4） | 1 / 6 (17%) | 验证 scorer 真的能抓到错误 |
| CI gate 行为 | exit 0 / 1 | pass_rate < 100% 时退出非零 |
| 外部依赖 | pydantic ≥ 2.5 | CLI / pytest 即装即跑 |

scorer 表现（flaky agent 跑同一份 case，0% = 全部抓到问题）：

| scorer | pass rate |
| --- | --- |
| `final_contains` | 50% |
| `final_not_contains` | 0% |
| `tool_called_at_least_once` | 67% |
| `tool_called_with_args` | 20% |
| `tool_call_sequence` | 100% |

这些数字每次跑都会变（flaky agent 用固定 seed 42 锁住），记录在 `outputs/report_*.json`。

## 这是什么、不是什么

**是**：把任何「agent 跑一份 case → 出 trajectory → 拿规则 / 工具调用 / 拒答 / 成本四类指标打分」这件事的最小闭环。21 个源文件，3 个目录，零网络依赖（不强制要求 LLM 在线）。

**不是**：通用 RAG 指标库（不做 RAGAS 的 faithfulness 那种 LLM-as-judge 默认实现，不做向量库适配），不是 Web UI，不是分布式评测平台。

## 系统架构

```
┌─────────────────────┐    ┌─────────────────┐    ┌──────────────────┐
│ data/cases/*.jsonl  │ -> │ runner.run_suite│ -> │ RunReport (JSON) │
└─────────────────────┘    └────────┬────────┘    └──────────────────┘
                                    │
            ┌───────────────────────┼──────────────────────┐
            ▼                       ▼                      ▼
   ┌─────────────────┐     ┌─────────────────┐   ┌──────────────────┐
   │ AgentAdapter    │     │ ScorerRegistry  │   │ Case / Trajectory│
   │ (ref / function │     │ (rule / tool /  │   │ (Pydantic v2)    │
   │  / your own)    │     │  LLM-judge [+]  │   │                  │
   └─────────────────┘     └─────────────────┘   └──────────────────┘
```

[+] `LLM-as-judge` scorer 在 Roadmap 里（C2）。本版只内置规则和工具调用两类 scorers，避免引入 OpenAI/Ollama 依赖。

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows
# source .venv/bin/activate  # Linux / macOS
python -m pip install -r requirements.lock.txt
```

跑 24 个单元测试：

```bash
PYTHONPATH=src python -m pytest tests/ -v
```

跑一次完整评测（用内置的 deterministic agent，应该 100% 通过）：

```bash
PYTHONPATH=src python -m agentqa run \
    --suite data/cases \
    --agent ref:deterministic \
    --output outputs/report_deterministic.json \
    --progress
```

再跑一次故意写得烂的 flaky agent（用来验证 scorer 真的能抓到错误）：

```bash
PYTHONPATH=src python -m agentqa run \
    --suite data/cases \
    --agent ref:flaky \
    --output outputs/report_flaky.json \
    --progress
```

退出码：

| 情况 | exit code |
| --- | --- |
| 全部 case 通过 | 0 |
| 任一 case 失败 | 1 |
| suite 路径不存在 | 2 |

## Adapter 协议

把任何 agent 接到 harness 里，只需要实现一个异步方法：

```python
from agentqa.core import Case, Trajectory

class MyAgent:
    name = "my_agent"
    version = "0.1.0"

    async def run(self, case: Case) -> Trajectory:
        # ... 调你的 agent，返回完整的 trajectory
        return Trajectory(
            case_id=case.id,
            steps=[...],
            final_output="...",
            total_latency_ms=...,
            tool_call_count=...,
            agent_name=self.name,
            agent_version=self.version,
        )
```

然后这样跑：

```bash
PYTHONPATH=src python -m agentqa run \
    --suite data/cases \
    --agent my_module:MyAgent
```

`examples/agents.py` 给了一份 `DeterministicAgent`（永远过）和 `FlakyAgent`（故意错）的最小实现，可以直接当模板。

## 内置 scorers

| scorer | 作用 | 依赖 |
| --- | --- | --- |
| `final_contains` | 终态文本必须包含指定子串 | 规则 |
| `final_not_contains` | 终态文本必须不包含禁用子串 | 规则 |
| `final_matches_regex` | 终态文本必须匹配正则 | 规则 |
| `final_json_schema` | 终态 JSON 必须符合声明的 schema 子集 | 规则 |
| `tool_called_at_least_once` | 每个声明的工具必须被调用 ≥ min_count 次 | 规则 |
| `tool_called_with_args` | 至少一次调用参数完全匹配声明 args | 规则 |
| `tool_call_sequence` | 工具调用的相对顺序满足 `must_appear_before` 约束 | 规则 |
| `tool_efficiency` | 总工具调用次数 ≤ `case.metadata.max_calls` | 规则 |

LLM-as-judge（faithfulness / groundedness / 任务成功率）在 v0.2 加入（见 Roadmap）。

## 工程资料

| 文档 | 内容 |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 数据模型、scorer 接口、adapters 的详细说明 |
| [docs/STATE.md](docs/STATE.md) | 当前进度、已交付内容、未完成项 |
| [docs/ROADMAP.md](docs/ROADMAP.md) | 后续规划：LLM-as-judge、黄金回归、CI Gate、统计对比 |

## CI

`.github/workflows/ci.yml` 跑两件事：单元测试 + 用 deterministic agent 跑一次 suite。两条都过才合并。

## License

MIT
