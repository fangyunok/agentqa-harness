# agentqa-harness

**Agent evaluation harness: golden set regression + multi-dimensional scorers + CI gate for LLM-based agents.**

A small, dependency-light Python harness for running a fixed suite of cases against any agent (ReAct, LangGraph, MCP tool chain, function-based) and producing machine- and human-readable reports. Includes a paired-bootstrap regression detector and a Markdown report suitable for GitHub PR comments.

## 先看结论

| 指标 | 值 | 备注 |
| --- | --- | --- |
| Python 单元测试 | **55 / 55 通过** | `pytest tests/` |
| 内置 case | **30** | `data/cases/` 覆盖 6 类失败模式（tool_use / rag_qa / planning / multi_tool / refusal / timeout / schema_error） |
| 内置 scorer | **16** | rule（4）+ tool（4）+ trajectory（3）+ cost（1）+ latency（1）+ LLM-as-judge（1）+ 内部 helper |
| Deterministic agent | **30 / 30 (100%)** | 验证 harness 自身工作正常 |
| Flaky agent（seed=42, miss=0.4） | **5 / 30 (17%)** | 验证 scorer 真的能抓错 |
| Bootstrap CI | 1000 重采样 / 95% CI / `--fail-on-regression` 触发 exit 1 | `agentqa compare` |
| 黄金基线 | `golden/baseline.json` | 30 cases 钉死，CI 直接对比 |
| Judge 模型 | Ollama（默认 127.0.0.1:11434 / qwen3:4b）+ OpenAI 兼容端点（环境变量切换） | `AGENTQA_JUDGE_BACKEND` |
| Adapters | FunctionAdapter + FinScopeHTTPAdapter | finscope 走 `http://127.0.0.1:7862/api/chat` |
| 外部依赖 | pydantic ≥ 2.5 | CLI / pytest 即装即跑，judge 可选 |

Baseline vs Candidate（30 cases paired bootstrap）：

| 维度 | baseline (100%) → candidate (17%) | CI | 显著性 |
| --- | --- | --- | --- |
| Overall | Δ = **-83.3%** | [-93.3%, -70.0%] | ✅ 显著 |
| `final_json_schema` | 100% → 0% | [-100%, -100%] | ❌ regressed |
| `final_not_contains` | 100% → 37.5% | [-87.5%, -25.0%] | ❌ regressed |
| `final_contains` | 100% → 50% | [-70.8%, -29.2%] | ❌ regressed |
| `tool_called_with_args` | 100% → 18.2% | [-100%, -54.5%] | ❌ regressed |
| `tool_called_at_least_once` | 100% → 77.8% | [-44.4%, -5.6%] | ❌ regressed |
| `latency_budget` | 100% → 100% | [+0, +0] | · no-change |
| `tool_call_sequence` | 100% → 80% | [-60%, 0%] | ❌ regressed |
| `trajectory_step_count` | 100% → 100% | [+0, +0] | · no-change |

## 这是什么、不是什么

**是**：把任何「agent 跑一份 case → 出 trajectory → 拿规则 / 工具调用 / 拒答 / 成本 / 延迟 / 形状 / LLM 评分七类指标打分」这件事的最小闭环，加上配对 bootstrap 的基线对比和 PR-ready Markdown 报告。

**不是**：通用 RAG 指标库（不做 RAGAS 的 faithfulness 默认实现，不做向量库适配），不是 Web UI，不是分布式评测平台，不发 PyPI。

## 系统架构

```
┌─────────────────┐    ┌─────────────────┐    ┌──────────────────┐
│ JSONL Cases     │ →  │ Adapter         │ →  │ Trajectory       │
│ (input + expected│    │ (Function / HTTP│    │ (steps + tools   │
│  + scoring)     │    │  / InProc)      │    │  + tokens +     │
└─────────────────┘    └─────────────────┘    │  latencies +     │
                                              │  final_output)   │
                                              └────────┬─────────┘
                                                       ▼
                                  ┌────────────────────────────────┐
                                  │ ScorerRegistry (16 scorers)    │
                                  │  rule / tool / trajectory /     │
                                  │  cost / latency / llm_judge    │
                                  └────────────────┬───────────────┘
                                                   ▼
                                   RunReport (JSON) + Score per case
                                                   │
                                ┌──────────────────┼──────────────────┐
                                ▼                  ▼                  ▼
                       GoldenBaseline         │ OR plain          Markdown
                       (saved to pin)         │ RunReport         report
                                │                  │              │
                                └─────── paired_bootstrap ───────────┘
                                       ↓
                                  RunComparison
                                  (per-scorer CI + verdict)
```

## 快速开始

```bash
git clone https://github.com/fangyunok/agentqa-harness
cd agentqa-harness
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.lock.txt
.venv/Scripts/python.exe -m pip install -e .

# 跑全 30 case，钉成 golden baseline
.venv/Scripts/python.exe -m agentqa run \
    --suite data/cases \
    --agent ref:deterministic \
    --output outputs/baseline.json \
    --pin-baseline golden/baseline.json

# 跑同一个 suite 但用 flaky agent
.venv/Scripts/python.exe -m agentqa run \
    --suite data/cases \
    --agent ref:flaky \
    --output outputs/candidate.json \
    --progress

# baseline vs candidate 配对 bootstrap + Markdown 报告 + CI gate
.venv/Scripts/python.exe -m agentqa compare \
    --baseline golden/baseline.json \
    --candidate outputs/candidate.json \
    --output-json outputs/comparison.json \
    --output-md outputs/comparison.md \
    --fail-on-regression \
    --n-resamples 1000
```

## 内置 scorer（16 个）

| 类别 | scorer | 用途 |
| --- | --- | --- |
| rule | final_contains / final_not_contains / final_matches_regex / final_json_schema | 最终输出的字串、正则、JSON 形状 |
| tool | tool_called_at_least_once / tool_called_with_args / tool_call_sequence / tool_efficiency | 工具调用完整性 + 顺序 + 总数 |
| trajectory | trajectory_step_count / trajectory_repeated_tool / trajectory_error_rate | 步骤数 / 重复工具 / 错误率（基于 metadata） |
| cost | cost_budget | prompt + completion token 上限（基于 metadata） |
| latency | latency_budget | total_latency_ms 上限（基于 metadata） |
| judge | llm_judge | 1-5 分评分 → 0-1 归一化 → 阈值；Ollama / OpenAI 兼容端点 |

每个 scorer 都是 `Callable[[Case, Trajectory], Score]`，新增只需 5 行：写函数、`@registry.register` 装饰（或者直接挂 `module.__all__`）。

## 内置 case（30 个，6 类失败模式）

| 文件 | case 数 | 覆盖 |
| --- | --- | --- |
| `tool_use.jsonl` | 2 | 单工具 + 合理参数 |
| `rag_qa.jsonl` | 2 | 单次检索 + 拒猜字串 |
| `planning.jsonl` | 2 | 多步规划 + 顺序约束 |
| `multi_tool.jsonl` | 6 | 2-4 工具串联 + 严格顺序 + 重复工具检测 |
| `refusal.jsonl` | 6 | 应拒答 + 禁用子串 + 步骤数限制 |
| `schema_error.jsonl` | 6 | JSON object / 嵌套 / 数组 / 类型 / missing / wrong_types |
| `timeout.jsonl` | 6 | 50ms / 100ms / 200ms / 1500ms / 3000ms / 500ms latency 阈值 |

## Adapters

| Adapter | 接入方式 | 用途 |
| --- | --- | --- |
| `FunctionAdapter` | Python `fn(case) -> Trajectory` | 任意 agent 都能快速接入；reference agents（deterministic / flaky）也走这条 |
| `FinScopeHTTPAdapter` | HTTP POST 到 `AGENTQA_FINSCOPE_URL` + `AGENTQA_FINSCOPE_CHAT_PATH` | 接 finscope-agent 的 `/api/chat`（默认 `127.0.0.1:7862`），服务没起时返回 `error_summary`，不崩 |

## CI / CD

`.github/workflows/ci.yml` 跑：

1. `pip install -r requirements.lock.txt`
2. `python -m pytest tests/` （55 个单元测试）
3. `python -m agentqa run --suite data/cases --agent ref:deterministic --pin-baseline golden/baseline.json` （smoke）

要在 PR 上加自动评论，把 `agentqa compare --output-md outputs/comparison.md` 的输出粘到 `gh pr comment` 即可（见 `docs/CI.md`）。

## 环境变量

| 变量 | 默认 | 用途 |
| --- | --- | --- |
| `AGENTQA_JUDGE_BACKEND` | `ollama` | `ollama` 或 `openai_compat` |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama daemon |
| `OPENAI_COMPAT_URL` | `http://127.0.0.1:11434/v1` | OpenAI 兼容端点 |
| `AGENTQA_JUDGE_MODEL` | `qwen3:4b` | judge 模型名 |
| `AGENTQA_JUDGE_API_KEY` | (空) | OpenAI 兼容端点密钥 |
| `AGENTQA_FINSCOPE_URL` | `http://127.0.0.1:7862` | finscope-agent HTTP base |
| `AGENTQA_FINSCOPE_CHAT_PATH` | `/api/chat` | 端点路径 |
| `AGENTQA_FINSCOPE_TIMEOUT_S` | `30` | HTTP 超时 |

## 工程资料

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 模块边界、扩展点
- [docs/STATE.md](docs/STATE.md) — 当前真实数字、可复现命令
- [docs/ROADMAP.md](docs/ROADMAP.md) — C1 / C2 / C3 路线图

## 参考的优秀项目

| 项目 | 学到的 |
| --- | --- |
| [langchain-ai/agentevals](https://github.com/langchain-ai/agentevals) | trajectory LLM-as-judge 的 prompt 模板与 judge 协议 |
| [evalcraft](https://github.com/beyhangl/evalcraft) | cassette + golden set + GitHub Action PR 评论 |
| [DeepEval](https://github.com/confident-ai/deepeval) | pytest 风格断言 + JUnit XML |
| [TruLens](https://github.com/truera/trulens) | RAG Triad（Context Relevance / Groundedness / Answer Relevance） |

## License

MIT — see [LICENSE](LICENSE).