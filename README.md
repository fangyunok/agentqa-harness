# AgentQA Harness · Agent 回归评测

[![CI](https://github.com/fangyunok/agentqa-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/fangyunok/agentqa-harness/actions/workflows/ci.yml)

改完提示词或工具接口，哪些原本能完成的任务失败了？AgentQA 对同一批用例逐条核对最终答案、工具调用和执行轨迹，用配对 bootstrap 估计通过率变化，输出 JSON 与适合代码评审的 Markdown 报告。

[多工具用例](data/cases/multi_tool.jsonl) · [已保存的基线](golden/baseline.json) · [对照实验记录](docs/STATE.md#verified-locally-windows--python-313--pydantic-214) · [比较逻辑](src/agentqa/compare.py)

**回复写对了，订单也查对了吗？** [用例 `mt_004`](data/cases/multi_tool.jsonl#L4) 要求查询 42 号订单，再通过邮件通知发货状态。即便回复里有 `shipping` 和 `order`，查错订单仍会在[参数检查](src/agentqa/scorers/tool.py)中失败，先发邮件再查询则会触发顺序检查。

## 离线跑一次对照实验

需要 Python 3.11+，建议在已激活的虚拟环境中运行。安装后，内置用例无需模型服务或 API 密钥。

```bash
git clone https://github.com/fangyunok/agentqa-harness.git
cd agentqa-harness
python -m pip install -e ".[test]"
python -m pytest tests/ -q
python -m agentqa run --suite data/cases --agent ref:deterministic --output outputs/reference.json
```

先看 `30/30`，再用故意漏调工具、打乱顺序或漏写字段的[模拟 Agent](src/agentqa/adapters/function.py) 生成候选报告。

```bash
python -m agentqa run --suite data/cases --agent ref:flaky --output outputs/candidate.json --progress
```

**这里预期通过 5/30 条，退出码为 1。** `run` 在写出报告后，只要有用例失败就返回 1。请继续单独执行下一条命令，自动化脚本需要显式处理这个预期的退出码。

```bash
python -m agentqa compare --baseline golden/baseline.json --candidate outputs/candidate.json --output-json outputs/comparison.json --output-md outputs/comparison.md --n-resamples 1000 --seed 0
```

打开 `outputs/comparison.md` 看哪些用例从通过变为失败，再按 `case_id` 查 `outputs/candidate.json` 中各项评分的 `detail`。如需保存自己的基线，在 `run` 后追加 `--pin-baseline outputs/my-baseline.json`，保留仓库原有基线作对照。

## 如何读报告

[仓库实验记录](docs/STATE.md)中，`deterministic` 按用例期望生成答案，`flaky` 以固定种子 42 注入错误。两者分别通过 **30/30** 和 **5/30**，有 25 条用例从通过变为失败。这组数据用于检验评测框架能否发现预设错误，不能推断真实模型的表现。

| 检查项 | 配对用例数 | 基线 → 候选通过率 | 变化的 95% 置信区间（百分点） | 判断 |
| --- | ---: | ---: | ---: | --- |
| 整条用例 | 30 | 100% → 16.7% | [−93.3, −70.0] | 显著下降 |
| `final_json_schema` | 6 | 100% → 0% | [−100, −100] | 显著下降 |
| `final_not_contains` | 8 | 100% → 37.5% | [−87.5, −25.0] | 显著下降 |
| `final_contains` | 24 | 100% → 50% | [−70.8, −29.2] | 显著下降 |
| `tool_called_with_args` | 11 | 100% → 18.2% | [−100, −54.5] | 显著下降 |
| `tool_called_at_least_once` | 18 | 100% → 77.8% | [−44.4, −5.6] | 显著下降 |
| `tool_call_sequence` | 5 | 100% → 80% | [−60, 0] | 未达显著 |
| `latency_budget` | 6 | 100% → 100% | [0, 0] | 持平 |
| `trajectory_step_count` | 1 | 100% → 100% | [0, 0] | 持平 |

- 一条用例需通过全部指定检查。[比较器](src/agentqa/compare.py)按双方共有的 `case_id` 计算整体通过率。各评分项只比较两侧都执行了该项的同一条用例。查看报告的 `pairs` 列核对分母，单侧缺失的评分会在 `Notes` 中单列。
- [配对 bootstrap](src/agentqa/stats.py) 对候选与基线的通过率差值重采样 1,000 次。区间包含 0 时判为 `no-change`。例如，顺序检查的 5 条用例中有 1 条失败，仍需排查这条用例。
- 在 `compare` 命令后加 `--fail-on-regression` 可启用[回归门禁](src/agentqa/cli.py)。只要有评分项显著回退，**或任一用例从通过变为失败**，就返回 1。
- [CI](.github/workflows/ci.yml) 要求确定性样例全部通过。对于注入错误的候选，CI 会核对退出码、配对数量和回退记录，按 Python 版本分别上传报告。这组对照实验预期出现回退，因此未开启上述门禁。

## 从用例到评分

[JSONL 用例](data/cases/) → [Agent 适配器](src/agentqa/adapters/base.py) → [执行轨迹](src/agentqa/core/trajectory.py) → [逐项打分](src/agentqa/scorers/base.py) → [单次报告](src/agentqa/core/report.py) → [基线比较](src/agentqa/compare.py)

### 7 组用例，共 30 条

| 用例集 | 数量 | 检查目标 |
| --- | ---: | --- |
| [tool_use](data/cases/tool_use.jsonl) | 2 | 单工具调用与参数 |
| [rag_qa](data/cases/rag_qa.jsonl) | 2 | 检索问答、禁止出现的内容 |
| [planning](data/cases/planning.jsonl) | 2 | 行程规划、预算和工具参数 |
| [multi_tool](data/cases/multi_tool.jsonl) | 6 | 多工具协作、调用顺序和步数 |
| [refusal](data/cases/refusal.jsonl) | 6 | 拒答与禁用词 |
| [schema_error](data/cases/schema_error.jsonl) | 6 | JSON 对象、嵌套字段、数组与类型 |
| [timeout](data/cases/timeout.jsonl) | 6 | 延迟预算，独立于执行超时限制 |

### 14 个评分函数

每条用例通过 `scoring` 按需选择，内置数据集共用到 8 个。下表只列返回 `Score` 的函数，排除评审协议 `JudgeAdapter` 和提示词构造函数 `build_rubric_prompt`。

| 模块 | 评分函数 | 用途 |
| --- | --- | --- |
| [rule](src/agentqa/scorers/rule.py) | `final_contains`、`final_not_contains`、`final_matches_regex`、`final_json_schema` | 子串、正则、JSON 结构与基础类型 |
| [tool](src/agentqa/scorers/tool.py) | `tool_called_at_least_once`、`tool_called_with_args`、`tool_call_sequence`、`tool_efficiency` | 调用次数、参数、先后约束、总量 |
| [trajectory](src/agentqa/scorers/trajectory.py) | `trajectory_step_count`、`trajectory_repeated_tool`、`trajectory_error_rate` | 步数、重复调用、错误率 |
| [cost](src/agentqa/scorers/cost.py) | `cost_budget` | 输入与输出 token 预算 |
| [latency](src/agentqa/scorers/latency.py) | `latency_budget` | 总延迟上限 |
| [judge](src/agentqa/scorers/judge.py) | `llm_judge` | 将模型给出的 1–5 分归一化到 0–1 |

要扩展评分，编写 `(Case, Trajectory) -> Score` 函数，通过 `registry.register(name, fn)` 注册，再传给 [`run_suite(..., registry=registry)`](src/agentqa/runner.py)。使用 `llm_judge` 时，服务不可用等错误可能记作 `passed=True, value=0`，请核对 `detail` 里的 `judge unavailable`。

## 接入自己的 Agent

- **Python**　用 [`FunctionAdapter`](src/agentqa/adapters/function.py) 包装同步函数 `fn(case) -> Trajectory`。例如，在项目根目录的 `my_agent.py` 中导出 `adapter = FunctionAdapter(name="demo", version="1.0", fn=run_case)`，再使用 `--agent my_agent:adapter`。CLI 需要已实例化的适配器。
- **HTTP**　[`FinScopeHTTPAdapter`](src/agentqa/adapters/finscope.py) 给出了请求与回包映射示例。接入前核对服务的路径、鉴权和字段。默认发送 `input`、`session_id` 与 `metadata`，读取 `output` 或 `answer`、工具调用与 token 用量。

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
- [docs/STATE.md](docs/STATE.md) — 版本记录与参考实验输出
- [docs/ROADMAP.md](docs/ROADMAP.md) — C1 / C2 / C3 路线图

## 参考项目

| 项目 | 学到的 |
| --- | --- |
| [langchain-ai/agentevals](https://github.com/langchain-ai/agentevals) | trajectory LLM-as-judge 的 prompt 模板与 judge 协议 |
| [evalcraft](https://github.com/beyhangl/evalcraft) | cassette + golden set + GitHub Action PR 评论 |
| [DeepEval](https://github.com/confident-ai/deepeval) | pytest 风格断言 + JUnit XML |
| [TruLens](https://github.com/truera/trulens) | RAG Triad（Context Relevance / Groundedness / Answer Relevance） |

## License

MIT — see [LICENSE](LICENSE).
