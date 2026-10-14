# Roadmap

## v0.2 — LLM-as-judge + 黄金回归 (Checkpoints 2)

- 黄金集管理：`golden save` / `golden compare`，把一份 run 存为基线，新 run 与之对比并按阈值门禁
- LLM-as-judge scorer：可插拔 provider（Ollama 本地优先，OpenAI 兼容端点通过环境变量切换），自带 3 个 prompt 模板：faithfulness / groundedness / 任务成功率
- Trajectory 维度：efficiency（最少工具调用数 / 实际数）、adaptivity（工具失败后的重试行为）、hallucination（断言文本是否被 observation 支撑）
- Cost scorer：把 token 折算为 ¥ / $，按 provider 与模型读取价格表
- Latency scorer：p50 / p95 + 单 case 超时分布
- Markdown 报告 + 单文件 HTML diff 报告
- case 库扩到 30+：增加拒答类、工具失败注入、超长输入、多轮会话 4 类

## v0.3 — CI gate + 统计对比 (Checkpoint 3)

- 配对 bootstrap CI：同一份 case 跑两版 prompt / 模型，给出 95% 置信区间
- McNemar 检验：配对二分类的回归显著性
- GitHub Action：跑完自动 PR 评论（学 evalcraft + DeepEval）
- JUnit XML 输出：让通用 CI runner 接入
- case 库扩到 50+：覆盖 7 类失败模式（幻觉、工具失败、参数错误、超时、拒答失败、上下文遗忘、循环陷阱）
- 内置第 3 个真实 adapter：ReAct + 本地工具

## v0.4+ — 远期

- 真实长上下文场景（多轮 ReAct）
- 第二个 LLM-judge 的双盲校准（自评与人工标签的相关性）
- 轨迹可视化（输出 HTML，单条 trajectory 可逐 step 重放）
- side-by-side 多 agent 对比页

## 非目标

- 不做 Web UI（用 Markdown 报告 + 静态 HTML 已能交付）
- 不做分布式评测（6–500 case 规模单机够用）
- 不上 PyPI（按需 `pip install -e .` 或 `PYTHONPATH=src` 即可）
- 不接 LangChain 生态（adapter 协议刻意保持框架无关）
