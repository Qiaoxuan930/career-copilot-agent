# AI Agent 核心架构、Function Calling 与 LangGraph 高频面经

## 1. Function Calling 的底层工作原理
大模型本身不能直接执行代码或查询数据库。Function Calling 是一个“模型决策 + 宿主执行 + Observation 回填”的多轮协议闭环：后端通过 `tools` 参数把 Pydantic 生成的 JSON Schema 发给模型；模型需要外部数据时返回带 `id`、`name` 和 JSON 字符串 `arguments` 的 `tool_calls`；宿主后端负责白名单校验、参数强校验、安全拦截并执行本地函数，再把结果以 `role="tool"` 绑定相同 `tool_call_id` 回填给模型，触发下一轮推理直至生成最终答案。

## 2. ReAct 与 Plan-and-Execute（规划-执行）范式对比
- **ReAct**：每一步按 `Thought → Action → Observation` 动态决定下一步，灵活但长链路任务容易跑偏、步数失控、成本高。
- **Plan-and-Execute（Orchestrator-Workers）**：先由 Planner 一次性把复杂需求（如“准备明天字节一面”）拆解为明确的子任务步骤清单，再由 Executor 逐步执行并由 Reflector 校验重试，全局可控性远高于纯 ReAct。
- **Routing（路由）**：在入口处用规则或轻量模型先分类分流，收窄后续工具白名单，既降本提速又隔离风险。

## 3. 为什么选用 LangGraph 而不是手写简单 while 循环？
对于简单单路径业务（如强风控工单办理），手写轻量 Function Calling Harness 更透明可控；但面对**多分支状态机、带追问上限的循环子图（如压力模拟面试）、断点持久化恢复（Checkpointer）和细粒度流式事件追踪**时，LangGraph 的 `StateGraph`、条件边和 `MemorySaver/PostgresSaver` 能大幅降低状态管理复杂度。

## 4. 生产级 Agent 九大安全与工程护栏
包括：明确任务边界（低置信度拒识转人工）、工具白名单按意图动态收窄、Pydantic 参数强校验与自愈、统一结构化错误返回、最大步数（`MAX_STEPS`）与最大运行时间（`asyncio.wait_for`）双熔断、全链路 `trace_id` 审计日志、自动化离线评测集、高风险写操作 Human-in-the-Loop 二次确认 + Redis `SETNX` 幂等锁、以及后端强注入 `user_id` 防越权与 PII 脱敏。
