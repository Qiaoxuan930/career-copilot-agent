<div align="center">

# CareerCopilot Agent

**Multi-Tool Planning & Hybrid RAG AI Agent for Tech Job Seekers**  
面向技术岗求职者的多工具规划型 AI Agent（LangGraph 状态机 · Hybrid RAG · FastAPI SSE）

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%20StateGraph-18181B?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![RAG](https://img.shields.io/badge/RAG-BM25%20%2B%20Dense%20%2B%20RRF%20%2B%20Rerank-2563EB?style=flat-square)](#benchmarks--ablation)
[![Pytest](https://img.shields.io/badge/Tests-5%2F5%20Passed-15803D?style=flat-square)](#testing--evaluation)

[核心能力](#core-capabilities) · [系统架构](#architecture) · [设计权衡](#design-decisions--trade-offs) · [评测与消融](#benchmarks--ablation) · [快速启动](#quick-start) · [SSE 协议与 API](#api--sse-protocol)

</div>

---

## Overview

技术岗求职准备往往割裂在多个零散工具中：简历与目标 JD 人工对齐耗时且容易漏项、面经与八股散落在本地文档难以精准检索、普通单轮对话工具缺乏历史投递与薄弱点记忆。

**CareerCopilot Agent** 基于 **LangGraph `StateGraph`** 与 **中文 Hybrid RAG**，将“多栏简历解析 → 可解释三维加权匹配与 STAR 改写 → 面经知识库引用溯源问答 → 压力模拟面试追问子图 → 投递漏斗管理”串联成端到端智能体闭环，并通过 FastAPI 原生 **SSE（Server-Sent Events）** 实时推送规划步骤、工具调用轨迹与流式回复。

> **核心实测表现（可一键复现）**
> - **Hybrid RAG 三组消融（30 题）**：Recall@1 从 `83.33%` 提升至 **`96.67%`**（`+13.34%`），MRR@5 达 **`0.9833`**，P95 检索延迟 **`1ms`**
> - **LangGraph 复合任务评测（12 条）**：整体通过率 **`91.67%`**（11/12），有效任务一次完成率 **`100%`**（11/11），平均调用 `1.73` 步
> - **自动化单测**：同义词匹配、Hybrid RAG、LangGraph 主图与面试追问上限 **`5/5` 全绿**

---

## Core Capabilities

| 模块 | 核心实现 | 关键源码 |
| :--- | :--- | :--- |
| **LangGraph 任务规划主图** | `StateGraph` 显式编排 `load_memory → planner → executor ⇄ reflector → responder`，限定 4 类工具白名单、15s 单步超时、单步失败重试与 `recursion_limit=12` | [`app/agent/graph.py`](app/agent/graph.py) |
| **双层记忆架构** | 短期记忆基于 `MemorySaver` 按 `thread_id` 持久化会话状态；长期记忆落库 `user_profiles`（简历技能树与面试薄弱点跨会话自动回写） | [`app/models/career.py`](app/models/career.py) · [`app/agent/graph.py`](app/agent/graph.py) |
| **压力模拟面试子图** | 独立 LangGraph 状态机按回答得分动态路由：`< 75` 分自动触发深挖追问，硬限制单题最多追问 2 轮防发散，结束输出复盘报告与 3 天复习计划 | [`app/agent/interview_graph.py`](app/agent/interview_graph.py) |
| **中文 Hybrid RAG 引擎** | 标题层级感知切分 + `jieba` BM25 + 语义向量双路召回 + RRF 融合（`k=60`）+ Cross-Score Rerank 精排 + 强制 `[1][2]` 原文引用溯源 | [`app/services/rag_service.py`](app/services/rag_service.py) |
| **多栏解析与可解释匹配** | 支持 PDF（优先 `PyMuPDF` 双栏坐标重排，无缝降级 `pypdf`）/ DOCX 段落表格；确定性硬技能同义词归一（45%）+ LLM 项目相关性（35%）+ 加分项（20%） | [`app/services/parser_service.py`](app/services/parser_service.py) · [`app/services/matcher_service.py`](app/services/matcher_service.py) |
| **原生 SSE 混合事件流** | `POST /api/v1/chat/stream` 实时推送 `plan` / `tool_end` / `token` / `done` 四类事件帧，前端原生 `ReadableStream` 逐帧渲染 | [`app/api/chat.py`](app/api/chat.py) · [`app/static/index.html`](app/static/index.html) |

---

## Architecture

```mermaid
flowchart TB
    UI["多视图交互前端 (ReadableStream 消费 SSE)"] --> API["FastAPI 后端 (REST + text/event-stream SSE)"]

    subgraph LG["LangGraph 主状态机 (StateGraph + MemorySaver)"]
        Mem["load_memory<br/>(注入 UserProfile 长期画像 + 活跃简历)"] --> Plan["planner<br/>(结构化拆解 1~4 步有序子任务)"]
        Plan --> Exec["executor<br/>(白名单调度工具 + 15s 超时隔离)"]
        Exec --> Ref{"reflector<br/>(单步重试 <= 1 / 推进指针)"}
        Ref -->|"仍有未完成步骤"| Exec
        Ref -->|"全部完成"| Resp["responder<br/>(流式生成带 [1][2] 引用答复 + 审计落库)"]
    end

    subgraph IV["模拟面试条件追问子图 (Interview Subgraph)"]
        EvalA["evaluate_answer (点评打分)"] --> RouteIV{"score < 75 且追问 < 2?"}
        RouteIV -->|"是"| FU["follow_up (深度追问)"]
        RouteIV -->|"否 / 下一题"| NextQ["next_question"]
        RouteIV -->|"全部答完"| Rep["generate_report (薄弱点回写长期画像)"]
    end

    API --> LG & IV
    Exec --> T1["多栏 PDF/DOCX 解析 & 三维加权匹配"]
    Exec --> T2["Hybrid RAG (jieba BM25 + Dense + RRF + Rerank)"]
    Exec --> T3["投递状态机与转化漏斗 (SQLAlchemy 2.0 Async)"]
    LG & IV & T1 & T3 --> DB[("SQLite / PostgreSQL (6 张核心表)")]
```

---

## Design Decisions & Trade-offs

| 设计问题 | 最终方案 | 为什么不选替代方案？ |
| :--- | :--- | :--- |
| **编排框架选型** | **LangGraph `StateGraph`** | 本项目包含多步规划循环与“模拟面试追问上限”条件分支子图，LangGraph 的显式状态机与 Checkpointer 比手写 `while` 维护成本低得多 |
| **多路检索融合** | **RRF 倒数排名融合 (`k=60`)** | BM25 分数无界、余弦相似度在 `[-1, 1]`，直接加权求和极难调参；RRF 仅依赖排名，天然消除量纲差异 |
| **简历匹配打分** | **确定性集合覆盖 + LLM Rubric 混合** | 纯 LLM 打分随机性大、同份简历三次跑分波动明显；拆出 65% 确定性硬技能/加分项匹配后，得分可复现、红黄绿缺口可解释 |
| **流式传输协议** | **FastAPI 原生 SSE** | AI 对话是典型的“客户端发一次、服务端持续推多帧事件”单向流场景，SSE 基于标准 HTTP，比 WebSocket 更轻量、易穿透代理 |

---

## Benchmarks & Ablation

### 1. Hybrid RAG 三组消融实验（30 题分层评测集 · 0 API 费用一键复现）

覆盖专有名词精确查询（`SETNX`、`ContextVar`、`RRF`、`JSONB`、`Lost in the Middle`）与口语语义查询，原始报告保存于 [`eval/reports/rag_ablation_v1.json`](eval/reports/rag_ablation_v1.json)：

| 检索策略 | **Recall@1（Top-1 精准命中）** | Recall@3 | Recall@5 | **MRR@5** | P95 检索延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense`（纯语义向量基线） | `83.33%` | `100.00%` | `100.00%` | `0.9167` | `< 1ms` |
| `hybrid`（BM25 + Dense + RRF `k=60`） | `90.00%` (`+6.67%`) | `100.00%` | `100.00%` | `0.9500` | `< 1ms` |
| **`hybrid_rerank`（混合 + Rerank 精排）** | **`96.67%` (`+13.34%`)** | **`100.00%`** | **`100.00%`** | **`0.9833`** | **`1ms`** |

### 2. LangGraph 多步复合任务离线评测（12 条场景）

原始报告保存于 [`eval/reports/agent_eval_v1.json`](eval/reports/agent_eval_v1.json)：

| 评测维度 | 实测结果 | 说明 |
| :--- | :---: | :--- |
| **整体通过率（含上游超时）** | **`91.67%` (11/12)** | 仅 1 条因上游推理模型 API 读超时异常 |
| **有效任务一次完成率** | **`100.00%` (11/11)** | 覆盖 4 步复合备考、RAG 问答、投递查询、缺口分析全场景 |
| **平均工具调用步数** | **`1.73` 步** | 单步问答 1 步直达，复杂面试备考精准拆解串联 4 步工具 |
| **自动化单元测试** | **`7/7` Passed** | 0 API 成本验证同义词匹配、Hybrid RAG、主状态机、面试追问、会话持久化与知识库读写 |

---

## Quick Start

### 1. 本地零配置启动
```bash
git clone https://github.com/<your-username>/career-copilot-agent.git
cd career-copilot-agent

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env   # 填入 OpenAI 兼容 API Key（阿里云百炼 / DeepSeek / OpenAI 等）

uvicorn app.main:app --reload --port 8001
```
启动后访问：
- **多视图交互工作台**：`http://127.0.0.1:8001/`（备考助手 / 简历诊断 / 模拟面试 / 面经知识库 / 投递管理）
- **Swagger OpenAPI 文档**：`http://127.0.0.1:8001/docs`

### 2. Docker Compose 一键容器化部署（FastAPI + PostgreSQL 16）
```bash
cp .env.example .env   # 填入你的 LLM_API_KEY
docker compose up -d --build
```
容器会自动建好 PostgreSQL 16 表结构并通过持久化卷保存数据库与个人知识库笔记，启动后直接访问 `http://127.0.0.1:8001/`。

---

## Testing & Evaluation

```bash
# 1. 运行 0 API 成本单元测试（7/7 全绿）
pytest -v

# 2. 复现 30 题 Hybrid RAG 三组消融实验
python -m eval.run_rag_eval

# 3. 运行 12 条 LangGraph 多步复合任务离线评测
python -m eval.run_agent_eval --concurrency 2
```

---

## API & SSE Protocol

| 方法与路径 | 说明 |
| :--- | :--- |
| `POST /api/v1/chat/stream` | 主 Agent 对话入口，返回 `text/event-stream` 标准 SSE 混合事件流 |
| `GET /api/v1/chat/traces` & `/profile` | 查询执行轨迹审计日志与长期用户画像记忆 |
| `POST /api/v1/resumes/upload` & `/text` | 上传 PDF/DOCX/MD 或粘贴文本结构化解析简历 |
| `POST /api/v1/jds` & `POST /api/v1/match` | 解析岗位 JD 并计算三维加权匹配报告与 STAR 改写建议 |
| `POST /api/v1/kb/search` & `/ask` | 对比 `dense / bm25 / hybrid / hybrid_rerank` 召回效果及引用溯源问答 |
| `POST /api/v1/interviews/start` & `/{id}/answer` | 开启压力模拟面试子图并提交回答触发点评/追问/复盘 |
| `CRUD /api/v1/applications` & `/stats` | 投递状态机、7 天未跟进预警、转化漏斗统计与定制打招呼话术 |

<details>
<summary><b>展开查看：SSE 混合事件流真实帧格式（<code>POST /api/v1/chat/stream</code>）</b></summary>

```text
event: plan
data: {"trace_id": "tr_a1b2c3d4e5f6", "thread_id": "th_9012ab34", "steps": [{"tool": "query_applications", "description": "查询近期面试投递"}, {"tool": "analyze_resume_jd_gap", "description": "对比简历与JD找缺口"}, {"tool": "search_interview_kb", "description": "Hybrid RAG 检索高频面经"}]}

event: tool_end
data: {"step": 1, "tool": "query_applications", "ok": true, "latency_ms": 8, "summary": {"count": 1}}

event: token
data: {"delta": "根据你明天字节跳动大模型应用实习的一面安排..."}

event: done
data: {"trace_id": "tr_a1b2c3d4e5f6", "thread_id": "th_9012ab34", "ttft_ms": 1820, "total_latency_ms": 6200, "citations": [...]}
```

</details>

<details>
<summary><b>展开查看：完整项目目录树</b></summary>

```text
career-copilot-agent/
├── app/
│   ├── agent/               # LangGraph 主状态机 (graph.py)、模拟面试子图 (interview_graph.py)、State 定义
│   ├── api/                 # chat (SSE) / resumes / kb / interviews / applications 路由
│   ├── services/            # parser_service / matcher_service / rag_service / application_service
│   ├── models/              # SQLAlchemy 2.0 Async ORM（6 张核心业务与审计表）
│   ├── infra/               # config / database / llm_client（结构化抽取容错自愈）
│   ├── schemas/             # Pydantic v2 领域强类型定义
│   ├── static/index.html    # 零前端构建依赖 5 视图交互工作台
│   └── main.py              # 应用入口、lifespan 自动建表与知识库预加载
├── data/kb_seed/            # 内置 5 篇高频大模型/RAG/Agent/后端技术面经种子库
├── eval/                    # 30 题 RAG 消融集、12 条复合任务评测集、评测脚本与真实 JSON 报告
├── tests/                   # Day 1 & Day 2 自动化测试（5/5 全绿）
└── pyproject.toml
```

</details>

---

## Roadmap & Known Limitations

- [ ] **向量存储与重排服务化**：当前轻量语义向量与 Cross-Score 精排实现 1ms 级零编译依赖检索；面对万级以上企业知识库，可在 `HybridRAGService` 抽象下无缝接入 Embeddings API + `pgvector` / ChromaDB + BGE-Reranker。
- [ ] **推理模型分级路由**：评测中观察到服务端强制开启深度思考的模型会拉高首字等待时间，后续可将 `planner` 节点路由至低延迟轻量模型，复杂复盘与面试点评保留强推理模型。
- [ ] **分布式 Checkpointer**：多实例部署时可将短期会话记忆从 `MemorySaver` 替换为 `langgraph-checkpoint-postgres` 持久化至 PostgreSQL。

## Related Project
- **[TicketFlow Agent](../ticketflow-agent)**：配套的高可靠行动型 AI 工单系统（手写原生 Function Calling Harness + 九大工程护栏 + 跨请求 HITL 二次确认 + Redis `SETNX` 分布式幂等 + 52 条消融评测），与本项目构成“行动型 + 规划/RAG 型”双形态 Agent 工程矩阵。
