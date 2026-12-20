# CareerCopilot Agent

**面向技术岗求职者的多工具规划型 AI Agent（LangGraph 状态机 + Hybrid RAG + 真 SSE 实时轨迹流）**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?style=flat-square&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%20StateGraph-18181B?style=flat-square)
![RAG](https://img.shields.io/badge/RAG-BM25%20%2B%20Dense%20%2B%20RRF%20%2B%20Rerank-2563EB?style=flat-square)
![Tests](https://img.shields.io/badge/Unit%20Tests-5%2F5%20Passed-15803D?style=flat-square)

---

## 项目简介

**CareerCopilot Agent** 将分散的求职动作整合为一个端到端 AI 智能体闭环：打通 **多栏 PDF/DOCX 简历结构化解析 → 可解释三维加权岗位匹配与 STAR 改写 → 中文 Hybrid RAG 面经溯源问答 → LangGraph 压力模拟面试追问子图 → 投递漏斗管理**，支持一句话触发多步任务拆解（如“帮我准备明天字节跳动的一面”）并通过 FastAPI 原生 **SSE（Server-Sent Events）** 实时推送规划步骤、工具执行轨迹与逐字流式回复。

---

## 系统架构（LangGraph 主状态机 + 面试子图 + Hybrid RAG）

```mermaid
flowchart TB
    UI["商业级 5 视图交互前端 (SSE ReadableStream)"] --> API["FastAPI 后端 (REST + text/event-stream SSE)"]

    subgraph LG["LangGraph 编排层 (StateGraph + MemorySaver Checkpointer)"]
        Mem["load_memory<br/>(注入 UserProfile 长期画像 + 活跃简历)"] --> Plan["planner<br/>(结构化拆解 1~4 步子任务)"]
        Plan --> Exec["executor<br/>(按白名单调度业务工具 + 超时隔离)"]
        Exec --> Ref{"reflector<br/>(失败重试 <= 1 次 / 推进指针)"}
        Ref -->|"未完成"| Exec
        Ref -->|"全部完成"| Resp["responder<br/>(真流式生成带 [1][2] 引用答复 + 统计 TTFT)"]
    end

    subgraph IV["模拟面试条件追问子图 (Interview Subgraph)"]
        EvalA["evaluate_answer (点评打分)"] --> RouteIV{"score < 75 且追问 < 2?"}
        RouteIV -->|"是"| FU["follow_up (深度施压追问)"]
        RouteIV -->|"否/还有题"| NextQ["next_question"]
        RouteIV -->|"全部答完"| Rep["generate_report (薄弱点回写长期画像)"]
    end

    API --> LG & IV
    Exec --> T1["多栏 PDF/DOCX 简历解析 & 三维加权匹配"]
    Exec --> T2["Hybrid RAG (jieba BM25 + Dense + RRF + Rerank)"]
    Exec --> T3["投递状态机与漏斗管理 (SQLAlchemy 2.0 Async)"]
    LG & IV & T1 & T3 --> DB[("SQLite / PostgreSQL (6 张核心表)")]
```

---

## 核心技术亮点

1. **可控 LangGraph 状态机与双层记忆**：
   - 使用 `StateGraph` 显式建模 `load_memory → planner → executor ⇄ reflector → responder`，搭配 `MemorySaver` 短期会话持久化与 `user_profiles` 长期用户画像（面试复盘与匹配缺口自动沉淀为跨会话薄弱点记忆）。
   - 独立构建**模拟面试条件追问子图**：回答得分 `< 75` 时自动深挖追问，并硬限制单题最多追问 2 轮防无限循环。
2. **中文 Hybrid RAG 与三组消融优化**：
   - 标题层级感知切分（保留 `source` 与 `section_title`）+ `jieba` 中文 BM25 + 语义向量双路召回 + **RRF 倒数排名融合（$k=60$）** + Cross-Score Rerank 精排 + 强制 `[1][2]` 原文出处引用溯源。
3. **多栏简历解析与可解释三维加权匹配**：
   - 支持 PDF（优先 PyMuPDF 双栏坐标块重排，无缝降级 `pypdf`）/ DOCX（段落+表格）/ Markdown 解析，结合 Pydantic 强结构化抽取容错自愈；
   - 拒绝纯 LLM 拍脑袋打分，采用确定性同义词归一硬技能覆盖率（45%）+ LLM 项目相关性 Rubric 评分（35%）+ 加分项覆盖率（20%）输出红/黄/绿三级缺口与 STAR 改写建议。
4. **FastAPI 原生 SSE 混合事件流**：
   - 单接口 `POST /api/v1/chat/stream` 实时推送 `plan` / `tool_end` / `token` / `done` 四类标准 SSE 事件，前端实时渲染规划清单、工具耗时与真打字机流，精确测量首字延迟（TTFT）。

---

## 量化评测与消融实验

### 1. Hybrid RAG 三组消融实验（30 题分层评测集 · 真实脚本输出）

原始报告保存在 [`eval/reports/rag_ablation_v1.json`](eval/reports/rag_ablation_v1.json)：

| 检索策略 | Recall@1（Top-1 精准命中） | Recall@3 | Recall@5 | MRR@5 | P95 检索延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense`（纯向量基线） | `83.33%` | `100.00%` | `100.00%` | `0.9167` | `< 1ms` |
| `hybrid`（BM25 + Dense + RRF $k=60$） | `90.00%` (`+6.67%`) | `100.00%` | `100.00%` | `0.9500` | `< 1ms` |
| **`hybrid_rerank`（混合 + Rerank 精排）** | **`96.67%` (`+13.34%`)** | **`100.00%`** | **`100.00%`** | **`0.9833`** | **`1ms`** |

### 2. LangGraph 多步复合任务离线评测（12 条场景 · 原始报告 [`eval/reports/agent_eval_v1.json`](eval/reports/agent_eval_v1.json)）

| 评测维度 | 实测结果 | 说明 |
| :--- | :---: | :--- |
| **整体通过率（含上游超时）** | **`91.67%` (11/12)** | 仅 1 条因上游推理模型 API 读超时异常 |
| **有效任务一次完成率** | **`100.00%` (11/11)** | 覆盖 4 步复合备考、RAG 问答、投递查询、缺口分析全场景 |
| **平均工具调用步数** | **`1.73` 步** | 单步问答 1 步直达，复杂面试备考精准拆解执行 4 步 |
| **自动化单元测试** | **`5/5` Passed** | 0 API 成本验证同义词匹配、Hybrid RAG、主状态机与面试追问上限 |

---

## 快速启动

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env   # 填入 OpenAI 兼容 API Key（阿里云百炼 / DeepSeek 等）

uvicorn app.main:app --reload --port 8001
```
- **商业级 5 视图交互前端**：`http://127.0.0.1:8001/`
- **Swagger OpenAPI 文档**：`http://127.0.0.1:8001/docs`

## 运行自动化测试与评测复现

```bash
# 1. 运行 0 API 成本单元与状态机测试（5/5 全绿）
pytest -v

# 2. 复现 30 题 Hybrid RAG 三组消融实验
python -m eval.run_rag_eval

# 3. 运行 12 条 LangGraph 多步复合任务与真 SSE TTFT 评测
python -m eval.run_agent_eval --concurrency 3
```
