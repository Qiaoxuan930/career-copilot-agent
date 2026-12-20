"""
CareerCopilot 主 Agent 状态机（app/agent/graph.py）

基于 LangGraph StateGraph + MemorySaver Checkpointer 构建：
  START → load_memory → planner → executor ⇄ reflector → responder → END

支持：
1. 一句话触发多步复合任务拆解（例如：“帮我准备明天字节跳动的一面”）
2. 工具白名单调用（query_applications / match_resume_jd / search_interview_kb / generate_prep_questions）
3. 异常捕获 + Reflector 单步自愈重试（最多 1 次，失败降级不崩溃）
4. 双层记忆：MemorySaver 短期会话持久化 + UserProfile 长期画像注入与薄弱点回写
5. 真 SSE 事件流推送（plan / tool_start / tool_end / token / done）
"""

import asyncio
from collections.abc import AsyncGenerator
import json
import time
from typing import Any
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from loguru import logger
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.state import CareerAgentState, PlanStep
from app.infra.llm_client import LLMClient
from app.models.career import AgentTrace, Application, ChatMessage, JobDescription, Resume, UserProfile
from app.schemas.career import JobRequirement, ResumeProfile
from app.services.matcher_service import compute_deterministic_skill_scores
from app.services.rag_service import HybridRAGService

# 允许 Planner 调度的 4 大业务工具白名单
ALLOWED_AGENT_TOOLS = {
    "query_applications",
    "analyze_resume_jd_gap",
    "search_interview_kb",
    "generate_mock_questions",
}


class PlanStepSchema(BaseModel):
    tool: str = Field(..., description="工具名，必须是白名单之一")
    description: str = Field(..., description="这一步要干什么（给前端展示的中文步骤名）")
    args: dict[str, Any] = Field(default_factory=dict, description="工具入参")


class PlannerOutput(BaseModel):
    steps: list[PlanStepSchema] = Field(default_factory=list, description="拆解后的有序子任务列表（0~4步）")


PLANNER_SYSTEM_PROMPT = """你是 CareerCopilot 求职智能体的任务规划器（Planner）。
根据用户需求，把复杂求职任务拆解为 1~4 个有序子任务步骤。可用工具白名单如下：
1. query_applications: 查询用户近期投递记录与面试日程。args: {"company": "可选公司关键词"}
2. analyze_resume_jd_gap: 拉取用户活跃简历与目标岗位 JD 计算匹配分与缺失技能清单。args: {"company": "可选公司关键词"}
3. search_interview_kb: 通过 Hybrid RAG 检索求职面经与八股知识库（返回带引用出处片段）。args: {"query": "检索关键词"}
4. generate_mock_questions: 汇总岗位与缺口，标记生成定制面试押题清单。args: {"focus": "重点考察方向"}

拆解策略：
- 如果用户说“帮我准备明天XX公司的一面/面试”这类复合任务，请按顺序拆解：
  query_applications → analyze_resume_jd_gap → search_interview_kb → generate_mock_questions
- 如果用户只是问单个技术面经/八股问题（如“RRF公式怎么算”），只拆 1 步：search_interview_kb。
- 如果用户只是查投递进度，只拆 1 步：query_applications。
- 严格禁止编造白名单之外的工具名。"""

_CHECKPOINTER = MemorySaver()


def build_career_graph(
    db: AsyncSession,
    llm: LLMClient,
    rag: HybridRAGService,
    run_responder_in_graph: bool = True,
):
    """编译 LangGraph StateGraph（可配置是否在图内同步生成回复，或把最终生成交由 SSE 实时流式推送）"""

    async def load_memory_node(state: CareerAgentState) -> dict[str, Any]:
        up = await db.get(UserProfile, "default_user")
        profile_dict = (
            {
                "target_role": up.target_role or "未设置",
                "skills": up.skill_tags_json,
                "weak_points": up.weak_points_json,
            }
            if up
            else {"target_role": "未设置", "skills": [], "weak_points": []}
        )
        resume = (await db.execute(select(Resume).where(Resume.is_active.is_(True)).limit(1))).scalar_one_or_none()
        resume_summary = (
            f"活跃简历({resume.filename}): 技能={resume.parsed_json.get('skills', [])}"
            if resume
            else "暂未上传简历"
        )
        return {
            "user_profile": profile_dict,
            "active_resume_summary": resume_summary,
            "step_idx": 0,
            "retry_count": 0,
            "tool_outputs": {},
            "tool_traces": [],
            "citations": [],
            "status": "running",
        }

    async def planner_node(state: CareerAgentState) -> dict[str, Any]:
        query = state["user_query"]
        ctx = f"用户画像：{state.get('user_profile')}\n{state.get('active_resume_summary')}\n用户指令：{query}"
        try:
            plan_out = await llm.structured_extract(
                system_prompt=PLANNER_SYSTEM_PROMPT,
                user_content=ctx,
                schema=PlannerOutput,
                max_retries=2,
                max_tokens=320,
            )
            valid_steps: list[PlanStep] = [
                {"tool": s.tool, "description": s.description, "args": s.args}
                for s in plan_out.steps
                if s.tool in ALLOWED_AGENT_TOOLS
            ][:4]
        except Exception as exc:
            logger.warning("Planner fallback to RAG due to error: {}", exc)
            valid_steps = [{"tool": "search_interview_kb", "description": "检索求职面经知识库", "args": {"query": query}}]

        if not valid_steps:
            valid_steps = [{"tool": "search_interview_kb", "description": "检索求职面经知识库", "args": {"query": query}}]
        return {"plan": valid_steps, "step_idx": 0}

    async def _run_tool(tool_name: str, args: dict[str, Any], state: CareerAgentState) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """执行单个白名单业务工具，返回 (输出摘要字典, 新增 citations 列表)"""
        if tool_name == "query_applications":
            company_kw = str(args.get("company", "")).strip()
            rows = (await db.execute(select(Application).order_by(Application.updated_at.desc()))).scalars().all()
            matched = [r for r in rows if (not company_kw or company_kw.lower() in r.company.lower())]
            items = [
                {
                    "id": r.id,
                    "company": r.company,
                    "title": r.title,
                    "jd_id": r.jd_id,
                    "status": r.status,
                    "interview_time": r.interview_time,
                }
                for r in matched[:5]
            ]
            return {"count": len(items), "applications": items}, []

        if tool_name == "analyze_resume_jd_gap":
            company_kw = str(args.get("company", "")).strip()
            resume_row = (await db.execute(select(Resume).where(Resume.is_active.is_(True)).limit(1))).scalar_one_or_none()
            jds = (await db.execute(select(JobDescription).order_by(JobDescription.created_at.desc()))).scalars().all()
            target_jd = next((j for j in jds if company_kw and company_kw.lower() in j.company.lower()), jds[0] if jds else None)
            if not resume_row or not target_jd:
                return {
                    "matched": False,
                    "note": "尚未同时上传简历与目标岗位 JD，将基于用户画像与知识库生成通用备考建议。",
                }, []
            resume_p = ResumeProfile.model_validate(resume_row.parsed_json)
            jd_r = JobRequirement.model_validate(target_jd.parsed_json)
            hard, nice, matched_s, missing_must, quick_wins = compute_deterministic_skill_scores(resume_p, jd_r)
            # 顺手把新发现的缺口回写到长期用户画像
            up = await db.get(UserProfile, "default_user")
            if up and missing_must:
                merged = list(dict.fromkeys((up.weak_points_json or []) + missing_must))[:10]
                up.weak_points_json = merged
                await db.commit()
            return {
                "matched": True,
                "company": target_jd.company,
                "title": target_jd.title,
                "hard_skill_score": hard,
                "nice_to_have_score": nice,
                "matched_skills": matched_s,
                "missing_must_skills": missing_must,
                "quick_win_skills": quick_wins,
            }, []

        if tool_name == "search_interview_kb":
            q = str(args.get("query") or state["user_query"])
            # 若前面已经算出简历缺失技能，自动拼接进 Query 做靶向增强检索！
            gap_out = state.get("tool_outputs", {}).get("analyze_resume_jd_gap", {})
            missing = gap_out.get("missing_must_skills") or []
            if missing and len(q) < 60:
                q = f"{q} {' '.join(missing[:3])}"
            search_res = rag.search(query=q, top_k=4, mode="hybrid_rerank")
            cites = [c.model_dump() for c in search_res.chunks]
            return {
                "query_used": q,
                "hits": len(cites),
                "latency_ms": search_res.latency_ms,
                "top_sections": [f"{c['source']}#{c['section_title']}" for c in cites],
            }, cites

        if tool_name == "generate_mock_questions":
            focus = str(args.get("focus") or "核心项目深挖与高频八股")
            return {"focus": focus, "instruction": "请在最终回复中输出 5 道靶向模拟面试题（含答题要点与缺口急救清单）"}, []

        raise ValueError(f"工具 {tool_name} 不在白名单内")

    async def executor_node(state: CareerAgentState) -> dict[str, Any]:
        plan = state.get("plan", [])
        idx = state.get("step_idx", 0)
        if idx >= len(plan):
            return {}

        step = plan[idx]
        tool_name = step["tool"]
        t0 = time.perf_counter()
        traces = list(state.get("tool_traces", []))
        outputs = dict(state.get("tool_outputs", {}))
        citations = list(state.get("citations", []))
        retry_count = state.get("retry_count", 0)

        try:
            out, new_cites = await asyncio.wait_for(_run_tool(tool_name, step.get("args", {}), state), timeout=15.0)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            outputs[tool_name] = out
            if new_cites:
                citations = new_cites
            traces.append(
                {
                    "step": idx + 1,
                    "tool": tool_name,
                    "description": step["description"],
                    "args": step.get("args", {}),
                    "ok": True,
                    "latency_ms": latency_ms,
                    "summary": out,
                }
            )
            return {
                "step_idx": idx + 1,
                "retry_count": 0,
                "tool_outputs": outputs,
                "tool_traces": traces,
                "citations": citations,
            }
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            traces.append(
                {
                    "step": idx + 1,
                    "tool": tool_name,
                    "description": step["description"],
                    "args": step.get("args", {}),
                    "ok": False,
                    "latency_ms": latency_ms,
                    "error": str(exc),
                }
            )
            if retry_count < 1:
                return {"retry_count": retry_count + 1, "tool_traces": traces}
            # 超过单步重试上限 → 优雅跳过继续下一步，绝不整体崩溃
            return {"step_idx": idx + 1, "retry_count": 0, "tool_traces": traces, "status": "degraded"}

    def reflector_route(state: CareerAgentState) -> str:
        plan = state.get("plan", [])
        idx = state.get("step_idx", 0)
        if idx < len(plan):
            return "executor"
        return "responder" if run_responder_in_graph else END

    async def responder_node(state: CareerAgentState) -> dict[str, Any]:
        messages = build_responder_messages(state)
        resp = await llm.chat(messages=messages, temperature=0.3, max_tokens=700)
        return {"final_answer": resp.content, "status": "completed"}

    builder = StateGraph(CareerAgentState)
    builder.add_node("load_memory", load_memory_node)
    builder.add_node("planner", planner_node)
    builder.add_node("executor", executor_node)
    if run_responder_in_graph:
        builder.add_node("responder", responder_node)

    builder.add_edge(START, "load_memory")
    builder.add_edge("load_memory", "planner")
    builder.add_edge("planner", "executor")
    builder.add_conditional_edges(
        "executor",
        reflector_route,
        {"executor": "executor", "responder": "responder"} if run_responder_in_graph else {"executor": "executor", END: END},
    )
    if run_responder_in_graph:
        builder.add_edge("responder", END)

    return builder.compile(checkpointer=_CHECKPOINTER)


def build_responder_messages(
    state: CareerAgentState,
    chat_history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    citations = state.get("citations", [])
    cite_text = "\n\n".join(
        f"[{c['rank']}] 来源：{c['source']} · {c['section_title']}\n{c['content']}" for c in citations
    )
    user_prompt = (
        f"【用户需求】\n{state['user_query']}\n\n"
        f"【长期用户画像】\n{json.dumps(state.get('user_profile', {}), ensure_ascii=False)}\n\n"
        f"【各工具执行结果】\n{json.dumps(state.get('tool_outputs', {}), ensure_ascii=False, indent=2)}\n\n"
        f"【Hybrid RAG 检索到的参考资料】\n{cite_text or '无知识库检索片段'}\n\n"
        "请汇总以上所有信息，给出结构清晰、干货满满、可直接执行的求职答复。"
        "若引用了检索资料中的观点，请在句末标注 [1]、[2] 对应来源编号；严禁编造用户不存在的项目或投递记录。"
    )
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": "你是资深 AI 技术岗求职教练 CareerCopilot，回答结构清晰、直击面试考点且严格基于事实与引用。"}
    ]
    if chat_history:
        msgs.extend(chat_history[-6:])
    msgs.append({"role": "user", "content": user_prompt})
    return msgs


def _sse_frame(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_career_agent_sse(
    db: AsyncSession,
    llm: LLMClient,
    rag: HybridRAGService,
    user_query: str,
    thread_id: str | None = None,
) -> AsyncGenerator[str, None]:
    """
    真 SSE 混合事件流生成器：
    1. 运行 LangGraph (load_memory → planner → executor ⇄ reflector) 并按节点实时推送 plan / tool_end
    2. 调用 AsyncOpenAI(stream=True) 逐 token 推送最终回答，精确计算 TTFT（首字延迟）
    3. 落库 agent_traces 审计表并发送 done 事件
    """
    t0 = time.perf_counter()
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"
    tid = thread_id or f"th_{uuid.uuid4().hex[:8]}"

    graph = build_career_graph(db=db, llm=llm, rag=rag, run_responder_in_graph=False)
    init_state: CareerAgentState = {
        "trace_id": trace_id,
        "thread_id": tid,
        "user_query": user_query,
    }
    config = {"configurable": {"thread_id": tid}, "recursion_limit": 12}

    merged_state: dict[str, Any] = dict(init_state)

    async for update in graph.astream(init_state, config=config, stream_mode="updates"):
        for node_name, delta in update.items():
            if isinstance(delta, dict):
                merged_state.update(delta)

            if node_name == "planner":
                steps = merged_state.get("plan", [])
                yield _sse_frame(
                    "plan",
                    {
                        "trace_id": trace_id,
                        "thread_id": tid,
                        "steps": [{"tool": s["tool"], "description": s["description"]} for s in steps],
                    },
                )
            elif node_name == "executor":
                traces = merged_state.get("tool_traces", [])
                if traces:
                    latest = traces[-1]
                    yield _sse_frame("tool_end", latest)

    # 先从数据库加载同一会话的历史上下文（支持刷新或服务重启后多轮续聊）
    hist_rows = (
        await db.execute(select(ChatMessage).where(ChatMessage.thread_id == tid).order_by(ChatMessage.id))
    ).scalars().all()
    chat_history = [{"role": m.role, "content": m.content} for m in hist_rows[-6:]]

    # 阶段 2：真流式生成最终回复并统计真实 TTFT（区分流式生成 TTFT 与端到端 TTFT）
    messages = build_responder_messages(merged_state, chat_history=chat_history)  # type: ignore[arg-type]
    t_stream_start = time.perf_counter()
    stream_ttft_ms: int | None = None
    e2e_ttft_ms: int | None = None
    full_chunks: list[str] = []

    stream_kwargs: dict[str, Any] = {
        "model": llm.default_model,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 750,
        "stream": True,
    }
    extra = llm._extra_body(disable_thinking=True)
    if extra:
        stream_kwargs["extra_body"] = extra
    stream = await llm.client.chat.completions.create(**stream_kwargs)
    async for chunk in stream:
        if not chunk.choices:
            continue
        delta_text = chunk.choices[0].delta.content or ""
        if delta_text:
            if stream_ttft_ms is None:
                stream_ttft_ms = int((time.perf_counter() - t_stream_start) * 1000)
                e2e_ttft_ms = int((time.perf_counter() - t0) * 1000)
            full_chunks.append(delta_text)
            yield _sse_frame("token", {"delta": delta_text})

    total_ms = int((time.perf_counter() - t0) * 1000)
    final_answer = "".join(full_chunks)

    # 落库执行轨迹审计表 + 持久化对话消息（刷新页面后可完整回看）
    plan_steps = [{"tool": s["tool"], "description": s["description"]} for s in merged_state.get("plan", [])]
    db.add(
        AgentTrace(
            trace_id=trace_id,
            thread_id=tid,
            user_query=user_query,
            plan_json=[s["description"] for s in plan_steps],
            tool_calls_json=merged_state.get("tool_traces", []),
            total_tokens=0,
            total_latency_ms=total_ms,
            status="completed",
        )
    )
    db.add(ChatMessage(thread_id=tid, trace_id=trace_id, role="user", content=user_query))
    db.add(
        ChatMessage(
            thread_id=tid,
            trace_id=trace_id,
            role="assistant",
            content=final_answer,
            plan_json=plan_steps,
            tool_calls_json=merged_state.get("tool_traces", []),
            citations_json=merged_state.get("citations", []),
            total_latency_ms=total_ms,
        )
    )
    await db.commit()

    yield _sse_frame(
        "done",
        {
            "trace_id": trace_id,
            "thread_id": tid,
            "ttft_ms": stream_ttft_ms or total_ms,
            "e2e_ttft_ms": e2e_ttft_ms or total_ms,
            "total_latency_ms": total_ms,
            "citations": merged_state.get("citations", []),
            "answer_length": len(final_answer),
        },
    )
