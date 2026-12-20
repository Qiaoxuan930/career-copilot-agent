"""
主 Agent 对话与真 SSE 轨迹流接口（app/api/chat.py）
"""

from typing import Any
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.graph import stream_career_agent_sse
from app.infra.database import get_db_session
from app.infra.llm_client import LLMClient, get_llm_client
from app.models.career import AgentTrace, ChatMessage, UserProfile
from app.services.rag_service import HybridRAGService, get_rag_service

router = APIRouter(prefix="/api/v1/chat", tags=["agent-chat"])


class ChatStreamRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1500, description="用户自然语言求职指令")
    thread_id: str | None = Field(default=None, description="会话线程 ID（用于 LangGraph Checkpointer 短期记忆）")


@router.post("/stream")
async def chat_stream(
    req: ChatStreamRequest,
    db: AsyncSession = Depends(get_db_session),
    llm: LLMClient = Depends(get_llm_client),
    rag: HybridRAGService = Depends(get_rag_service),
) -> StreamingResponse:
    """真 SSE 流式接口：依次实时推送 plan / tool_end / token / done 事件帧"""
    return StreamingResponse(
        stream_career_agent_sse(db=db, llm=llm, rag=rag, user_query=req.query, thread_id=req.thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/traces")
async def list_agent_traces(
    limit: int = 20,
    db: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    rows = (await db.execute(select(AgentTrace).order_by(desc(AgentTrace.id)).limit(min(limit, 50)))).scalars().all()
    return [
        {
            "trace_id": t.trace_id,
            "thread_id": t.thread_id,
            "user_query": t.user_query,
            "plan": t.plan_json,
            "tool_calls": t.tool_calls_json,
            "total_latency_ms": t.total_latency_ms,
            "status": t.status,
            "created_at": t.created_at.isoformat() if t.created_at else "",
        }
        for t in rows
    ]


@router.get("/sessions")
async def list_chat_sessions(
    limit: int = 25,
    db: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    """列出历史对话会话（按最近活跃倒序，供前端左侧边栏持久展示与回看）"""
    rows = (await db.execute(select(ChatMessage).order_by(ChatMessage.id.asc()))).scalars().all()
    sessions: dict[str, dict[str, Any]] = {}
    for m in rows:
        if m.thread_id not in sessions:
            title = m.content[:22] + ("…" if len(m.content) > 22 else "")
            sessions[m.thread_id] = {
                "thread_id": m.thread_id,
                "title": title,
                "message_count": 0,
                "last_id": m.id,
                "updated_at": m.created_at.isoformat() if m.created_at else "",
            }
        sessions[m.thread_id]["message_count"] += 1
        sessions[m.thread_id]["last_id"] = m.id
        sessions[m.thread_id]["updated_at"] = m.created_at.isoformat() if m.created_at else ""
    ordered = sorted(sessions.values(), key=lambda s: s["last_id"], reverse=True)
    return ordered[: min(limit, 50)]


@router.get("/sessions/{thread_id}")
async def get_chat_session_messages(
    thread_id: str,
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    """拉取单个会话的完整对话消息、执行步骤与引用出处"""
    rows = (
        await db.execute(select(ChatMessage).where(ChatMessage.thread_id == thread_id).order_by(ChatMessage.id.asc()))
    ).scalars().all()
    if not rows:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {
        "thread_id": thread_id,
        "messages": [
            {
                "id": m.id,
                "trace_id": m.trace_id,
                "role": m.role,
                "content": m.content,
                "plan": m.plan_json,
                "tool_calls": m.tool_calls_json,
                "citations": m.citations_json,
                "total_latency_ms": m.total_latency_ms,
                "created_at": m.created_at.isoformat() if m.created_at else "",
            }
            for m in rows
        ],
    }


@router.delete("/sessions/{thread_id}")
async def delete_chat_session(
    thread_id: str,
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, str]:
    """删除指定历史会话"""
    await db.execute(delete(ChatMessage).where(ChatMessage.thread_id == thread_id))
    await db.commit()
    return {"status": "deleted", "thread_id": thread_id}


class UpdateProfileRequest(BaseModel):
    target_role: str = Field(default="", max_length=128, description="目标求职岗位")
    skills: list[str] = Field(default_factory=list, description="技能标签列表")
    weak_points: list[str] = Field(default_factory=list, description="待补强知识点列表")


@router.get("/profile")
async def get_long_term_profile(db: AsyncSession = Depends(get_db_session)) -> dict[str, Any]:
    """查看长期用户画像记忆（目标岗位、技能树、历史薄弱知识点）"""
    up = await db.get(UserProfile, "default_user")
    if not up:
        return {"target_role": "", "skills": [], "weak_points": []}
    return {
        "target_role": up.target_role or "",
        "skills": up.skill_tags_json or [],
        "weak_points": up.weak_points_json or [],
    }


@router.put("/profile")
async def update_long_term_profile(
    req: UpdateProfileRequest,
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    """更新个人求职档案（目标岗位、技能标签、待补强知识点）"""
    clean_skills = list(dict.fromkeys(s.strip() for s in req.skills if s.strip()))[:30]
    clean_weak = list(dict.fromkeys(w.strip() for w in req.weak_points if w.strip()))[:20]
    up = await db.get(UserProfile, "default_user")
    if not up:
        up = UserProfile(
            id="default_user",
            target_role=req.target_role.strip(),
            skill_tags_json=clean_skills,
            weak_points_json=clean_weak,
        )
        db.add(up)
    else:
        up.target_role = req.target_role.strip()
        up.skill_tags_json = clean_skills
        up.weak_points_json = clean_weak
    await db.commit()
    return {
        "target_role": up.target_role,
        "skills": up.skill_tags_json,
        "weak_points": up.weak_points_json,
    }
