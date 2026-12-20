"""
主 Agent 对话与真 SSE 轨迹流接口（app/api/chat.py）
"""

from typing import Any
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.graph import stream_career_agent_sse
from app.infra.database import get_db_session
from app.infra.llm_client import LLMClient, get_llm_client
from app.models.career import AgentTrace, UserProfile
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


@router.get("/profile")
async def get_long_term_profile(db: AsyncSession = Depends(get_db_session)) -> dict[str, Any]:
    """查看长期用户画像记忆（目标岗位、技能树、历史薄弱知识点）"""
    up = await db.get(UserProfile, "default_user")
    if not up:
        return {"target_role": "大模型应用开发实习生", "skills": [], "weak_points": []}
    return {
        "target_role": up.target_role,
        "skills": up.skill_tags_json,
        "weak_points": up.weak_points_json,
    }
