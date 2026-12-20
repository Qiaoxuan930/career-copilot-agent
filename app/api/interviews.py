"""
压力模拟面试子图 API（app/api/interviews.py）
"""

from typing import Any
import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.interview_graph import build_interview_eval_subgraph, generate_interview_questions
from app.infra.database import get_db_session
from app.infra.llm_client import LLMClient, get_llm_client
from app.models.career import InterviewSession, JobDescription, Resume, UserProfile

router = APIRouter(prefix="/api/v1/interviews", tags=["mock-interview"])


class StartInterviewRequest(BaseModel):
    jd_id: str | None = None
    mode: str = Field(default="技术一面", description="技术一面 | 技术二面 | 项目深挖")


class AnswerInterviewRequest(BaseModel):
    answer: str = Field(..., min_length=2, max_length=3000)


@router.post("/start")
async def start_interview(
    req: StartInterviewRequest,
    db: AsyncSession = Depends(get_db_session),
    llm: LLMClient = Depends(get_llm_client),
) -> dict[str, Any]:
    resume = (await db.execute(select(Resume).where(Resume.is_active.is_(True)).limit(1))).scalar_one_or_none()
    jd = await db.get(JobDescription, req.jd_id) if req.jd_id else None
    if not jd:
        jd = (await db.execute(select(JobDescription).order_by(JobDescription.created_at.desc()).limit(1))).scalar_one_or_none()

    up = await db.get(UserProfile, "default_user")
    fallback_role = (up.target_role if up and up.target_role else "通用软件/技术岗位")
    resume_summary = str(resume.parsed_json) if resume else f"应聘方向：{fallback_role}，技能：{(up.skill_tags_json if up else [])}"
    jd_summary = str(jd.parsed_json) if jd else f"{fallback_role}（结合候选人经历考察核心工程基础与项目深挖）"

    questions = await generate_interview_questions(llm, resume_summary, jd_summary, req.mode)
    sid = f"iv_{uuid.uuid4().hex[:8]}"
    session = InterviewSession(
        id=sid,
        jd_id=jd.id if jd else None,
        resume_id=resume.id if resume else None,
        mode=req.mode,
        current_q_idx=0,
        follow_up_count=0,
        questions_json=questions,
        qa_history_json=[],
        status="in_progress",
    )
    db.add(session)
    await db.commit()

    return {
        "session_id": sid,
        "mode": req.mode,
        "total_questions": len(questions),
        "current_q_idx": 1,
        "current_question": questions[0],
    }


@router.post("/{session_id}/answer")
async def submit_answer(
    session_id: str,
    req: AnswerInterviewRequest,
    db: AsyncSession = Depends(get_db_session),
    llm: LLMClient = Depends(get_llm_client),
) -> dict[str, Any]:
    session = await db.get(InterviewSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    if session.status == "completed":
        return {"session_id": session_id, "status": "completed", "report": session.report_json}

    questions = session.questions_json or []
    idx = session.current_q_idx
    current_q_text = questions[idx]["question"] if idx < len(questions) else "请总结你最核心的项目难点"

    history = list(session.qa_history_json or [])
    if session.follow_up_count > 0 and history and history[-1].get("follow_up_question"):
        current_q_text = history[-1]["follow_up_question"]

    jd = await db.get(JobDescription, session.jd_id) if session.jd_id else None
    up = await db.get(UserProfile, "default_user")
    jd_ctx = str(jd.parsed_json) if jd else ((up.target_role if up and up.target_role else "通用技术岗位"))

    subgraph = build_interview_eval_subgraph(llm)
    preview_history = history + [{"q": current_q_text, "a": req.answer}]
    out = await subgraph.ainvoke(
        {
            "question": current_q_text,
            "user_answer": req.answer,
            "jd_context": jd_ctx,
            "current_q_idx": idx,
            "total_questions": len(questions),
            "follow_up_count": session.follow_up_count,
            "qa_history": preview_history,
        }
    )

    history.append(
        {
            "question": current_q_text,
            "answer": req.answer,
            "score": out.get("score"),
            "strengths": out.get("strengths"),
            "gaps": out.get("gaps"),
            "reference_answer": out.get("reference_answer"),
            "follow_up_question": out.get("follow_up_question") if out.get("next_action") == "follow_up" else "",
        }
    )
    session.qa_history_json = history

    next_action = out.get("next_action", "next_question")
    next_q_obj: dict[str, str] | None = None

    if next_action == "follow_up":
        session.follow_up_count += 1
        next_q_obj = {"type": f"深度追问 ({session.follow_up_count}/2)", "question": out.get("follow_up_question", "")}
    elif next_action == "next_question":
        session.current_q_idx += 1
        session.follow_up_count = 0
        next_q_obj = questions[session.current_q_idx]
    else:
        session.status = "completed"
        session.report_json = out.get("report")
        # 把复盘暴露的薄弱知识点持久化回写长期用户画像（跨会话记忆！）
        weak_pts = (out.get("report") or {}).get("weak_points") or []
        if weak_pts:
            up = await db.get(UserProfile, "default_user")
            if not up:
                up = UserProfile(id="default_user", weak_points_json=weak_pts[:10])
                db.add(up)
            else:
                up.weak_points_json = list(dict.fromkeys((up.weak_points_json or []) + weak_pts))[:10]

    await db.commit()

    return {
        "session_id": session_id,
        "status": session.status,
        "next_action": next_action,
        "review": {
            "score": out.get("score"),
            "strengths": out.get("strengths"),
            "gaps": out.get("gaps"),
            "reference_answer": out.get("reference_answer"),
        },
        "current_q_idx": session.current_q_idx + 1,
        "total_questions": len(questions),
        "next_question": next_q_obj,
        "report": session.report_json,
    }
