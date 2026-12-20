"""
简历解析、JD 管理与可解释匹配 API（app/api/resumes.py）
"""

from typing import Any
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.database import get_db_session
from app.infra.llm_client import LLMClient, get_llm_client
from app.models.career import JobDescription, Resume, UserProfile
from app.schemas.career import JobRequirement, MatchReport, ResumeProfile
from app.services.matcher_service import match_resume_and_jd
from app.services.parser_service import (
    extract_text_from_upload,
    parse_jd_with_llm,
    parse_resume_with_llm,
)

router = APIRouter(prefix="/api/v1", tags=["resume-and-match"])


class ResumeTextRequest(BaseModel):
    filename: str = Field(default="pasted_resume.md")
    raw_text: str = Field(..., min_length=20, description="粘贴的简历全文")


class JDCreateRequest(BaseModel):
    company: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=128)
    raw_text: str = Field(..., min_length=20, description="目标岗位 JD 全文")


class MatchRequest(BaseModel):
    resume_id: str
    jd_id: str


async def _sync_user_profile_from_resume(db: AsyncSession, profile: ResumeProfile) -> None:
    """将最新解析出的技能树同步进长期用户画像表（为 Day 2 Agent 长期记忆供数）"""
    up = await db.get(UserProfile, "default_user")
    if not up:
        up = UserProfile(
            id="default_user",
            target_role=profile.target_role,
            skill_tags_json=profile.skills,
            weak_points_json=[],
        )
        db.add(up)
    else:
        up.target_role = profile.target_role or up.target_role
        up.skill_tags_json = profile.skills


async def _save_resume(db: AsyncSession, filename: str, raw_text: str, profile: ResumeProfile) -> dict[str, Any]:
    await db.execute(update(Resume).values(is_active=False))
    rid = f"res_{uuid.uuid4().hex[:8]}"
    record = Resume(
        id=rid,
        filename=filename,
        raw_text=raw_text,
        parsed_json=profile.model_dump(),
        is_active=True,
    )
    db.add(record)
    await _sync_user_profile_from_resume(db, profile)
    await db.commit()
    return {"resume_id": rid, "filename": filename, "profile": profile.model_dump()}


@router.post("/resumes/upload")
async def upload_resume_file(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db_session),
    llm: LLMClient = Depends(get_llm_client),
) -> dict[str, Any]:
    """上传 PDF / DOCX / MD 简历文件并结构化解析落库"""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传文件为空")
    try:
        raw_text = extract_text_from_upload(file.filename or "resume.txt", data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if len(raw_text) < 20:
        raise HTTPException(status_code=400, detail="未能从文件中提取出有效文本，请检查是否为纯图片扫描件")
    profile = await parse_resume_with_llm(llm, raw_text)
    return await _save_resume(db, file.filename or "resume", raw_text, profile)


@router.post("/resumes/text")
async def create_resume_from_text(
    req: ResumeTextRequest,
    db: AsyncSession = Depends(get_db_session),
    llm: LLMClient = Depends(get_llm_client),
) -> dict[str, Any]:
    """直接粘贴 Markdown/纯文本简历进行结构化解析落库"""
    profile = await parse_resume_with_llm(llm, req.raw_text)
    return await _save_resume(db, req.filename, req.raw_text, profile)


@router.get("/resumes")
async def list_resumes(db: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    rows = (await db.execute(select(Resume).order_by(Resume.created_at.desc()))).scalars().all()
    return [
        {"resume_id": r.id, "filename": r.filename, "is_active": r.is_active, "profile": r.parsed_json}
        for r in rows
    ]


@router.post("/jds")
async def create_jd(
    req: JDCreateRequest,
    db: AsyncSession = Depends(get_db_session),
    llm: LLMClient = Depends(get_llm_client),
) -> dict[str, Any]:
    """粘贴目标岗位 JD，抽取必备技能/加分项/核心职责并落库"""
    parsed = await parse_jd_with_llm(llm, f"公司：{req.company}\n岗位：{req.title}\n{req.raw_text}")
    parsed.company = req.company
    parsed.title = req.title
    jd_id = f"jd_{uuid.uuid4().hex[:8]}"
    record = JobDescription(
        id=jd_id,
        company=req.company,
        title=req.title,
        raw_text=req.raw_text,
        parsed_json=parsed.model_dump(),
    )
    db.add(record)
    await db.commit()
    return {"jd_id": jd_id, "company": req.company, "title": req.title, "requirement": parsed.model_dump()}


@router.get("/jds")
async def list_jds(db: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    rows = (await db.execute(select(JobDescription).order_by(JobDescription.created_at.desc()))).scalars().all()
    return [{"jd_id": j.id, "company": j.company, "title": j.title, "requirement": j.parsed_json} for j in rows]


@router.post("/match", response_model=MatchReport)
async def match_resume_jd(
    req: MatchRequest,
    db: AsyncSession = Depends(get_db_session),
    llm: LLMClient = Depends(get_llm_client),
) -> MatchReport:
    """运行可解释三维加权匹配算法，输出匹配分、红黄绿缺口清单与 STAR 改写建议"""
    resume_row = await db.get(Resume, req.resume_id)
    jd_row = await db.get(JobDescription, req.jd_id)
    if not resume_row:
        raise HTTPException(status_code=404, detail=f"未找到简历 {req.resume_id}")
    if not jd_row:
        raise HTTPException(status_code=404, detail=f"未找到岗位 JD {req.jd_id}")

    resume_profile = ResumeProfile.model_validate(resume_row.parsed_json)
    jd_req = JobRequirement.model_validate(jd_row.parsed_json)
    return await match_resume_and_jd(llm, req.resume_id, req.jd_id, resume_profile, jd_req)
