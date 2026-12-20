"""
投递进度状态机与定制话术 API（app/api/applications.py）
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.database import get_db_session
from app.infra.llm_client import LLMClient, get_llm_client
from app.models.career import Application, JobDescription, Resume
from app.schemas.career import ApplicationCreate, ApplicationOut, ApplicationStats, ApplicationUpdate
from app.services.application_service import (
    create_application,
    get_application_stats,
    list_applications,
    update_application,
)

router = APIRouter(prefix="/api/v1/applications", tags=["applications"])


@router.post("", response_model=ApplicationOut)
async def add_application(
    req: ApplicationCreate,
    db: AsyncSession = Depends(get_db_session),
) -> ApplicationOut:
    return await create_application(db, req)


@router.get("", response_model=list[ApplicationOut])
async def get_applications(
    status: str | None = None,
    db: AsyncSession = Depends(get_db_session),
) -> list[ApplicationOut]:
    return await list_applications(db, status=status)


@router.get("/stats", response_model=ApplicationStats)
async def applications_stats(
    db: AsyncSession = Depends(get_db_session),
) -> ApplicationStats:
    return await get_application_stats(db)


@router.patch("/{app_id}", response_model=ApplicationOut)
async def patch_application(
    app_id: str,
    req: ApplicationUpdate,
    db: AsyncSession = Depends(get_db_session),
) -> ApplicationOut:
    updated = await update_application(db, app_id, req)
    if not updated:
        raise HTTPException(status_code=404, detail=f"未找到投递记录 {app_id}")
    return updated


@router.post("/{app_id}/greeting")
async def generate_greeting(
    app_id: str,
    db: AsyncSession = Depends(get_db_session),
    llm: LLMClient = Depends(get_llm_client),
) -> dict[str, str]:
    """结合活跃简历与目标岗位生成 Boss 直聘/牛客 120 字以内高回复率打招呼话术"""
    app_obj = await db.get(Application, app_id)
    if not app_obj:
        raise HTTPException(status_code=404, detail=f"未找到投递记录 {app_id}")

    resume = (await db.execute(select(Resume).where(Resume.is_active.is_(True)).limit(1))).scalar_one_or_none()
    jd = await db.get(JobDescription, app_obj.jd_id) if app_obj.jd_id else None

    prompt = (
        f"请为候选人写一段发给 {app_obj.company}「{app_obj.title}」招聘负责人的 Boss 直聘打招呼话术。\n"
        f"要求：120 字以内、直接亮出最匹配的项目与量化成果、礼貌干练、不套话。\n"
        f"候选人简历摘要：{resume.parsed_json if resume else '大模型应用开发方向候选人'}\n"
        f"岗位要求摘要：{jd.parsed_json if jd else app_obj.title}"
    )
    resp = await llm.chat(
        messages=[
            {"role": "system", "content": "你是擅长写高回复率技术求职打招呼话术的资深职业顾问。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.5,
    )
    return {"application_id": app_id, "greeting": resp.content}
