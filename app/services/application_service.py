"""
投递状态机、7 天未跟进预警与转化漏斗统计服务（app/services/application_service.py）
"""

from datetime import datetime, timedelta, timezone
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.config import get_settings
from app.models.career import Application
from app.schemas.career import ApplicationCreate, ApplicationOut, ApplicationStats, ApplicationUpdate


def _is_followup_due(app_obj: Application) -> bool:
    if app_obj.status != "applied":
        return False
    updated = app_obj.updated_at
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=timezone.utc)
    days = get_settings().followup_reminder_days
    return datetime.now(timezone.utc) - updated >= timedelta(days=days)


def to_application_out(app_obj: Application) -> ApplicationOut:
    return ApplicationOut(
        id=app_obj.id,
        company=app_obj.company,
        title=app_obj.title,
        jd_id=app_obj.jd_id,
        status=app_obj.status,
        interview_time=app_obj.interview_time,
        notes=app_obj.notes,
        needs_followup=_is_followup_due(app_obj),
        created_at=app_obj.created_at.isoformat() if app_obj.created_at else "",
        updated_at=app_obj.updated_at.isoformat() if app_obj.updated_at else "",
    )


async def create_application(db: AsyncSession, req: ApplicationCreate) -> ApplicationOut:
    obj = Application(
        id=f"app_{uuid.uuid4().hex[:8]}",
        company=req.company,
        title=req.title,
        jd_id=req.jd_id,
        status=req.status,
        interview_time=req.interview_time,
        notes=req.notes,
    )
    db.add(obj)
    await db.commit()
    await db.refresh(obj)
    return to_application_out(obj)


async def list_applications(db: AsyncSession, status: str | None = None) -> list[ApplicationOut]:
    stmt = select(Application).order_by(Application.updated_at.desc())
    if status:
        stmt = stmt.where(Application.status == status)
    rows = (await db.execute(stmt)).scalars().all()
    return [to_application_out(r) for r in rows]


async def update_application(db: AsyncSession, app_id: str, req: ApplicationUpdate) -> ApplicationOut | None:
    obj = await db.get(Application, app_id)
    if not obj:
        return None
    if req.status is not None:
        obj.status = req.status
    if req.interview_time is not None:
        obj.interview_time = req.interview_time
    if req.notes is not None:
        obj.notes = req.notes
    await db.commit()
    await db.refresh(obj)
    return to_application_out(obj)


async def get_application_stats(db: AsyncSession) -> ApplicationStats:
    rows = (await db.execute(select(Application))).scalars().all()
    total = len(rows)
    by_status: dict[str, int] = {}
    followup_due = 0
    replied = 0
    interviewed = 0
    offers = 0

    for r in rows:
        by_status[r.status] = by_status.get(r.status, 0) + 1
        if _is_followup_due(r):
            followup_due += 1
        if r.status != "applied":
            replied += 1
        if r.status in {"interview_1", "interview_2", "offer"}:
            interviewed += 1
        if r.status == "offer":
            offers += 1

    return ApplicationStats(
        total=total,
        by_status=by_status,
        reply_rate_pct=round(replied / total * 100, 1) if total else 0.0,
        interview_rate_pct=round(interviewed / total * 100, 1) if total else 0.0,
        offer_rate_pct=round(offers / total * 100, 1) if total else 0.0,
        followup_due_count=followup_due,
    )
