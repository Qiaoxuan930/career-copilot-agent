"""
CareerCopilot 领域强类型 Pydantic 模型（app/schemas/career.py）
"""

from typing import Literal
from pydantic import BaseModel, Field


class ProjectItem(BaseModel):
    name: str = Field(..., description="项目名称")
    role: str = Field(default="个人开发者", description="担任角色")
    tech_stack: list[str] = Field(default_factory=list, description="使用的核心技术栈")
    highlights: list[str] = Field(default_factory=list, description="项目核心亮点与量化成果")


class ResumeProfile(BaseModel):
    name: str = Field(default="候选人", description="姓名或称呼")
    education: str = Field(default="", description="学历、学校与专业摘要")
    target_role: str = Field(default="", description="求职意向（简历未明确写明则留空）")
    skills: list[str] = Field(default_factory=list, description="掌握的技术栈与工具列表")
    projects: list[ProjectItem] = Field(default_factory=list, description="核心项目经历")
    internships: list[str] = Field(default_factory=list, description="实习或工作经历摘要")


class JobRequirement(BaseModel):
    company: str = Field(default="目标公司", description="招聘公司名称")
    title: str = Field(..., description="岗位名称")
    must_have_skills: list[str] = Field(default_factory=list, description="必备硬技能关键词")
    nice_to_have_skills: list[str] = Field(default_factory=list, description="加分项技能关键词")
    min_degree: str = Field(default="本科及以上", description="最低学历要求")
    core_responsibilities: list[str] = Field(default_factory=list, description="核心岗位职责")


class RewriteSuggestion(BaseModel):
    project_name: str = Field(..., description="要改写的项目名")
    original_point: str = Field(..., description="原简历要点")
    rewritten_point: str = Field(..., description="针对该 JD 用 STAR + 量化成果改写后的要点")
    reason: str = Field(..., description="为什么这样改更能打动该岗位面试官")


class ProjectEvaluationLLM(BaseModel):
    project_relevance_score: float = Field(ge=0.0, le=100.0, description="项目与 JD 职责的相关性打分（0~100）")
    relevance_reason: str = Field(..., description="相关性评分依据")
    rewrite_suggestions: list[RewriteSuggestion] = Field(default_factory=list, description="2~4 条 STAR 逐条改写建议")


class MatchReport(BaseModel):
    resume_id: str
    jd_id: str
    total_score: float = Field(..., description="综合匹配分（0~100）")
    hard_skill_score: float = Field(..., description="硬技能覆盖率得分（权重 45%）")
    project_relevance_score: float = Field(..., description="项目相关性得分（权重 35%）")
    nice_to_have_score: float = Field(..., description="加分项覆盖率得分（权重 20%）")
    matched_skills: list[str] = Field(default_factory=list, description="绿色：已具备的核心技能")
    missing_must_skills: list[str] = Field(default_factory=list, description="红色：硬性缺失技能")
    quick_win_skills: list[str] = Field(default_factory=list, description="黄色：加分项/可快速补齐技能")
    relevance_reason: str = ""
    rewrite_suggestions: list[RewriteSuggestion] = Field(default_factory=list)


AppStatus = Literal["applied", "written_test", "interview_1", "interview_2", "offer", "rejected"]


class ApplicationCreate(BaseModel):
    company: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=128)
    jd_id: str | None = None
    status: AppStatus = "applied"
    interview_time: str | None = Field(default=None, description="如：2026-12-21 15:00")
    notes: str = ""


class ApplicationUpdate(BaseModel):
    status: AppStatus | None = None
    interview_time: str | None = None
    notes: str | None = None


class ApplicationOut(BaseModel):
    id: str
    company: str
    title: str
    jd_id: str | None
    status: str
    interview_time: str | None
    notes: str
    needs_followup: bool = False
    created_at: str
    updated_at: str


class ApplicationStats(BaseModel):
    total: int
    by_status: dict[str, int]
    reply_rate_pct: float
    interview_rate_pct: float
    offer_rate_pct: float
    followup_due_count: int
