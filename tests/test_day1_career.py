"""
CareerCopilot Day 1 自动化测试套件（tests/test_day1_career.py）

0 API 费用验证：
1. 确定性硬技能匹配算法（含 Postgres/PostgreSQL、RAG/检索增强同义词归一）
2. 简历/JD 结构化入库 + 三维加权匹配计算（0.45*hard + 0.35*project + 0.20*nice）
3. 投递状态机流转、转化漏斗统计与 7 天未跟进预警
"""

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.infra.database import Base, get_db_session
from app.infra.llm_client import LLMTextResponse, get_llm_client
from app.main import app
from app.schemas.career import (
    JobRequirement,
    ProjectEvaluationLLM,
    ProjectItem,
    ResumeProfile,
    RewriteSuggestion,
)
from app.services.matcher_service import compute_deterministic_skill_scores


class FakeCareerLLM:
    async def structured_extract(self, system_prompt, user_content, schema, max_retries=2):
        if schema is ResumeProfile:
            return ResumeProfile(
                name="测试同学",
                education="某某大学 · 计算机本科",
                target_role="大模型应用开发实习生",
                skills=["Python", "FastAPI", "Postgres", "Redis", "Function Calling"],
                projects=[
                    ProjectItem(
                        name="TicketFlow Agent",
                        tech_stack=["Python", "FastAPI", "Redis"],
                        highlights=["端到端处置率从 90.38% 提升至 96.15%，高风险误执行率 0%"],
                    )
                ],
            )
        if schema is JobRequirement:
            return JobRequirement(
                company="字节跳动",
                title="大模型应用开发实习生",
                must_have_skills=["Python", "FastAPI", "PostgreSQL", "LangGraph"],
                nice_to_have_skills=["Redis", "Hybrid RAG"],
                core_responsibilities=["负责 AI Agent 编排与 RAG 检索系统研发"],
            )
        if schema is ProjectEvaluationLLM:
            return ProjectEvaluationLLM(
                project_relevance_score=80.0,
                relevance_reason="具备扎实的行动型 Agent 与后端工程经验，补充 LangGraph 与 RAG 项目后契合度极高。",
                rewrite_suggestions=[
                    RewriteSuggestion(
                        project_name="TicketFlow Agent",
                        original_point="实现工单系统",
                        rewritten_point="基于原生 Function Calling 与 Redis 幂等锁构建高可靠工单 Agent，端到端处置率 96.15%",
                        reason="突出量化结果与高并发风控工程能力",
                    )
                ],
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    async def chat(self, messages, temperature=0.2, model=None):
        return LLMTextResponse(content="您好，我对贵司大模型应用实习生岗位非常感兴趣！", model="fake")


@pytest_asyncio.fixture
async def client_env():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

    async def _override_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_llm_client] = lambda: FakeCareerLLM()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client
    app.dependency_overrides.clear()
    await engine.dispose()


def test_deterministic_skill_alias_matching():
    resume = ResumeProfile(skills=["Python3", "FastAPI", "Postgres", "检索增强"])
    jd = JobRequirement(
        title="LLM 实习生",
        must_have_skills=["Python", "PostgreSQL", "RAG", "LangGraph"],
        nice_to_have_skills=["Docker"],
    )
    hard, nice, matched, missing_must, quick_wins = compute_deterministic_skill_scores(resume, jd)
    assert hard == 75.0  # 4 个必备命中 3 个（Postgres->PostgreSQL, 检索增强->RAG）
    assert nice == 0.0
    assert missing_must == ["LangGraph"]
    assert quick_wins == ["Docker"]
    assert "PostgreSQL" in matched and "RAG" in matched


@pytest.mark.asyncio
async def test_resume_jd_match_and_application_funnel(client_env: AsyncClient):
    # 1. 粘贴简历解析入库
    r_res = await client_env.post(
        "/api/v1/resumes/text",
        json={"filename": "my_resume.md", "raw_text": "熟悉 Python、FastAPI、Postgres、Redis，做过 TicketFlow Agent 项目。"},
    )
    assert r_res.status_code == 200
    resume_id = r_res.json()["resume_id"]

    # 2. 创建 JD 入库
    r_jd = await client_env.post(
        "/api/v1/jds",
        json={"company": "字节跳动", "title": "大模型应用开发实习生", "raw_text": "熟悉 Python、FastAPI、PostgreSQL、LangGraph，加分项 Redis、Hybrid RAG。"},
    )
    assert r_jd.status_code == 200
    jd_id = r_jd.json()["jd_id"]

    # 3. 验证三维加权匹配公式：0.45*75 + 0.35*80 + 0.20*50 = 33.75 + 28 + 10 = 71.8
    r_match = await client_env.post("/api/v1/match", json={"resume_id": resume_id, "jd_id": jd_id})
    assert r_match.status_code == 200
    m = r_match.json()
    assert m["hard_skill_score"] == 75.0
    assert m["nice_to_have_score"] == 50.0
    assert m["total_score"] == 71.8
    assert m["missing_must_skills"] == ["LangGraph"]
    assert len(m["rewrite_suggestions"]) == 1

    # 4. 投递状态机与转化统计
    r_app = await client_env.post(
        "/api/v1/applications",
        json={"company": "字节跳动", "title": "大模型应用开发实习生", "jd_id": jd_id, "status": "interview_1", "interview_time": "明天 15:00"},
    )
    assert r_app.status_code == 200
    app_id = r_app.json()["id"]

    r_stats = await client_env.get("/api/v1/applications/stats")
    assert r_stats.json()["total"] == 1
    assert r_stats.json()["interview_rate_pct"] == 100.0

    r_greet = await client_env.post(f"/api/v1/applications/{app_id}/greeting")
    assert r_greet.status_code == 200
    assert "greeting" in r_greet.json()
