"""
可解释三维加权简历-JD 匹配引擎（app/services/matcher_service.py）

对应 SUP-05 核心公式：
  TotalScore = 0.45 * hard_skill_score + 0.35 * project_relevance_score + 0.20 * nice_to_have_score
- 硬技能与加分项采用“同义词规范化 + 确定性集合匹配”，保证打分高度可解释与可复现；
- 项目相关性与 STAR 改写建议交由 LLM 按 Rubric 强结构化输出。
"""

import json

from app.infra.llm_client import LLMClient
from app.schemas.career import JobRequirement, MatchReport, ProjectEvaluationLLM, ResumeProfile

# 技术术语同义词归一映射表（避免 "Postgres" vs "PostgreSQL" 被误判为缺失）
SKILL_ALIASES: dict[str, set[str]] = {
    "python": {"python", "python3", "asyncio"},
    "fastapi": {"fastapi"},
    "postgresql": {"postgresql", "postgres", "pg", "sql"},
    "redis": {"redis", "缓存", "分布式锁"},
    "rag": {"rag", "检索增强", "hybrid rag", "混合检索", "向量检索"},
    "agent": {"agent", "智能体", "ai agent", "多智能体"},
    "function calling": {"function calling", "工具调用", "tool calling"},
    "langgraph": {"langgraph"},
    "langchain": {"langchain"},
    "docker": {"docker", "docker-compose", "容器"},
    "llm": {"llm", "大模型", "大语言模型", "prompt", "提示词"},
    "rerank": {"rerank", "重排", "精排"},
    "bm25": {"bm25", "稀疏检索"},
    "pytest": {"pytest", "单元测试", "自动化测试"},
    "eval": {"eval", "评测", "ragas", "消融"},
}


def _canonical_tokens(text: str) -> set[str]:
    low = text.strip().lower()
    tokens = {low}
    for canonical, aliases in SKILL_ALIASES.items():
        if any(a in low or low in a for a in aliases):
            tokens.add(canonical)
            tokens.update(aliases)
    return tokens


def _build_resume_skill_corpus(resume: ResumeProfile) -> tuple[str, set[str]]:
    bag: list[str] = list(resume.skills)
    for proj in resume.projects:
        bag.append(proj.name)
        bag.extend(proj.tech_stack)
        bag.extend(proj.highlights)
    bag.extend(resume.internships)
    full_text = " ".join(bag).lower()

    canonical_set: set[str] = set()
    for s in resume.skills:
        canonical_set.update(_canonical_tokens(s))
    for canonical, aliases in SKILL_ALIASES.items():
        if any(a in full_text for a in aliases):
            canonical_set.add(canonical)
            canonical_set.update(aliases)
    return full_text, canonical_set


def _skill_is_matched(skill: str, full_text: str, canonical_set: set[str]) -> bool:
    low = skill.strip().lower()
    if not low:
        return False
    if low in full_text:
        return True
    return bool(_canonical_tokens(low) & canonical_set)


def compute_deterministic_skill_scores(
    resume: ResumeProfile,
    jd: JobRequirement,
) -> tuple[float, float, list[str], list[str], list[str]]:
    """纯确定性硬技能 & 加分项匹配（零随机性，方便单元测试与简历解释）"""
    full_text, canonical_set = _build_resume_skill_corpus(resume)

    matched: list[str] = []
    missing_must: list[str] = []
    for skill in jd.must_have_skills:
        if _skill_is_matched(skill, full_text, canonical_set):
            matched.append(skill)
        else:
            missing_must.append(skill)

    nice_matched = 0
    quick_wins: list[str] = []
    for skill in jd.nice_to_have_skills:
        if _skill_is_matched(skill, full_text, canonical_set):
            nice_matched += 1
            if skill not in matched:
                matched.append(skill)
        else:
            quick_wins.append(skill)

    hard_score = round((len(jd.must_have_skills) - len(missing_must)) / len(jd.must_have_skills) * 100, 1) if jd.must_have_skills else 80.0
    nice_score = round(nice_matched / len(jd.nice_to_have_skills) * 100, 1) if jd.nice_to_have_skills else 75.0
    return hard_score, nice_score, matched, missing_must, quick_wins


PROJECT_MATCH_PROMPT = """你是大厂大模型应用岗资深技术面试官。请对照候选人结构化简历与目标岗位 JD：
1. 客观给出项目相关性得分 project_relevance_score（0~100）及简明评分依据。
2. 针对缺失技能与 JD 职责，给出 2~3 条可落地的 STAR 简历改写建议（严禁替候选人编造不存在的经历，只能基于现有项目做表达强化或突出对齐关键词）。"""


async def match_resume_and_jd(
    llm: LLMClient,
    resume_id: str,
    jd_id: str,
    resume: ResumeProfile,
    jd: JobRequirement,
) -> MatchReport:
    hard_score, nice_score, matched, missing_must, quick_wins = compute_deterministic_skill_scores(resume, jd)

    payload = {
        "resume": resume.model_dump(),
        "jd": jd.model_dump(),
        "missing_must_skills": missing_must,
    }
    eval_llm = await llm.structured_extract(
        system_prompt=PROJECT_MATCH_PROMPT,
        user_content=json.dumps(payload, ensure_ascii=False),
        schema=ProjectEvaluationLLM,
    )

    total_score = round(0.45 * hard_score + 0.35 * eval_llm.project_relevance_score + 0.20 * nice_score, 1)

    return MatchReport(
        resume_id=resume_id,
        jd_id=jd_id,
        total_score=total_score,
        hard_skill_score=hard_score,
        project_relevance_score=round(eval_llm.project_relevance_score, 1),
        nice_to_have_score=nice_score,
        matched_skills=matched,
        missing_must_skills=missing_must,
        quick_win_skills=quick_wins,
        relevance_reason=eval_llm.relevance_reason,
        rewrite_suggestions=eval_llm.rewrite_suggestions,
    )
