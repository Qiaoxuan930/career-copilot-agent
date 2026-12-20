"""
压力模拟面试追问子图（app/agent/interview_graph.py）

使用独立 LangGraph StateGraph 实现确定性追问状态机：
  START → evaluate_answer → 条件路由：
    - 若 score < 75 且 follow_up_count < 2 → follow_up（深度追问）→ END
    - 否则若还有下一题 → next_question → END
    - 否则全部答完 → generate_report（生成复盘报告并回写长期画像 weak_points）→ END
"""

import json
from typing import Any

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.agent.state import InterviewEvalState
from app.infra.llm_client import LLMClient


class AnswerReviewSchema(BaseModel):
    score: float = Field(ge=0.0, le=100.0, description="本题得分 0~100")
    strengths: str = Field(..., description="答得好的亮点")
    gaps: str = Field(..., description="缺失的关键技术点或逻辑漏洞")
    reference_answer: str = Field(..., description="高分参考回答要点（精炼 3~4 句）")
    weak_tag: str = Field(default="", description="若得分低于 75，提炼 1 个薄弱知识点标签，如 RRF 融合原理")
    follow_up_question: str = Field(default="", description="若得分低于 75，给出 1 道直击薄弱点的深度追问")


class InterviewQuestionsSchema(BaseModel):
    questions: list[dict[str, str]] = Field(
        ...,
        description="包含 4 道面试题的列表，每项含 type(项目深挖/技术八股/场景设计) 与 question 字段",
    )


class InterviewReportSchema(BaseModel):
    overall_score: float = Field(ge=0.0, le=100.0)
    summary: str = Field(..., description="面试整体表现总评")
    weak_points: list[str] = Field(default_factory=list, description="需要补强的薄弱知识点清单")
    study_plan: list[str] = Field(default_factory=list, description="针对性 3 天复习行动建议")


async def generate_interview_questions(llm: LLMClient, resume_summary: str, jd_summary: str, mode: str) -> list[dict[str, str]]:
    prompt = (
        f"请为一场【{mode}】技术模拟面试设计 4 道高质量面试题（2 道项目深挖 + 1 道核心八股 + 1 道工程场景题）。\n"
        f"候选人简历：{resume_summary}\n目标岗位 JD：{jd_summary}"
    )
    out = await llm.structured_extract(
        system_prompt="你是大厂大模型应用岗面试官，出题犀利且紧贴真实工程实战。",
        user_content=prompt,
        schema=InterviewQuestionsSchema,
    )
    return out.questions[:4]


def build_interview_eval_subgraph(llm: LLMClient):
    """构建模拟面试单轮评估 + 条件追问 LangGraph 子图"""

    async def evaluate_answer_node(state: InterviewEvalState) -> dict[str, Any]:
        prompt = (
            f"岗位背景：{state.get('jd_context', '')}\n"
            f"面试官提问：{state['question']}\n"
            f"候选人回答：{state['user_answer']}"
        )
        review = await llm.structured_extract(
            system_prompt="你是严格但专业的技术面试官，请客观点评候选人回答并给出分数、缺失点和参考高分答法。",
            user_content=prompt,
            schema=AnswerReviewSchema,
        )
        return {
            "score": review.score,
            "strengths": review.strengths,
            "gaps": review.gaps,
            "reference_answer": review.reference_answer,
            "weak_tag": review.weak_tag,
            "follow_up_question": review.follow_up_question,
        }

    def route_after_eval(state: InterviewEvalState) -> str:
        score = state.get("score", 80.0)
        fu_count = state.get("follow_up_count", 0)
        q_idx = state.get("current_q_idx", 0)
        total = state.get("total_questions", 4)

        # 回答不够扎实且追问次数未达上限（最多 2 轮）→ 触发压力追问
        if score < 75.0 and fu_count < 2 and state.get("follow_up_question"):
            return "follow_up"
        if q_idx + 1 < total:
            return "next_question"
        return "generate_report"

    async def follow_up_node(state: InterviewEvalState) -> dict[str, Any]:
        return {"next_action": "follow_up"}

    async def next_question_node(state: InterviewEvalState) -> dict[str, Any]:
        return {"next_action": "next_question"}

    async def generate_report_node(state: InterviewEvalState) -> dict[str, Any]:
        history = state.get("qa_history", [])
        report = await llm.structured_extract(
            system_prompt="你是大厂面试委员会评审，请根据整场问答记录生成客观复盘报告、薄弱知识点清单与补学建议。",
            user_content=json.dumps(history, ensure_ascii=False),
            schema=InterviewReportSchema,
        )
        return {"next_action": "finish", "report": report.model_dump()}

    builder = StateGraph(InterviewEvalState)
    builder.add_node("evaluate_answer", evaluate_answer_node)
    builder.add_node("follow_up", follow_up_node)
    builder.add_node("next_question", next_question_node)
    builder.add_node("generate_report", generate_report_node)

    builder.add_edge(START, "evaluate_answer")
    builder.add_conditional_edges(
        "evaluate_answer",
        route_after_eval,
        {
            "follow_up": "follow_up",
            "next_question": "next_question",
            "generate_report": "generate_report",
        },
    )
    builder.add_edge("follow_up", END)
    builder.add_edge("next_question", END)
    builder.add_edge("generate_report", END)
    return builder.compile()
