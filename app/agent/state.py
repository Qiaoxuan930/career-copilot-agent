"""
LangGraph 状态定义（app/agent/state.py）
"""

from typing import Any, Literal, TypedDict


class PlanStep(TypedDict):
    tool: str
    description: str
    args: dict[str, Any]


class CareerAgentState(TypedDict, total=False):
    trace_id: str
    thread_id: str
    user_query: str
    user_profile: dict[str, Any]
    active_resume_summary: str
    plan: list[PlanStep]
    step_idx: int
    retry_count: int
    tool_outputs: dict[str, Any]
    tool_traces: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    final_answer: str
    status: Literal["running", "completed", "degraded"]


class InterviewEvalState(TypedDict, total=False):
    question: str
    user_answer: str
    jd_context: str
    current_q_idx: int
    total_questions: int
    follow_up_count: int
    qa_history: list[dict[str, Any]]
    score: float
    strengths: str
    gaps: str
    reference_answer: str
    weak_tag: str
    next_action: Literal["follow_up", "next_question", "finish"]
    follow_up_question: str
    report: dict[str, Any]
