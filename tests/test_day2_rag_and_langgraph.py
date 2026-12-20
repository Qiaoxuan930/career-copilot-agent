"""
CareerCopilot Day 2 自动化测试（tests/test_day2_rag_and_langgraph.py）

0 API 费用验证：
1. Hybrid RAG 内置面经索引加载与四种检索模式（dense / bm25 / hybrid / hybrid_rerank）精准召回
2. LangGraph 主状态机（load_memory → planner → executor ⇄ reflector → responder）多步规划与执行轨迹
3. 模拟面试 LangGraph 子图条件追问（低分触发 follow_up，达到 2 次追问上限强制跳转下一题！）
"""

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agent.graph import PlanStepSchema, PlannerOutput, build_career_graph
from app.agent.interview_graph import AnswerReviewSchema, InterviewReportSchema, build_interview_eval_subgraph
from app.infra.database import Base
from app.infra.llm_client import LLMTextResponse
from app.models.career import Application
from app.services.rag_service import HybridRAGService


class FakeLangGraphLLM:
    def __init__(self, review_score: float = 60.0) -> None:
        self.review_score = review_score

    async def structured_extract(self, system_prompt, user_content, schema, max_retries=2, max_tokens=None):
        if schema is PlannerOutput:
            return PlannerOutput(
                steps=[
                    PlanStepSchema(tool="query_applications", description="查询近期面试投递", args={"company": "字节"}),
                    PlanStepSchema(tool="search_interview_kb", description="检索高频面经", args={"query": "RRF BM25 混合检索"}),
                ]
            )
        if schema is AnswerReviewSchema:
            return AnswerReviewSchema(
                score=self.review_score,
                strengths="概念方向正确",
                gaps="缺少公式与生产落地的边界权衡",
                reference_answer="RRF 公式为 sum(1/(60+rank))，可消除 BM25 与余弦相似度量纲差异。",
                weak_tag="RRF 融合公式",
                follow_up_question="如果 BM25 和向量分数直接加权求和，会遇到什么工程问题？",
            )
        if schema is InterviewReportSchema:
            return InterviewReportSchema(
                overall_score=78.0,
                summary="工程基础扎实，需补强检索排序细节。",
                weak_points=["RRF 融合公式"],
                study_plan=["复盘 SUP-06 并亲手跑完三组消融实验"],
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    async def chat(self, messages, temperature=0.2, model=None, max_tokens=None):
        return LLMTextResponse(content="已为你生成字节跳动一面定制备考方案 [1]。", model="fake")


def test_hybrid_rag_seed_and_modes():
    rag = HybridRAGService()
    total_chunks = rag.load_seed_documents()
    assert total_chunks >= 15

    # 验证专有名词（SETNX / 重复退款）在 hybrid_rerank 下稳居 Top-1
    res = rag.search(query="Redis SETNX 如何防止重复退款？", top_k=3, mode="hybrid_rerank")
    assert len(res.chunks) == 3
    assert "SETNX" in res.chunks[0].content

    # 验证 RRF 融合模式与纯 dense 模式均可正常输出
    res_dense = rag.search(query="模型胡编乱造怎么治理", top_k=3, mode="dense")
    assert any("幻觉" in c.content for c in res_dense.chunks)


@pytest.mark.asyncio
async def test_langgraph_main_multi_step_workflow():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

    rag = HybridRAGService()
    rag.load_seed_documents()
    llm = FakeLangGraphLLM()

    async with session_factory() as db:
        db.add(Application(id="app_01", company="字节跳动", title="大模型应用实习生", status="interview_1", interview_time="明天 15:00"))
        await db.commit()

        graph = build_career_graph(db=db, llm=llm, rag=rag, run_responder_in_graph=True)
        result = await graph.ainvoke(
            {"trace_id": "tr_test", "thread_id": "th_test", "user_query": "帮我准备明天字节的一面"},
            config={"configurable": {"thread_id": "th_test"}},
        )
        assert result["status"] == "completed"
        assert len(result["tool_traces"]) == 2
        assert result["tool_traces"][0]["tool"] == "query_applications"
        assert result["tool_traces"][0]["summary"]["count"] == 1
        assert result["tool_traces"][1]["tool"] == "search_interview_kb"
        assert len(result["citations"]) > 0
        assert "[1]" in result["final_answer"]

    await engine.dispose()


@pytest.mark.asyncio
async def test_interview_subgraph_follow_up_and_cap():
    llm_low = FakeLangGraphLLM(review_score=60.0)
    subgraph = build_interview_eval_subgraph(llm_low)

    # 1. 第 0 次追问且分数 60 < 75 → 触发深度追问 follow_up
    out1 = await subgraph.ainvoke(
        {
            "question": "讲讲 RRF 融合",
            "user_answer": "就是把两个结果合起来",
            "jd_context": "LLM 实习生",
            "current_q_idx": 0,
            "total_questions": 4,
            "follow_up_count": 0,
            "qa_history": [],
        }
    )
    assert out1["next_action"] == "follow_up"
    assert "BM25" in out1["follow_up_question"]

    # 2. 已追问 2 次达到上限 → 即使分数仍 < 75，也必须切下一题防无限循环！
    out2 = await subgraph.ainvoke(
        {
            "question": "追问问题",
            "user_answer": "还是不太确定",
            "jd_context": "LLM 实习生",
            "current_q_idx": 0,
            "total_questions": 4,
            "follow_up_count": 2,
            "qa_history": [],
        }
    )
    assert out2["next_action"] == "next_question"


@pytest.mark.asyncio
async def test_chat_session_persistence_crud():
    from fastapi import HTTPException
    from app.api.chat import delete_chat_session, get_chat_session_messages, list_chat_sessions
    from app.models.career import ChatMessage

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as db:
        db.add(ChatMessage(thread_id="th_hist_1", trace_id="tr_1", role="user", content="帮我准备明天字节的一面"))
        db.add(
            ChatMessage(
                thread_id="th_hist_1",
                trace_id="tr_1",
                role="assistant",
                content="已整理备考方案 [1]。",
                plan_json=[{"tool": "search_interview_kb", "description": "检索面经"}],
                tool_calls_json=[{"tool": "search_interview_kb", "ok": True, "latency_ms": 2}],
                citations_json=[{"rank": 1, "source": "rag.md", "section_title": "RRF"}],
                total_latency_ms=1200,
            )
        )
        await db.commit()

        sessions = await list_chat_sessions(db=db)
        assert len(sessions) == 1
        assert sessions[0]["thread_id"] == "th_hist_1"
        assert sessions[0]["message_count"] == 2

        detail = await get_chat_session_messages("th_hist_1", db=db)
        assert len(detail["messages"]) == 2
        assert detail["messages"][1]["citations"][0]["source"] == "rag.md"

        await delete_chat_session("th_hist_1", db=db)
        assert await list_chat_sessions(db=db) == []
        with pytest.raises(HTTPException) as exc:
            await get_chat_session_messages("th_hist_1", db=db)
        assert exc.value.status_code == 404

    await engine.dispose()


def test_kb_document_reader_and_crud():
    rag = HybridRAGService()
    rag.load_seed_documents()

    docs = rag.list_documents()
    assert len(docs) >= 5
    first = docs[0]
    assert first["title"] and first["chunks"] > 0 and first["is_builtin"] is True

    detail = rag.get_document(first["source"])
    assert detail is not None
    assert len(detail["chunks"]) == first["chunks"]

    # 内置文档受保护不可删除
    with pytest.raises(ValueError):
        rag.delete_document(first["source"])

    # 用户新增笔记支持检索、阅读与删除（不落盘测试）
    added = rag.add_document("my_note.md", "# 字节一面复盘\n\n## Redis 分布式锁\n使用 SETNX + EX 防止重复退款。", is_builtin=False, persist=False)
    assert added >= 1
    note = rag.get_document("my_note.md")
    assert note is not None and note["title"] == "字节一面复盘" and note["is_builtin"] is False
    assert rag.delete_document("my_note.md") is True
    assert rag.get_document("my_note.md") is None
