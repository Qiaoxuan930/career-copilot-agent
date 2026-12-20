"""
CareerCopilot LangGraph 多步复合任务与真 SSE TTFT 离线评测脚本（eval/run_agent_eval.py）

运行方式：
  python -m eval.run_agent_eval --concurrency 3
  python -m eval.run_agent_eval --limit 4 --concurrency 2  # 快速试跑前 4 条
"""

import argparse
import asyncio
import json
import math
from pathlib import Path
import time
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agent.graph import build_career_graph, stream_career_agent_sse
from app.infra.database import Base
from app.infra.llm_client import LLMClient
from app.models.career import Application, JobDescription, Resume, UserProfile
from app.services.rag_service import HybridRAGService

BASE_DIR = Path(__file__).resolve().parent
CASES_FILE = BASE_DIR / "agent_eval_cases.json"
REPORTS_DIR = BASE_DIR / "reports"


def _p95(vals: list[int]) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


async def _seed_eval_db(session_factory: async_sessionmaker[AsyncSession]) -> None:
    async with session_factory() as db:
        db.add(
            Resume(
                id="res_eval",
                filename="eval_resume.md",
                raw_text="Python FastAPI PostgreSQL Redis Function Calling TicketFlow Agent",
                parsed_json={
                    "name": "候选人",
                    "education": "计算机本科",
                    "target_role": "大模型应用开发实习生",
                    "skills": ["Python", "FastAPI", "PostgreSQL", "Redis", "Function Calling"],
                    "projects": [
                        {
                            "name": "TicketFlow Agent",
                            "role": "个人开发者",
                            "tech_stack": ["Python", "FastAPI", "Redis"],
                            "highlights": ["端到端处置率 96.15%，高风险误执行率 0%"],
                        }
                    ],
                    "internships": [],
                },
                is_active=True,
            )
        )
        db.add(
            JobDescription(
                id="jd_eval",
                company="字节跳动",
                title="大模型应用开发实习生",
                raw_text="要求掌握 Python、FastAPI、LangGraph、Hybrid RAG、Rerank、PostgreSQL",
                parsed_json={
                    "company": "字节跳动",
                    "title": "大模型应用开发实习生",
                    "must_have_skills": ["Python", "FastAPI", "LangGraph", "RAG", "PostgreSQL"],
                    "nice_to_have_skills": ["Redis", "Rerank", "Docker"],
                    "min_degree": "本科及以上",
                    "core_responsibilities": ["负责 AI Agent 编排与 RAG 检索评测优化"],
                },
            )
        )
        db.add(
            Application(
                id="app_eval",
                company="字节跳动",
                title="大模型应用开发实习生",
                jd_id="jd_eval",
                status="interview_1",
                interview_time="明天 15:00",
            )
        )
        db.add(
            UserProfile(
                id="default_user",
                target_role="大模型应用开发实习生",
                skill_tags_json=["Python", "FastAPI", "PostgreSQL", "Redis"],
                weak_points_json=["RRF 公式细节"],
            )
        )
        await db.commit()


async def run_agent_eval(limit: int | None, concurrency: int) -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    await _seed_eval_db(session_factory)

    cases: list[dict[str, Any]] = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    if limit:
        cases = cases[:limit]

    rag = HybridRAGService()
    rag.load_seed_documents()
    llm = LLMClient()
    sem = asyncio.Semaphore(concurrency)

    print(f"\n🚀 开始运行 CareerCopilot LangGraph 复合任务评测 | cases={len(cases)} | concurrency={concurrency}\n")

    async def _eval_one(c: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            t0 = time.perf_counter()
            async with session_factory() as db:
                # 前 2 条额外走真 SSE 实测 TTFT（首字延迟）
                ttft_ms: int | None = None
                if c["id"] in {"A01", "A04"}:
                    called_tools: list[str] = []
                    answer_len = 0
                    async for frame in stream_career_agent_sse(db=db, llm=llm, rag=rag, user_query=c["query"]):
                        if frame.startswith("event: tool_end"):
                            data_line = frame.split("data: ", 1)[1].strip()
                            called_tools.append(json.loads(data_line)["tool"])
                        elif frame.startswith("event: done"):
                            d = json.loads(frame.split("data: ", 1)[1].strip())
                            ttft_ms = d["ttft_ms"]
                            answer_len = d["answer_length"]
                    total_ms = int((time.perf_counter() - t0) * 1000)
                    expected = set(c["expected_tools"])
                    hit_all = expected.issubset(set(called_tools))
                    return {
                        "id": c["id"],
                        "type": c["type"],
                        "expected_tools": c["expected_tools"],
                        "actual_tools": called_tools,
                        "task_success": hit_all and answer_len > 30,
                        "steps": len(called_tools),
                        "ttft_ms": ttft_ms,
                        "total_latency_ms": total_ms,
                    }

                graph = build_career_graph(db=db, llm=llm, rag=rag, run_responder_in_graph=True)
                res = await graph.ainvoke(
                    {"trace_id": f"eval_{c['id']}", "thread_id": f"th_{c['id']}", "user_query": c["query"]},
                    config={"configurable": {"thread_id": f"th_{c['id']}"}},
                )
                total_ms = int((time.perf_counter() - t0) * 1000)
                called_tools = [tr["tool"] for tr in res.get("tool_traces", []) if tr.get("ok")]
                expected = set(c["expected_tools"])
                hit_all = expected.issubset(set(called_tools))
                return {
                    "id": c["id"],
                    "type": c["type"],
                    "expected_tools": c["expected_tools"],
                    "actual_tools": called_tools,
                    "task_success": hit_all and len(res.get("final_answer", "")) > 30,
                    "steps": len(called_tools),
                    "ttft_ms": None,
                    "total_latency_ms": total_ms,
                }

    raw = await asyncio.gather(*(_eval_one(c) for c in cases), return_exceptions=True)
    details = [r for r in raw if isinstance(r, dict)]
    errors = [str(r) for r in raw if isinstance(r, Exception)]

    n = len(details)
    success_rate = round(sum(1 for d in details if d["task_success"]) / n * 100, 2) if n else 0.0
    avg_steps = round(sum(d["steps"] for d in details) / n, 2) if n else 0.0
    ttfts = [d["ttft_ms"] for d in details if d["ttft_ms"] is not None]
    avg_ttft = int(sum(ttfts) / len(ttfts)) if ttfts else 0
    p95_total = _p95([d["total_latency_ms"] for d in details])

    summary = {
        "total_cases": n,
        "exception_count": len(errors),
        "task_success_rate_pct": success_rate,
        "avg_steps": avg_steps,
        "avg_sse_ttft_ms": avg_ttft,
        "p95_total_latency_ms": p95_total,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "agent_eval_v1.json"
    report_path.write_text(
        json.dumps({"summary": summary, "details": details, "errors": errors}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 64)
    print(f"📊 CareerCopilot LangGraph 复合任务评测报告（成功 {n} / 异常 {len(errors)}）")
    print("=" * 64)
    print(f"  1. 复合任务一次完成率 (Task Success Rate) : {success_rate:.2f}%")
    print(f"  2. 平均工具调用步数 (Avg Steps)           : {avg_steps}")
    print(f"  3. 真 SSE 平均首字延迟 (Avg TTFT)         : {avg_ttft} ms")
    print(f"  4. P95 端到端总耗时                       : {p95_total} ms")
    print("=" * 64)
    print(f"💾 详细报告已保存: {report_path}\n")

    await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="CareerCopilot LangGraph 复合任务评测")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()
    asyncio.run(run_agent_eval(args.limit, args.concurrency))


if __name__ == "__main__":
    main()
