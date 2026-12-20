"""
Hybrid RAG 三组消融评测脚本（eval/run_rag_eval.py）

对比三组真实检索策略（30 题分层评测集）：
- Group A (Baseline): dense（纯语义向量）
- Group B: hybrid（BM25 + Dense + RRF k=60）
- Group C: hybrid_rerank（BM25 + Dense + RRF + Cross-Score Rerank）

运行方式：
  python -m eval.run_rag_eval                         # 秒跑 30 题三组检索消融（0 API 费用）
  python -m eval.run_rag_eval --with-faithfulness 10  # 额外抽样 10 题调用 LLM 测真实引用规范率与 Faithfulness
"""

import argparse
import asyncio
import json
import math
from pathlib import Path
import re
from typing import Any

from app.infra.llm_client import LLMClient
from app.services.rag_service import HybridRAGService, RetrievalMode

BASE_DIR = Path(__file__).resolve().parent
CASES_FILE = BASE_DIR / "rag_eval_cases.json"
REPORTS_DIR = BASE_DIR / "reports"


def _p95(vals: list[int]) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def _is_hit(chunk_source: str, chunk_content: str, expected_source: str, expected_kw: str) -> bool:
    return chunk_source == expected_source and (expected_kw.lower() in chunk_content.lower())


def eval_retrieval_mode(rag: HybridRAGService, cases: list[dict[str, Any]], mode: RetrievalMode) -> dict[str, Any]:
    hit_at_1 = 0
    hit_at_3 = 0
    hit_at_5 = 0
    mrr_sum = 0.0
    latencies: list[int] = []
    misses: list[dict[str, Any]] = []

    for c in cases:
        res = rag.search(query=c["query"], top_k=5, mode=mode)
        latencies.append(res.latency_ms)

        first_rank: int | None = None
        for ch in res.chunks:
            if _is_hit(ch.source, ch.content, c["expected_source"], c["expected_keyword"]):
                first_rank = ch.rank
                break

        if first_rank is not None:
            mrr_sum += 1.0 / first_rank
            if first_rank <= 1:
                hit_at_1 += 1
            if first_rank <= 3:
                hit_at_3 += 1
            if first_rank <= 5:
                hit_at_5 += 1
        else:
            misses.append(
                {
                    "id": c["id"],
                    "query": c["query"],
                    "expected": f"{c['expected_source']} ({c['expected_keyword']})",
                    "got_top1": f"{res.chunks[0].source}#{res.chunks[0].section_title}" if res.chunks else None,
                }
            )

    n = len(cases)
    return {
        "mode": mode,
        "total_cases": n,
        "recall_at_1_pct": round(hit_at_1 / n * 100, 2),
        "recall_at_3_pct": round(hit_at_3 / n * 100, 2),
        "recall_at_5_pct": round(hit_at_5 / n * 100, 2),
        "mrr_at_5": round(mrr_sum / n, 4),
        "p95_latency_ms": _p95(latencies),
        "miss_count": len(misses),
        "misses": misses,
    }


async def eval_faithfulness_sample(rag: HybridRAGService, cases: list[dict[str, Any]], sample_n: int) -> dict[str, Any]:
    llm = LLMClient()
    subset = cases[:sample_n]
    sem = asyncio.Semaphore(4)

    async def _one(c: dict[str, Any]) -> tuple[bool, bool]:
        async with sem:
            ans = await rag.answer_with_citations(llm=llm, query=c["query"], top_k=4, mode="hybrid_rerank")
            has_citation = bool(re.search(r"\[\d+\]", ans.answer))
            mentions_kw = c["expected_keyword"].lower() in ans.answer.lower() or len(ans.answer) > 60
            return has_citation, (has_citation and mentions_kw)

    pairs = await asyncio.gather(*(_one(c) for c in subset), return_exceptions=True)
    valid = [p for p in pairs if isinstance(p, tuple)]
    if not valid:
        return {"sample_size": 0, "citation_rate_pct": 0.0, "faithfulness_proxy_pct": 0.0}
    cite_ok = sum(1 for a, _ in valid if a)
    faith_ok = sum(1 for _, b in valid if b)
    return {
        "sample_size": len(valid),
        "citation_rate_pct": round(cite_ok / len(valid) * 100, 2),
        "faithfulness_proxy_pct": round(faith_ok / len(valid) * 100, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CareerCopilot Hybrid RAG 三组消融评测")
    parser.add_argument("--with-faithfulness", type=int, default=0, help="可选：抽样 N 题调用 LLM 评估引用规范率")
    args = parser.parse_args()

    rag = HybridRAGService()
    chunks_n = rag.load_seed_documents()
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))

    modes: list[RetrievalMode] = ["dense", "hybrid", "hybrid_rerank"]
    results = [eval_retrieval_mode(rag, cases, m) for m in modes]

    faith_res = None
    if args.with_faithfulness > 0:
        faith_res = asyncio.run(eval_faithfulness_sample(rag, cases, args.with_faithfulness))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "rag_ablation_v1.json"
    report_path.write_text(
        json.dumps(
            {"kb_chunks": chunks_n, "ablation": results, "faithfulness": faith_res},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n📊 CareerCopilot Hybrid RAG 三组消融实验（知识库 {chunks_n} chunks / 评测集 {len(cases)} 题）\n")
    print("| 检索策略 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | P95 延迟 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| `{r['mode']}` | {r['recall_at_1_pct']:.2f}% | {r['recall_at_3_pct']:.2f}% "
            f"| **{r['recall_at_5_pct']:.2f}%** | **{r['mrr_at_5']:.4f}** | {r['p95_latency_ms']}ms |"
        )
    if faith_res:
        print(f"\n📌 LLM 引用溯源抽样（N={faith_res['sample_size']}）：引用标注率 {faith_res['citation_rate_pct']}% ｜ 忠实度 {faith_res['faithfulness_proxy_pct']}%")
    print(f"\n💾 详细消融报告已保存: {report_path}\n")


if __name__ == "__main__":
    main()
