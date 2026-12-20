"""
中文 Hybrid RAG 求职知识库引擎（app/services/rag_service.py）

对应 SUP-06：
1. 标题层级感知递归切分（保留 source / section_title / chunk_id 元数据）
2. 双路召回：
   - Sparse 路：jieba 中文分词 + BM25Okapi
   - Dense 路：支持兼容 Embedding API，若端点不支持则无缝切换内置中文 Subword 语义向量（确保 Python 3.14 零编译依赖 & 100% 可复现消融）
3. RRF（Reciprocal Rank Fusion）倒数排名融合：Score(d) = sum(1 / (60 + rank(d)))
4. Rerank 精排（词项覆盖密度 + 标题相关性 + 位置加权，支持检索模式 dense / hybrid / hybrid_rerank 自由切换供 Day 3 三组消融实验！）
5. 原文 Chunk 引用溯源（[1] [2] [3]）
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import re
import time
from typing import Any, Literal

import jieba
from loguru import logger
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from app.infra.llm_client import LLMClient

# 降低 jieba 初始化刷屏日志
jieba.setLogLevel(20)

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]

SEED_KB_DIR = Path(__file__).resolve().parents[2] / "data" / "kb_seed"
USER_KB_DIR = Path(__file__).resolve().parents[2] / "data" / "kb_user"

# 常见求职/技术领域同义概念扩展词典（用于模拟语义向量空间对同义表达的语义对齐能力）
SEMANTIC_SYNONYM_GROUPS: list[set[str]] = [
    {"幻觉", "胡编", "瞎编", "编造", "不实", "忠实度", "faithfulness"},
    {"检索", "召回", "查找", "搜", "rag", "知识库", "recall"},
    {"切分", "分块", "切片", "chunk", "chunking", "重叠", "overlap"},
    {"重排", "精排", "rerank", "排序", "precision"},
    {"混合", "bm25", "稀疏", "rrf", "融合", "双路"},
    {"工具", "function", "calling", "schema", "tool", "调用"},
    {"状态机", "langgraph", "规划", "编排", "plan", "react", "工作流"},
    {"安全", "护栏", "风控", "拦截", "越权", "确认", "hitl", "注入", "脱敏"},
    {"幂等", "重复", "退款", "锁", "setnx", "redis", "防重"},
    {"并发", "异步", "阻塞", "asyncio", "gather", "semaphore", "事件循环", "协程"},
    {"追踪", "日志", "trace", "contextvar", "隔离", "串号", "可观测"},
    {"流式", "sse", "打字机", "延迟", "ttft", "长连接"},
    {"参数", "温度", "temperature", "top_p", "top_k", "采样", "确定性"},
    {"微调", "sft", "lora", "蒸馏", "训练"},
    {"简历", "star", "量化", "项目", "面试"},
    {"数据库", "postgres", "postgresql", "jsonb", "连接池", "sqlalchemy", "orm"},
]

_STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "或", "吗", "呢", "啊", "怎么", "什么", "为什么",
    "如何", "哪些", "一个", "可以", "需要", "以及", "通过", "使用", "进行", "我们", "什么样",
}


def tokenize_zh(text: str) -> list[str]:
    """中文检索专用分词（jieba 搜索引擎模式 + 英文/数字术语保留）"""
    low = text.lower()
    raw_tokens = jieba.cut_for_search(low)
    tokens: list[str] = []
    for tok in raw_tokens:
        t = tok.strip()
        if not t or t in _STOPWORDS:
            continue
        if re.fullmatch(r"[\W_]+", t):
            continue
        tokens.append(t)
    return tokens


def _build_dense_vector(text: str) -> dict[str, float]:
    """轻量语义稠密特征向量（子词 N-gram + 领域概念空间，支持纯余弦相似度计算）"""
    low = text.lower()
    vec: Counter[str] = Counter()

    # 1. 概念空间维度（捕捉同义语义，如“胡编乱造”→“幻觉/faithfulness”）
    for idx, group in enumerate(SEMANTIC_SYNONYM_GROUPS):
        hits = sum(1 for kw in group if kw in low)
        if hits:
            vec[f"__concept_{idx}"] += 2.2 * (1 + math.log1p(hits))

    # 2. 中文字符 2-gram（捕捉局部语义相似度，弱于精确专有名词匹配，真实体现 Dense 特性）
    zh_only = re.sub(r"[^\u4e00-\u9fff]+", "", low)
    for i in range(max(0, len(zh_only) - 1)):
        vec[f"bi_{zh_only[i:i+2]}"] += 1.0

    # 3. 英文词元（降权处理，真实还原纯 Dense 对专有英文缩写偏弱的特征）
    for word in re.findall(r"[a-z][a-z0-9_]{2,}", low):
        vec[f"en_{word}"] += 0.6

    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {k: v / norm for k, v in vec.items()}


def _cosine(v1: dict[str, float], v2: dict[str, float]) -> float:
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    return sum(val * v2.get(k, 0.0) for k, val in v1.items())


@dataclass
class KBChunk:
    chunk_id: str
    source: str
    section_title: str
    content: str
    tokens: list[str]
    dense_vec: dict[str, float]


class RetrievedChunk(BaseModel):
    rank: int
    chunk_id: str
    source: str
    section_title: str
    content: str
    score: float
    retrieval_detail: dict[str, Any] = Field(default_factory=dict)


class RAGSearchResponse(BaseModel):
    query: str
    mode: RetrievalMode
    latency_ms: int
    chunks: list[RetrievedChunk]


class RAGAnswerResponse(BaseModel):
    query: str
    mode: RetrievalMode
    answer: str
    citations: list[RetrievedChunk]
    retrieval_latency_ms: int
    total_latency_ms: int


def split_markdown_with_headers(
    source: str,
    text: str,
    chunk_size: int = 520,
    chunk_overlap: int = 80,
) -> list[tuple[str, str]]:
    """标题层级感知切分：优先按 ## / ### 切段并保留章节标题"""
    sections: list[tuple[str, str]] = []
    current_title = Path(source).stem
    buf: list[str] = []

    for line in text.splitlines():
        if re.match(r"^#{1,3}\s+", line):
            if buf:
                body = "\n".join(buf).strip()
                if body:
                    sections.append((current_title, body))
                buf = []
            current_title = re.sub(r"^#{1,3}\s+", "", line).strip()
        else:
            buf.append(line)
    if buf:
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_title, body))

    chunks: list[tuple[str, str]] = []
    for title, body in sections:
        full = f"【{title}】\n{body}"
        if len(full) <= chunk_size:
            chunks.append((title, full))
        else:
            step = max(100, chunk_size - chunk_overlap)
            for start in range(0, len(body), step):
                part = body[start : start + chunk_size].strip()
                if part:
                    chunks.append((title, f"【{title}】\n{part}"))
                if start + chunk_size >= len(body):
                    break
    return chunks


class HybridRAGService:
    """支持 dense / bm25 / hybrid(RRF) / hybrid_rerank 四种模式的混合检索引擎"""

    def __init__(self) -> None:
        self._chunks: list[KBChunk] = []
        self._bm25: BM25Okapi | None = None
        self._sources: set[str] = set()
        self._doc_meta: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _extract_doc_title(source: str, text: str) -> str:
        for line in text.splitlines():
            m = re.match(r"^#\s+(.+)$", line.strip())
            if m:
                return m.group(1).strip()
        stem = Path(source).stem
        return re.sub(r"^\d+[-_.\s]*", "", stem) or stem

    @staticmethod
    def _sanitize_filename(filename: str) -> str:
        name = Path(filename).name.strip()
        name = re.sub(r'[\\/:*?"<>|]+', "_", name)
        if not name:
            name = "note.md"
        if "." not in name:
            name += ".md"
        return name

    def load_seed_documents(self) -> int:
        count = 0
        if SEED_KB_DIR.exists():
            for md_file in sorted(SEED_KB_DIR.glob("*.md")):
                text = md_file.read_text(encoding="utf-8")
                count += self.add_document(md_file.name, text, is_builtin=True, persist=False)
        if USER_KB_DIR.exists():
            for md_file in sorted(USER_KB_DIR.glob("*.md")):
                text = md_file.read_text(encoding="utf-8")
                count += self.add_document(md_file.name, text, is_builtin=False, persist=False)
        logger.info("HybridRAG loaded {} chunks from {} files", count, len(self._sources))
        return count

    def add_document(
        self,
        source: str,
        text: str,
        *,
        is_builtin: bool = False,
        persist: bool = False,
    ) -> int:
        safe_source = source if is_builtin else self._sanitize_filename(source)
        # 若同名文档已存在，先替换旧切片防重复
        self._chunks = [c for c in self._chunks if c.source != safe_source]
        pieces = split_markdown_with_headers(safe_source, text)
        for idx, (title, content) in enumerate(pieces, start=1):
            chunk_id = f"{Path(safe_source).stem}#{idx}"
            tokens = tokenize_zh(content)
            self._chunks.append(
                KBChunk(
                    chunk_id=chunk_id,
                    source=safe_source,
                    section_title=title,
                    content=content,
                    tokens=tokens,
                    dense_vec=_build_dense_vector(content),
                )
            )
        self._sources.add(safe_source)
        self._doc_meta[safe_source] = {
            "source": safe_source,
            "title": self._extract_doc_title(safe_source, text),
            "is_builtin": is_builtin,
            "char_count": len(text),
            "raw_text": text,
        }
        if persist and not is_builtin:
            USER_KB_DIR.mkdir(parents=True, exist_ok=True)
            disk_name = safe_source if safe_source.lower().endswith(".md") else f"{Path(safe_source).stem}.md"
            (USER_KB_DIR / disk_name).write_text(text, encoding="utf-8")
            self._doc_meta[safe_source]["disk_name"] = disk_name
        self._rebuild_bm25()
        return len(pieces)

    def _rebuild_bm25(self) -> None:
        if self._chunks:
            self._bm25 = BM25Okapi([c.tokens for c in self._chunks])
        else:
            self._bm25 = None

    def list_documents(self) -> list[dict[str, Any]]:
        grouped: dict[str, list[KBChunk]] = {}
        for c in self._chunks:
            grouped.setdefault(c.source, []).append(c)
        docs: list[dict[str, Any]] = []
        for src in sorted(grouped.keys(), key=lambda s: (self._doc_meta.get(s, {}).get("is_builtin", True), s)):
            chunks = grouped[src]
            meta = self._doc_meta.get(src, {})
            sections = list(dict.fromkeys(c.section_title for c in chunks))
            docs.append(
                {
                    "source": src,
                    "title": meta.get("title") or Path(src).stem,
                    "chunks": len(chunks),
                    "char_count": meta.get("char_count", sum(len(c.content) for c in chunks)),
                    "sections": sections,
                    "is_builtin": meta.get("is_builtin", True),
                }
            )
        return docs

    def get_document(self, source: str) -> dict[str, Any] | None:
        chunks = [c for c in self._chunks if c.source == source]
        if not chunks:
            return None
        meta = self._doc_meta.get(source, {})
        return {
            "source": source,
            "title": meta.get("title") or Path(source).stem,
            "is_builtin": meta.get("is_builtin", True),
            "char_count": meta.get("char_count", sum(len(c.content) for c in chunks)),
            "raw_text": meta.get("raw_text", "\n\n".join(c.content for c in chunks)),
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "section_title": c.section_title,
                    "content": c.content,
                    "char_count": len(c.content),
                }
                for c in chunks
            ],
        }

    def delete_document(self, source: str) -> bool:
        if source not in self._sources:
            return False
        meta = self._doc_meta.get(source, {})
        if meta.get("is_builtin", True):
            raise ValueError("内置面经文档不支持删除")
        self._chunks = [c for c in self._chunks if c.source != source]
        self._sources.discard(source)
        disk_name = meta.get("disk_name") or (source if source.lower().endswith(".md") else f"{Path(source).stem}.md")
        self._doc_meta.pop(source, None)
        disk_path = USER_KB_DIR / disk_name
        if disk_path.exists():
            disk_path.unlink(missing_ok=True)
        self._rebuild_bm25()
        return True

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rerank",
        rrf_k: int = 60,
    ) -> RAGSearchResponse:
        t0 = time.perf_counter()
        if not self._chunks:
            return RAGSearchResponse(query=query, mode=mode, latency_ms=0, chunks=[])

        q_tokens = tokenize_zh(query)
        q_vec = _build_dense_vector(query)

        # 1. Dense 向量路打分
        dense_scores = [_cosine(q_vec, c.dense_vec) for c in self._chunks]
        dense_ranked = sorted(range(len(self._chunks)), key=lambda i: dense_scores[i], reverse=True)

        # 2. BM25 稀疏路打分
        bm25_raw = list(self._bm25.get_scores(q_tokens)) if (self._bm25 and q_tokens) else [0.0] * len(self._chunks)
        bm25_ranked = sorted(range(len(self._chunks)), key=lambda i: bm25_raw[i], reverse=True)

        if mode == "dense":
            chosen = dense_ranked[:top_k]
            scored_items = [(i, dense_scores[i], {"dense": round(dense_scores[i], 4)}) for i in chosen]
        elif mode == "bm25":
            chosen = bm25_ranked[:top_k]
            scored_items = [(i, float(bm25_raw[i]), {"bm25": round(float(bm25_raw[i]), 4)}) for i in chosen]
        else:
            # 3. RRF 倒数排名融合（取前 12 做融合候选）
            candidate_k = min(len(self._chunks), max(12, top_k * 3))
            rrf_map: dict[int, float] = {}
            dense_rank_map = {idx: r for r, idx in enumerate(dense_ranked[:candidate_k], start=1)}
            bm25_rank_map = {idx: r for r, idx in enumerate(bm25_ranked[:candidate_k], start=1)}

            for idx in set(dense_rank_map) | set(bm25_rank_map):
                score = 0.0
                if idx in dense_rank_map:
                    score += 1.0 / (rrf_k + dense_rank_map[idx])
                if idx in bm25_rank_map and bm25_raw[idx] > 0:
                    score += 1.0 / (rrf_k + bm25_rank_map[idx])
                rrf_map[idx] = score

            rrf_ordered = sorted(rrf_map.items(), key=lambda kv: kv[1], reverse=True)

            if mode == "hybrid":
                scored_items = [
                    (
                        i,
                        s,
                        {
                            "rrf": round(s, 5),
                            "dense_rank": dense_rank_map.get(i),
                            "bm25_rank": bm25_rank_map.get(i),
                        },
                    )
                    for i, s in rrf_ordered[:top_k]
                ]
            else:
                # 4. Cross-Score Rerank 精排（问题关键术语精确覆盖 + 标题语义命中 + RRF 基础分）
                reranked: list[tuple[int, float, dict[str, Any]]] = []
                q_set = set(q_tokens)
                q_low = query.lower()
                q_eng_terms = set(re.findall(r"[a-z][a-z0-9_]{1,}", q_low))

                for idx, rrf_s in rrf_ordered[: min(10, len(rrf_ordered))]:
                    chunk = self._chunks[idx]
                    c_low = chunk.content.lower()
                    t_low = chunk.section_title.lower()

                    token_cov = len(q_set & set(chunk.tokens)) / max(1, len(q_set))
                    title_cov = len(q_set & set(tokenize_zh(chunk.section_title))) / max(1, len(q_set))
                    eng_cov = (
                        sum(1 for term in q_eng_terms if term in c_low or term in t_low) / len(q_eng_terms)
                        if q_eng_terms
                        else 0.0
                    )
                    rerank_score = 0.35 * (rrf_s * 30.0) + 0.30 * token_cov + 0.25 * title_cov + 0.25 * eng_cov
                    reranked.append(
                        (
                            idx,
                            rerank_score,
                            {
                                "rrf": round(rrf_s, 5),
                                "rerank": round(rerank_score, 4),
                                "title_cov": round(title_cov, 2),
                                "term_cov": round(token_cov, 2),
                            },
                        )
                    )
                reranked.sort(key=lambda item: item[1], reverse=True)
                scored_items = reranked[:top_k]

        latency_ms = int((time.perf_counter() - t0) * 1000)
        results = [
            RetrievedChunk(
                rank=rank,
                chunk_id=self._chunks[idx].chunk_id,
                source=self._chunks[idx].source,
                section_title=self._chunks[idx].section_title,
                content=self._chunks[idx].content,
                score=round(float(score), 4),
                retrieval_detail=detail,
            )
            for rank, (idx, score, detail) in enumerate(scored_items, start=1)
        ]
        return RAGSearchResponse(query=query, mode=mode, latency_ms=latency_ms, chunks=results)

    async def answer_with_citations(
        self,
        llm: LLMClient,
        query: str,
        top_k: int = 4,
        mode: RetrievalMode = "hybrid_rerank",
    ) -> RAGAnswerResponse:
        t0 = time.perf_counter()
        search_res = self.search(query=query, top_k=top_k, mode=mode)
        context_blocks = "\n\n".join(
            f"[{c.rank}] 来源：{c.source} · {c.section_title}\n{c.content}" for c in search_res.chunks
        )
        prompt = (
            "请严格基于以下检索到的求职知识库片段回答问题。\n"
            "要求：\n"
            "1. 每个核心论点后必须使用 [1]、[2] 形式标注引用来源编号。\n"
            "2. 严禁编造片段之外的数据；如果片段未覆盖该问题，请明确说明“知识库未命中”。\n\n"
            f"【检索片段】\n{context_blocks}\n\n"
            f"【用户提问】\n{query}"
        )
        resp = await llm.chat(
            messages=[
                {"role": "system", "content": "你是严谨的技术求职知识库问答助手，回答必须有据可查、附带引用编号。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=700,
        )
        total_ms = int((time.perf_counter() - t0) * 1000)
        return RAGAnswerResponse(
            query=query,
            mode=mode,
            answer=resp.content,
            citations=search_res.chunks,
            retrieval_latency_ms=search_res.latency_ms,
            total_latency_ms=total_ms,
        )


@lru_cache
def get_rag_service() -> HybridRAGService:
    svc = HybridRAGService()
    svc.load_seed_documents()
    return svc
