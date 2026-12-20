"""
Hybrid RAG 求职知识库 API（app/api/kb.py）
"""

from typing import Any
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.infra.llm_client import LLMClient, get_llm_client
from app.services.parser_service import extract_text_from_upload
from app.services.rag_service import (
    HybridRAGService,
    RAGAnswerResponse,
    RAGSearchResponse,
    RetrievalMode,
    get_rag_service,
)

router = APIRouter(prefix="/api/v1/kb", tags=["knowledge-base-rag"])


class KBSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)
    mode: RetrievalMode = Field(default="hybrid_rerank", description="dense | bm25 | hybrid | hybrid_rerank")


class KBTextUploadRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=128)
    content: str = Field(..., min_length=20)


@router.get("/documents")
async def list_kb_docs(rag: HybridRAGService = Depends(get_rag_service)) -> list[dict[str, Any]]:
    return rag.list_documents()


@router.post("/documents/upload")
async def upload_kb_file(
    file: UploadFile = File(...),
    rag: HybridRAGService = Depends(get_rag_service),
) -> dict[str, Any]:
    data = await file.read()
    try:
        text = extract_text_from_upload(file.filename or "doc.md", data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    chunks = rag.add_document(file.filename or "doc.md", text)
    return {"source": file.filename, "chunks_indexed": chunks}


@router.post("/documents/text")
async def add_kb_text(
    req: KBTextUploadRequest,
    rag: HybridRAGService = Depends(get_rag_service),
) -> dict[str, Any]:
    chunks = rag.add_document(req.filename, req.content)
    return {"source": req.filename, "chunks_indexed": chunks}


@router.post("/search", response_model=RAGSearchResponse)
async def search_kb(
    req: KBSearchRequest,
    rag: HybridRAGService = Depends(get_rag_service),
) -> RAGSearchResponse:
    """调试检索接口：对比 dense / bm25 / hybrid(RRF) / hybrid_rerank 四种召回效果"""
    return rag.search(query=req.query, top_k=req.top_k, mode=req.mode)


@router.post("/ask", response_model=RAGAnswerResponse)
async def ask_kb(
    req: KBSearchRequest,
    rag: HybridRAGService = Depends(get_rag_service),
    llm: LLMClient = Depends(get_llm_client),
) -> RAGAnswerResponse:
    """带原文引用溯源 [1][2] 的知识库问答"""
    return await rag.answer_with_citations(llm=llm, query=req.query, top_k=req.top_k, mode=req.mode)
