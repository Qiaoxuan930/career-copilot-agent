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


@router.get("/documents/{source:path}")
async def get_kb_doc_detail(
    source: str,
    rag: HybridRAGService = Depends(get_rag_service),
) -> dict[str, Any]:
    doc = rag.get_document(source)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    return doc


@router.delete("/documents/{source:path}")
async def delete_kb_doc(
    source: str,
    rag: HybridRAGService = Depends(get_rag_service),
) -> dict[str, str]:
    try:
        deleted = rag.delete_document(source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="文档不存在")
    return {"status": "deleted", "source": source}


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
    safe_name = rag._sanitize_filename(file.filename or "doc.md")
    chunks = rag.add_document(safe_name, text, is_builtin=False, persist=True)
    return {"source": safe_name, "chunks_indexed": chunks}


@router.post("/documents/text")
async def add_kb_text(
    req: KBTextUploadRequest,
    rag: HybridRAGService = Depends(get_rag_service),
) -> dict[str, Any]:
    safe_name = rag._sanitize_filename(req.filename)
    chunks = rag.add_document(safe_name, req.content, is_builtin=False, persist=True)
    return {"source": safe_name, "chunks_indexed": chunks}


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
