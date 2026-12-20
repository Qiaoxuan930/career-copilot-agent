"""
CareerCopilot Agent 主入口（app/main.py）

Day 2 完整版：
- 启动自动建表 + 预加载内置 5 篇高频面经进 Hybrid RAG 引擎
- 挂载 5 大业务路由：简历匹配 / 投递漏斗 / Hybrid RAG 知识库 / LangGraph SSE 备考对话 / 压力模拟面试子图
- 挂载零依赖商业级多视图前端（GET /）
"""

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from loguru import logger

from app.api.applications import router as applications_router
from app.api.chat import router as chat_router
from app.api.interviews import router as interviews_router
from app.api.kb import router as kb_router
from app.api.resumes import router as resumes_router
from app.infra.config import Settings, get_settings
from app.infra.database import init_db
from app.services.rag_service import get_rag_service

settings = get_settings()
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(_: FastAPI):
    await init_db()
    rag = get_rag_service()
    logger.info("CareerCopilot ready | KB docs={}", len(rag.list_documents()))
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.2.0",
    description="面向技术岗求职者的多工具规划型 AI Agent（LangGraph + Hybrid RAG + SSE）",
    lifespan=lifespan,
)

app.include_router(resumes_router)
app.include_router(applications_router)
app.include_router(kb_router)
app.include_router(chat_router)
app.include_router(interviews_router)


@app.get("/", include_in_schema=False)
async def ui_home():
    return FileResponse(STATIC_INDEX)


@app.get("/health", tags=["system"])
async def health_check(cfg: Settings = Depends(get_settings)) -> dict[str, str]:
    return {
        "status": "ok",
        "app": cfg.app_name,
        "env": cfg.app_env,
        "model": cfg.llm_model,
    }
