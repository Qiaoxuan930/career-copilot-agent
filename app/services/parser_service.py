"""
多格式简历解析（PDF 双栏感知 / DOCX / Markdown / 纯文本）与结构化抽取服务（app/services/parser_service.py）

对应 SUP-05：
- PDF：优先使用 PyMuPDF(fitz) 按左右栏坐标块重排防乱序；若未安装 fitz 则无缝降级为纯 Python pypdf。
- DOCX：提取全部段落与表格单元格内容（很多求职简历把教育/技能排在 Word 表格里）。
- 抽取：通过 LLMClient.structured_extract 强制输出 ResumeProfile / JobRequirement JSON。
"""

import io
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.infra.llm_client import LLMClient
from app.schemas.career import JobRequirement, ResumeProfile

RESUME_EXTRACT_PROMPT = """你是资深技术招聘解析引擎。请从候选人简历原文中精准提取结构化信息：
1. skills 请拆成清晰的技术关键词（如 Python、FastAPI、LangGraph、Redis、PostgreSQL、Hybrid RAG）。
2. projects 完整保留每个项目的名称、技术栈和量化亮点（绝不编造简历中不存在的数字）。"""

JD_EXTRACT_PROMPT = """你是资深岗位 JD 分析引擎。请从岗位描述中精准提取：
1. must_have_skills：岗位明确要求“熟悉/掌握/必备”的核心硬技能关键词（精简为标准术语，如 Python、FastAPI、RAG、Agent、Function Calling、Redis）。
2. nice_to_have_skills：“加分项/优先/了解”类技能关键词。
3. core_responsibilities：3~6 条核心工作职责摘要。"""


def extract_text_from_pdf_bytes(data: bytes) -> str:
    """支持双栏坐标排序的 PDF 文本抽取（优先 fitz，无缝降级 pypdf）"""
    try:
        import fitz  # type: ignore[import-not-found]

        doc = fitz.open(stream=data, filetype="pdf")
        pages_text: list[str] = []
        for page in doc:
            mid_x = page.rect.width * 0.45
            blocks = [b for b in page.get_text("blocks") if b[4].strip()]
            # 检测是否为双栏布局：左右栏同时存在足够多的独立文本块
            left = sorted([b for b in blocks if b[2] <= page.rect.width * 0.55], key=lambda b: (b[1], b[0]))
            right = sorted([b for b in blocks if b[0] >= mid_x], key=lambda b: (b[1], b[0]))
            if len(left) >= 3 and len(right) >= 3:
                ordered = left + [b for b in blocks if b not in left]
            else:
                ordered = sorted(blocks, key=lambda b: (round(b[1], 1), b[0]))
            pages_text.append("\n".join(b[4].strip() for b in ordered))
        return "\n\n".join(pages_text).strip()
    except ImportError:
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()


def extract_text_from_docx_bytes(data: bytes) -> str:
    """提取 Word 简历中的全部段落与表格内容"""
    doc = DocxDocument(io.BytesIO(data))
    parts: list[str] = []
    for p in doc.paragraphs:
        if p.text.strip():
            parts.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts).strip()


def extract_text_from_upload(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf_bytes(content)
    if suffix == ".docx":
        return extract_text_from_docx_bytes(content)
    if suffix in {".md", ".txt"}:
        return content.decode("utf-8", errors="ignore").strip()
    raise ValueError(f"暂不支持的文件格式 '{suffix}'，请上传 PDF / DOCX / Markdown / TXT")


async def parse_resume_with_llm(llm: LLMClient, raw_text: str) -> ResumeProfile:
    return await llm.structured_extract(
        system_prompt=RESUME_EXTRACT_PROMPT,
        user_content=raw_text[:12000],
        schema=ResumeProfile,
    )


async def parse_jd_with_llm(llm: LLMClient, raw_text: str) -> JobRequirement:
    return await llm.structured_extract(
        system_prompt=JD_EXTRACT_PROMPT,
        user_content=raw_text[:8000],
        schema=JobRequirement,
    )
