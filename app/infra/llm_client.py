"""
LLM 异步客户端（支持结构化 JSON 抽取容错重试 + Token/耗时追踪）
"""

from functools import lru_cache
import json
import re
import time
from typing import Any, TypeVar

from loguru import logger
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from app.infra.config import get_settings

T = TypeVar("T", bound=BaseModel)


class LLMTextResponse(BaseModel):
    content: str
    model: str
    total_tokens: int = 0
    latency_ms: int = 0


def extract_json_object(raw: str) -> dict[str, Any]:
    """容错提取 JSON 对象（自动剥离 ```json 代码块）"""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError("无法从模型输出中提取合法 JSON 对象")


class LLMClient:
    def __init__(self) -> None:
        settings = get_settings()
        self.default_model = settings.llm_model
        self.base_url = settings.llm_base_url
        self.is_dashscope = "dashscope" in self.base_url.lower() or "aliyun" in self.base_url.lower()
        self.client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=max(settings.llm_timeout_seconds, 90.0),
        )

    def _extra_body(self, disable_thinking: bool = True) -> dict[str, Any] | None:
        """Qwen3 系列推理模型默认开启深度思考会拉高 TTFT 至 50s+；在线实时问答/路由关闭非必要 thinking 降延迟"""
        if self.is_dashscope and disable_thinking:
            return {"enable_thinking": False}
        return None

    async def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        model: str | None = None,
        max_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> LLMTextResponse:
        target = model or self.default_model
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": target,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        extra = self._extra_body(disable_thinking=disable_thinking)
        if extra:
            kwargs["extra_body"] = extra
        resp = await self.client.chat.completions.create(**kwargs)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        content = resp.choices[0].message.content or ""
        tokens = resp.usage.total_tokens if resp.usage else 0
        logger.info("CareerCopilot LLM | model={} latency={}ms tokens={}", target, latency_ms, tokens)
        return LLMTextResponse(content=content, model=target, total_tokens=tokens, latency_ms=latency_ms)

    async def structured_extract(
        self,
        system_prompt: str,
        user_content: str,
        schema: type[T],
        max_retries: int = 2,
        max_tokens: int | None = None,
    ) -> T:
        """强类型结构化抽取：Schema 约束 + Pydantic 校验失败自动回喂自愈重试"""
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\n"
                    "【输出硬性要求】严格输出纯 JSON 对象（禁止输出 Markdown 解释文字），"
                    f"字段必须符合以下 JSON Schema：\n{schema_json}"
                ),
            },
            {"role": "user", "content": user_content},
        ]

        last_err: Exception | None = None
        for attempt in range(max_retries):
            resp = await self.chat(messages=messages, temperature=0.1, max_tokens=max_tokens)
            try:
                data = extract_json_object(resp.content)
                return schema.model_validate(data)
            except (ValueError, ValidationError) as exc:
                last_err = exc
                logger.warning("Structured extract attempt {} failed: {}", attempt + 1, exc)
                messages.append({"role": "assistant", "content": resp.content})
                messages.append(
                    {
                        "role": "user",
                        "content": f"你上一次输出的 JSON 校验失败：{exc}。请修正并只输出合法纯 JSON。",
                    }
                )
        raise RuntimeError(f"结构化抽取连续 {max_retries} 次失败: {last_err}")


@lru_cache
def get_llm_client() -> LLMClient:
    return LLMClient()
