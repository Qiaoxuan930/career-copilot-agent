from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "CareerCopilot Agent"
    app_env: str = "dev"
    app_debug: bool = True

    llm_api_key: str
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen3.8-max"
    llm_timeout_seconds: float = 90.0
    embedding_model: str = "text-embedding-v3"

    database_url: str = "sqlite+aiosqlite:///./career_copilot.db"
    followup_reminder_days: int = 7

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
