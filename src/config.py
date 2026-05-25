from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # Search
    tavily_api_key: str = ""

    # LangSmith
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "research-assistant-agent"

    # Database (async for FastAPI, sync derived for Celery)
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/research_assistant"

    # Redis / Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # ChromaDB
    chroma_persist_dir: str = "./chroma_data"

    # App
    app_env: str = "development"
    log_level: str = "INFO"

    # LLM model selection
    llm_model: str = "gpt-4o"
    llm_temperature: float = 0.1

    @property
    def sync_database_url(self) -> str:
        return self.database_url.replace(
            "postgresql+asyncpg://", "postgresql+psycopg2://"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()