from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Application settings loaded from backend/.env and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATABASE_URL: str
    JWT_SECRET: str
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 1440
    WEBHOOK_SECRET: str

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.8-flash"
    GEMINI_FALLBACK_MODEL: str = ""
    EMBEDDING_MODEL: str = "gemini-embedding-2"
    EMBEDDING_DIM: int = 768

    GROQ_API_KEY: str = ""
    GROQ_WHISPER_MODEL: str = "whisper-large-v3-turbo"

    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_BASE_URL: str = "https://us.cloud.langfuse.com"
    LANGFUSE_HOST: str = "https://us.cloud.langfuse.com"

    CONFIDENCE_THRESHOLD: float = 0.80
    DUPLICATE_SIMILARITY_THRESHOLD: float = 0.82
    DUPLICATE_WINDOW_DAYS: int = 7
    CORS_ORIGINS: str = "http://localhost:5173"
    SLA_CHECK_INTERVAL_SECONDS: int = 3600
    WEBHOOK_BASE_URL: str = "http://localhost:8000"

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def langfuse_url(self) -> str:
        return self.LANGFUSE_HOST or self.LANGFUSE_BASE_URL


@lru_cache
def get_settings() -> Settings:
    return Settings()
