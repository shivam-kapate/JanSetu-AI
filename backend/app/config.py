from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import field_validator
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
    GEMINI_CHAT_FALLBACK_MODELS: str = "gemini-3-flash-preview,gemini-3.5-flash,gemini-flash-latest"
    EMBEDDING_MODEL: str = "gemini-embedding-2"
    EMBEDDING_DIM: int = 768
    LLM_TIMEOUT_MS: int = 20000
    CHAT_TIMEOUT_MS: int = 15000

    GROQ_API_KEY: str = ""
    GROQ_WHISPER_MODEL: str = "whisper-large-v3-turbo"
    GROQ_CHAT_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_CHAT_MODELS: str = "llama-3.3-70b-versatile,llama-3.1-8b-instant"
    GROQ_CHAT_TIMEOUT_SECONDS: float = 8.0
    CHAT_GEMINI_TIMEOUT_MS: int = 15000

    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_BASE_URL: str = "https://us.cloud.langfuse.com"
    LANGFUSE_HOST: str = "https://us.cloud.langfuse.com"

    CONFIDENCE_THRESHOLD: float = 0.80
    DUPLICATE_SIMILARITY_THRESHOLD: float = 0.82
    DUPLICATE_WINDOW_DAYS: int = 7
    ALLOWED_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    CORS_ORIGINS: str = ""
    SLA_CHECK_INTERVAL_SECONDS: int = 3600
    WEBHOOK_BASE_URL: str = "http://localhost:8000"

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def _normalize_postgres_scheme(cls, value: str) -> str:
        if isinstance(value, str) and value.startswith("postgres://"):
            return "postgresql://" + value[len("postgres://") :]
        return value

    @property
    def cors_origins_list(self) -> List[str]:
        raw = self.ALLOWED_ORIGINS or self.CORS_ORIGINS or ""
        parts = [o.strip() for o in raw.split(",") if o.strip()]
        if "*" in parts:
            return ["*"]
        # Always allow local Vite dev origins alongside deployed frontend origins
        for local_origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
            if local_origin not in parts:
                parts.append(local_origin)
        if self.CORS_ORIGINS:
            for extra in self.CORS_ORIGINS.split(","):
                e = extra.strip()
                if e and e != "*" and e not in parts:
                    parts.append(e)
        return parts

    @property
    def langfuse_url(self) -> str:
        return self.LANGFUSE_HOST or self.LANGFUSE_BASE_URL

    @property
    def groq_chat_models_list(self) -> List[str]:
        items = [m.strip() for m in self.GROQ_CHAT_MODELS.split(",") if m.strip()]
        if not items and self.GROQ_CHAT_MODEL:
            items.append(self.GROQ_CHAT_MODEL)
        return list(dict.fromkeys(items))

    @property
    def gemini_chat_models_list(self) -> List[str]:
        raw = [self.GEMINI_MODEL]
        if self.GEMINI_CHAT_FALLBACK_MODELS:
            raw.extend(m.strip() for m in self.GEMINI_CHAT_FALLBACK_MODELS.split(",") if m.strip())
        if self.GEMINI_FALLBACK_MODEL:
            raw.append(self.GEMINI_FALLBACK_MODEL.strip())
        return list(dict.fromkeys(m for m in raw if m))


@lru_cache
def get_settings() -> Settings:
    return Settings()
