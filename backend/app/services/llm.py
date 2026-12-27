import time
from typing import TypeVar

from google import genai
from google.genai import types
from groq import Groq
from pydantic import BaseModel

from app.config import get_settings


T = TypeVar("T", bound=BaseModel)


class AIServiceError(RuntimeError):
    """Raised when an external AI provider fails after retries."""


def _get_gemini_client() -> genai.Client:
    settings = get_settings()
    if not settings.GEMINI_API_KEY:
        raise AIServiceError("GEMINI_API_KEY is not configured")
    return genai.Client(
        api_key=settings.GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=25_000),
    )


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        code in msg
        for code in (
            "429",
            "503",
            "504",
            "RESOURCE_EXHAUSTED",
            "UNAVAILABLE",
            "DEADLINE_EXCEEDED",
            "TIMEOUT",
            "TIMED OUT",
        )
    )


def generate_structured(
    prompt: str,
    response_schema: type[T],
    system_instruction: str = "",
    temperature: float = 0.1,
) -> tuple[T, str]:
    """Call Gemini with structured Pydantic JSON output, retry on transient overload."""
    settings = get_settings()
    client = _get_gemini_client()

    models_to_try = [settings.GEMINI_MODEL]
    if settings.GEMINI_FALLBACK_MODEL and settings.GEMINI_FALLBACK_MODEL != settings.GEMINI_MODEL:
        models_to_try.append(settings.GEMINI_FALLBACK_MODEL)

    last_err: Exception | None = None
    for model_name in models_to_try:
        for attempt in range(3):
            try:
                config = types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                    system_instruction=system_instruction or None,
                )
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                if getattr(resp, "parsed", None) is not None:
                    parsed = resp.parsed
                    if isinstance(parsed, response_schema):
                        return parsed, model_name
                    return response_schema.model_validate(parsed), model_name
                if resp.text:
                    return response_schema.model_validate_json(resp.text), model_name
                raise AIServiceError(f"Empty response from model {model_name}")
            except Exception as exc:
                last_err = exc
                if _is_transient_error(exc) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if _is_transient_error(exc):
                    break
                raise AIServiceError(f"Gemini error ({model_name}): {exc}") from exc

    raise AIServiceError(f"Gemini failed across models {models_to_try}: {last_err}") from last_err


def embed_texts(texts: list[str], batch_size: int = 40) -> list[list[float]]:
    """Embed texts in batches using EMBEDDING_MODEL with retry on rate limits."""
    if not texts:
        return []
    settings = get_settings()
    client = _get_gemini_client()
    all_embeddings: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_contents = [
            types.Content(parts=[types.Part.from_text(text=item)]) for item in batch
        ]
        last_err: Exception | None = None
        for attempt in range(5):
            try:
                resp = client.models.embed_content(
                    model=settings.EMBEDDING_MODEL,
                    contents=batch_contents,
                    config=types.EmbedContentConfig(
                        output_dimensionality=settings.EMBEDDING_DIM
                    ),
                )
                if not resp.embeddings or len(resp.embeddings) != len(batch):
                    raise AIServiceError("Unexpected embedding count returned")
                for emb in resp.embeddings:
                    all_embeddings.append(list(emb.values))
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if _is_transient_error(exc) and attempt < 4:
                    time.sleep(min(2.0 * (2**attempt), 20.0))
                    continue
                raise AIServiceError(f"Embedding failed: {exc}") from exc
        if last_err is not None:
            raise AIServiceError(f"Embedding failed after retries: {last_err}") from last_err

    return all_embeddings


def embed_query(text: str) -> list[float]:
    return embed_texts([text], batch_size=1)[0]


def transcribe_audio(audio_bytes: bytes, filename: str, language: str = "en") -> str:
    """Transcribe mr/hi/en audio via Groq Whisper."""
    settings = get_settings()
    if not settings.GROQ_API_KEY:
        raise AIServiceError("GROQ_API_KEY is not configured")
    lang_code = language if language in ("mr", "hi", "en") else "en"
    client = Groq(api_key=settings.GROQ_API_KEY)
    try:
        transcription = client.audio.transcriptions.create(
            file=(filename or "audio.wav", audio_bytes),
            model=settings.GROQ_WHISPER_MODEL,
            language=lang_code,
            response_format="json",
        )
        text = getattr(transcription, "text", None) or ""
        if not text.strip():
            raise AIServiceError("Empty transcription returned from Groq Whisper")
        return text.strip()
    except AIServiceError:
        raise
    except Exception as exc:
        raise AIServiceError(f"Groq Whisper transcription failed: {exc}") from exc
