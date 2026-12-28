import json
import logging
import re
from typing import TypeVar

from google import genai
from google.genai import types
from groq import Groq
from pydantic import BaseModel
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.config import get_settings


logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class AIServiceError(RuntimeError):
    """Raised when an external AI provider fails after retries."""


class EmbeddingError(AIServiceError):
    """Raised when text embedding fails or returns unexpected dimensionality."""


def _is_transient_error(exc: BaseException) -> bool:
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
            "CONNECTION",
            "RESET",
        )
    )


def _get_gemini_client(timeout_ms: int | None = None) -> genai.Client:
    settings = get_settings()
    if not settings.GEMINI_API_KEY:
        raise AIServiceError("GEMINI_API_KEY is not configured")
    # Google GenAI rejects deadlines below 10s with 400 INVALID_ARGUMENT
    effective_timeout = max(int(timeout_ms or settings.LLM_TIMEOUT_MS), 10_000)
    return genai.Client(
        api_key=settings.GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=effective_timeout),
    )


def generate_structured(
    prompt: str,
    response_schema: type[T],
    system_instruction: str = "",
    temperature: float = 0.1,
    timeout_ms: int | None = None,
    max_attempts: int = 3,
    allow_fallback_model: bool = True,
) -> tuple[T, str]:
    """Call Gemini with structured JSON output, disabled AFC, tenacity retries, and strict timeout."""
    settings = get_settings()
    client = _get_gemini_client(timeout_ms=timeout_ms)

    models_to_try = [settings.GEMINI_MODEL]
    if (
        allow_fallback_model
        and settings.GEMINI_FALLBACK_MODEL
        and settings.GEMINI_FALLBACK_MODEL != settings.GEMINI_MODEL
    ):
        models_to_try.append(settings.GEMINI_FALLBACK_MODEL)

    last_err: BaseException | None = None
    for model_name in models_to_try:
        try:
            for attempt in Retrying(
                stop=stop_after_attempt(max(1, max_attempts)),
                wait=wait_exponential(multiplier=1, min=1, max=6),
                retry=retry_if_exception(_is_transient_error),
                reraise=True,
            ):
                with attempt:
                    config = types.GenerateContentConfig(
                        temperature=temperature,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        system_instruction=system_instruction or None,
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(
                            disable=True
                        ),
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
            if _is_transient_error(exc):
                logger.warning("Gemini model %s failed transiently: %s", model_name, exc)
                continue
            raise AIServiceError(f"Gemini error ({model_name}): {exc}") from exc

    raise AIServiceError(f"Gemini failed across models {models_to_try}: {last_err}") from last_err


def embed_texts(texts: list[str], batch_size: int = 40) -> list[list[float]]:
    """Embed texts in batches using EMBEDDING_MODEL, guaranteeing 768-dim vectors."""
    if not texts:
        return []
    settings = get_settings()
    expected_dim = settings.EMBEDDING_DIM
    client = _get_gemini_client(timeout_ms=settings.LLM_TIMEOUT_MS)
    all_embeddings: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_contents = [
            types.Content(parts=[types.Part.from_text(text=item)]) for item in batch
        ]
        try:
            for attempt in Retrying(
                stop=stop_after_attempt(4),
                wait=wait_exponential(multiplier=1.5, min=1.5, max=12),
                retry=retry_if_exception(_is_transient_error),
                reraise=True,
            ):
                with attempt:
                    resp = client.models.embed_content(
                        model=settings.EMBEDDING_MODEL,
                        contents=batch_contents,
                        config=types.EmbedContentConfig(
                            output_dimensionality=expected_dim
                        ),
                    )
                    if not resp.embeddings or len(resp.embeddings) != len(batch):
                        raise EmbeddingError(
                            f"Unexpected embedding count: expected {len(batch)}, got "
                            f"{len(resp.embeddings) if resp.embeddings else 0}"
                        )
                    for emb in resp.embeddings:
                        vec = [float(x) for x in emb.values]
                        if len(vec) != expected_dim:
                            raise EmbeddingError(
                                f"Expected {expected_dim}-dim vector, got {len(vec)}"
                            )
                        all_embeddings.append(vec)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Embedding failed: {exc}") from exc

    return all_embeddings


def get_embedding(text: str) -> list[float]:
    """Return a single 768-dim embedding vector or raise EmbeddingError."""
    clean = (text or "").strip()
    if not clean:
        raise EmbeddingError("Cannot embed empty text")
    return embed_texts([clean], batch_size=1)[0]


def embed_query(text: str) -> list[float]:
    """Backward-compatible alias for get_embedding."""
    return get_embedding(text)


def _extract_json_object(raw: str) -> str | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return None


_VALID_INTENTS = {"TRACK_STATUS", "FILE_HELP", "SLA_INFO", "EMERGENCY_SAFETY", "GENERAL"}
_VALID_LANGS = {"en", "hi", "mr"}


def _coerce_chat_payload(
    raw_text: str,
    detected_lang: str,
    default_intent: str = "GENERAL",
    default_actions: list[str] | None = None,
) -> dict:
    """Parse LLM JSON safely; if JSON fails, wrap the plain text reply without discarding it."""
    fallback_actions = list(default_actions or [])[:3]
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()

    candidate = _extract_json_object(text)
    if candidate:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict) and str(data.get("reply") or "").strip():
                lang = str(data.get("language") or "").strip().lower()
                intent = str(data.get("intent") or "").strip().upper()
                actions_raw = data.get("suggested_actions")
                actions = (
                    [str(a).strip() for a in actions_raw if str(a).strip()][:3]
                    if isinstance(actions_raw, list)
                    else []
                )
                return {
                    "reply": str(data["reply"]).strip(),
                    "language": lang if lang in _VALID_LANGS else detected_lang,
                    "intent": intent if intent in _VALID_INTENTS else default_intent,
                    "suggested_actions": actions or fallback_actions,
                }
        except Exception:
            pass

    return {
        "reply": text,
        "language": detected_lang if detected_lang in _VALID_LANGS else "en",
        "intent": default_intent if default_intent in _VALID_INTENTS else "GENERAL",
        "suggested_actions": fallback_actions,
    }


def generate_chat_reply(
    *,
    messages: list[dict[str, str]],
    system_instruction: str,
    detected_lang: str,
    default_intent: str = "GENERAL",
    default_actions: list[str] | None = None,
    temperature: float = 0.3,
) -> tuple[dict, str]:
    """
    Bulletproof multi-model chat completion:
      Tier 1: Groq fast chat (GROQ_CHAT_MODELS, 8s timeout, 0 retries, plain-text retry on JSON error)
      Tier 2: Gemini multi-model fallback (GEMINI_MODEL + GEMINI_CHAT_FALLBACK_MODELS, 15s timeout)
    Never discards valid LLM text when strict JSON parsing fails.
    """
    settings = get_settings()
    sys_prompt = (system_instruction or "").strip()
    if "json" not in sys_prompt.lower():
        sys_prompt = (
            sys_prompt
            + "\nReturn valid JSON with keys: reply, language, intent, suggested_actions."
        ).strip()

    # Tier 1: Groq fast chat
    if not settings.GROQ_API_KEY or not settings.GROQ_API_KEY.strip():
        logger.warning("[Chatbot WARN] GROQ_API_KEY is missing, skipping Groq.")
        print("[Chatbot WARN] GROQ_API_KEY is missing, skipping Groq.", flush=True)
    else:
        groq_client = Groq(
            api_key=settings.GROQ_API_KEY,
            timeout=settings.GROQ_CHAT_TIMEOUT_SECONDS,
            max_retries=0,
        )
        groq_messages = [{"role": "system", "content": sys_prompt}] + list(messages)
        for model_name in settings.groq_chat_models_list:
            try:
                resp = groq_client.chat.completions.create(
                    model=model_name,
                    messages=groq_messages,
                    temperature=temperature,
                    max_tokens=360,
                    response_format={"type": "json_object"},
                )
                content = (resp.choices[0].message.content or "").strip() if resp.choices else ""
                if content:
                    return (
                        _coerce_chat_payload(content, detected_lang, default_intent, default_actions),
                        f"groq:{model_name}",
                    )
                raise AIServiceError("Empty response from Groq json_object mode")
            except Exception as exc:
                msg = str(exc).lower()
                is_json_or_400 = "400" in msg or "json" in msg or "response_format" in msg
                if is_json_or_400:
                    logger.warning("[Chatbot WARN] Groq %s json_object failed (%s); retrying plain text", model_name, exc)
                    print(f"[Chatbot WARN] Groq {model_name} json_object failed: {exc}; retrying plain text", flush=True)
                    try:
                        resp_plain = groq_client.chat.completions.create(
                            model=model_name,
                            messages=groq_messages,
                            temperature=temperature,
                            max_tokens=360,
                        )
                        plain = (
                            (resp_plain.choices[0].message.content or "").strip()
                            if resp_plain.choices
                            else ""
                        )
                        if plain:
                            return (
                                _coerce_chat_payload(plain, detected_lang, default_intent, default_actions),
                                f"groq:{model_name}",
                            )
                    except Exception as plain_exc:
                        logger.error("[Chatbot ERROR] Groq %s plain text failed: %s", model_name, plain_exc)
                        print(f"[Chatbot ERROR] Groq {model_name} failed: {plain_exc}", flush=True)
                        continue
                else:
                    logger.error("[Chatbot ERROR] Groq %s failed: %s", model_name, exc)
                    print(f"[Chatbot ERROR] Groq {model_name} failed: {exc}", flush=True)

    # Tier 2: Gemini multi-model fallback
    if not settings.GEMINI_API_KEY or not settings.GEMINI_API_KEY.strip():
        raise AIServiceError("Both Groq and GEMINI_API_KEY unavailable")

    gem_client = _get_gemini_client(timeout_ms=max(settings.CHAT_GEMINI_TIMEOUT_MS, 10_000))
    gem_contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in messages
        if m.get("content")
    ]

    last_gem_err: BaseException | None = None
    for model_name in settings.gemini_chat_models_list:
        try:
            cfg = types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
                system_instruction=sys_prompt,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )
            resp = gem_client.models.generate_content(
                model=model_name,
                contents=gem_contents,
                config=cfg,
            )
            raw_text = (resp.text or "").strip()
            if raw_text:
                return (
                    _coerce_chat_payload(raw_text, detected_lang, default_intent, default_actions),
                    f"gemini:{model_name}",
                )
            raise AIServiceError(f"Empty text from Gemini {model_name}")
        except Exception as exc:
            last_gem_err = exc
            logger.warning("[Chatbot WARN] Gemini %s failed: %s", model_name, exc)
            print(f"[Chatbot WARN] Gemini {model_name} failed: {exc}", flush=True)
            continue

    raise AIServiceError(f"All Groq and Gemini chat models failed; last_gemini_err={last_gem_err}")


def transcribe_audio(audio_bytes: bytes, filename: str, language: str = "en") -> str:
    """Transcribe mr/hi/en audio via Groq Whisper with timeout and retry."""
    settings = get_settings()
    if not settings.GROQ_API_KEY:
        raise AIServiceError("GROQ_API_KEY is not configured")
    lang_code = language if language in ("mr", "hi", "en") else "en"
    client = Groq(api_key=settings.GROQ_API_KEY, timeout=20.0)
    try:
        for attempt in Retrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=4),
            retry=retry_if_exception(_is_transient_error),
            reraise=True,
        ):
            with attempt:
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
