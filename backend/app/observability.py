import re
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from langfuse import Langfuse

from app.config import get_settings


PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ADDRESS_RE = re.compile(
    r"\b(?:house\s*no\.?|flat\s*no\.?|plot\s*no\.?|door\s*no\.?|apt\.?|apartment|room\s*no\.?)\s*[:#-]?\s*[A-Za-z0-9/-]+",
    re.IGNORECASE,
)

PII_KEYS = {
    "complainant_name",
    "complainant_contact",
    "name",
    "phone",
    "mobile",
    "email",
    "exact_address",
    "address",
    "contact",
}


def scrub_text(
    text: str,
    known_names: list[str] | None = None,
    known_contacts: list[str] | None = None,
) -> str:
    if not text:
        return text
    cleaned = PHONE_RE.sub("[REDACTED_PHONE]", text)
    cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = ADDRESS_RE.sub("[REDACTED_ADDRESS]", cleaned)
    for val in (known_names or []):
        v = (val or "").strip()
        if len(v) >= 2:
            cleaned = re.sub(re.escape(v), "[REDACTED_NAME]", cleaned, flags=re.IGNORECASE)
    for val in (known_contacts or []):
        v = (val or "").strip()
        if len(v) >= 3:
            cleaned = re.sub(re.escape(v), "[REDACTED_CONTACT]", cleaned, flags=re.IGNORECASE)
    return cleaned


def scrub_pii(
    data: Any,
    known_names: list[str] | None = None,
    known_contacts: list[str] | None = None,
) -> Any:
    """Recursively strip names, phone numbers, emails, and exact addresses before sending to Langfuse."""
    if isinstance(data, str):
        return scrub_text(data, known_names=known_names, known_contacts=known_contacts)
    if isinstance(data, list):
        return [scrub_pii(item, known_names, known_contacts) for item in data]
    if isinstance(data, dict):
        sanitized: dict[str, Any] = {}
        for k, v in data.items():
            if str(k).lower() in PII_KEYS:
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = scrub_pii(v, known_names, known_contacts)
        return sanitized
    return data


def get_langfuse_client() -> Optional[Langfuse]:
    settings = get_settings()
    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        return None
    try:
        return Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.langfuse_url,
        )
    except Exception:
        return None


class TraceSession:
    """Manages one Langfuse trace per grievance with child spans per agent and public URL."""

    def __init__(
        self,
        grievance_id: str,
        known_names: list[str] | None = None,
        known_contacts: list[str] | None = None,
    ):
        self.grievance_id = grievance_id
        self.known_names = known_names or []
        self.known_contacts = known_contacts or []
        self.client = get_langfuse_client()
        self.trace_id: Optional[str] = None
        self.trace_url: Optional[str] = None
        self._root_cm = None
        self._root_span = None

    def __enter__(self) -> "TraceSession":
        if self.client is None:
            return self
        try:
            self._root_cm = self.client.start_as_current_observation(
                name=f"grievance-pipeline-{self.grievance_id}",
                as_type="chain",
                input={"grievance_id": self.grievance_id},
                metadata={"system": "JanSetu-AI", "pii_scrubbed": True},
            )
            self._root_span = self._root_cm.__enter__()
            self.client.set_current_trace_as_public()
            self.trace_id = self.client.get_current_trace_id()
            self.trace_url = self.client.get_trace_url(trace_id=self.trace_id)
        except Exception:
            self._root_cm = None
            self._root_span = None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._root_cm is not None:
            try:
                if exc_val is not None and self._root_span is not None:
                    self._root_span.update(
                        level="ERROR",
                        status_message=scrub_text(str(exc_val), self.known_names, self.known_contacts),
                    )
                self._root_cm.__exit__(exc_type, exc_val, exc_tb)
            except Exception:
                pass
        if self.client is not None:
            try:
                self.client.flush()
            except Exception:
                pass

    def update_root_output(self, output: dict[str, Any]) -> None:
        if self._root_span is not None:
            try:
                self._root_span.update(
                    output=scrub_pii(output, self.known_names, self.known_contacts)
                )
            except Exception:
                pass

    @contextmanager
    def agent_span(
        self,
        agent_name: str,
        input_data: Any = None,
        model: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Create a child observation span for an agent; caller populates result dict."""
        result_holder: dict[str, Any] = {}
        if self.client is None or self._root_span is None:
            yield result_holder
            return

        scrubbed_in = scrub_pii(input_data, self.known_names, self.known_contacts)
        cm = None
        span = None
        try:
            cm = self.client.start_as_current_observation(
                name=f"agent-{agent_name}",
                as_type="agent",
                input=scrubbed_in,
                model=model or None,
            )
            span = cm.__enter__()
            yield result_holder
        except Exception as exc:
            if span is not None:
                try:
                    span.update(
                        level="ERROR",
                        status_message=scrub_text(str(exc), self.known_names, self.known_contacts),
                    )
                except Exception:
                    pass
            raise
        finally:
            if cm is not None:
                try:
                    if span is not None and result_holder:
                        span.update(
                            output=scrub_pii(result_holder, self.known_names, self.known_contacts)
                        )
                    cm.__exit__(None, None, None)
                except Exception:
                    pass
