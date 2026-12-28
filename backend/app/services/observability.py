import logging
import threading
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from langfuse import Langfuse

from app.config import get_settings
from app.services.safety import scrub_pii, scrub_text


logger = logging.getLogger(__name__)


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
    except Exception as exc:
        logger.warning("Langfuse initialization failed; tracing disabled for request: %s", exc)
        return None


class TraceSession:
    """Manages one Langfuse trace per grievance with PII-scrubbed child spans per agent."""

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
        except Exception as exc:
            logger.warning("Langfuse root trace start failed: %s", exc)
            self._root_cm = None
            self._root_span = None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._root_cm is not None:
            try:
                if exc_val is not None and self._root_span is not None:
                    self._root_span.update(
                        level="ERROR",
                        status_message=scrub_text(
                            str(exc_val), self.known_names, self.known_contacts
                        ),
                    )
                self._root_cm.__exit__(exc_type, exc_val, exc_tb)
            except Exception as exc:
                logger.warning("Langfuse root trace close failed: %s", exc)
        if self.client is not None:
            try:
                self.client.flush()
            except Exception as exc:
                logger.warning("Langfuse flush failed: %s", exc)

    def update_root_output(self, output: dict[str, Any]) -> None:
        if self._root_span is not None:
            try:
                self._root_span.update(
                    output=scrub_pii(output, self.known_names, self.known_contacts)
                )
            except Exception as exc:
                logger.warning("Langfuse root output update failed: %s", exc)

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
                name=agent_name,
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
                        status_message=scrub_text(
                            str(exc), self.known_names, self.known_contacts
                        ),
                    )
                except Exception:
                    pass
            raise
        finally:
            if cm is not None:
                try:
                    if span is not None and result_holder:
                        span.update(
                            output=scrub_pii(
                                result_holder, self.known_names, self.known_contacts
                            )
                        )
                    cm.__exit__(None, None, None)
                except Exception as exc:
                    logger.warning("Langfuse agent span close failed (%s): %s", agent_name, exc)


def trace_chat_turn(
    *,
    session_id: str,
    user_message: str,
    bot_reply: str,
    intent: str,
    language: str,
    used_fallback: bool,
    known_names: list[str] | None = None,
    known_contacts: list[str] | None = None,
) -> Optional[str]:
    """Dispatch a PII-scrubbed Langfuse chatbot trace in a daemon thread so HTTP response is never blocked."""
    settings = get_settings()
    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        return None

    def _worker() -> None:
        client = get_langfuse_client()
        if client is None:
            return
        try:
            with client.start_as_current_observation(
                name="chatbot-turn",
                as_type="agent",
                input=scrub_pii(
                    {"session_id": session_id, "message": user_message, "language": language},
                    known_names=known_names,
                    known_contacts=known_contacts,
                ),
                metadata={"intent": intent, "used_fallback": used_fallback},
            ) as span:
                span.update(
                    output=scrub_pii(
                        {"reply": bot_reply, "intent": intent, "language": language},
                        known_names=known_names,
                        known_contacts=known_contacts,
                    )
                )
            client.flush()
        except Exception as exc:
            logger.warning("Langfuse chatbot trace failed: %s", exc)

    threading.Thread(target=_worker, daemon=True).start()
    return None
