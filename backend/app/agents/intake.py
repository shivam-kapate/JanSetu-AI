from typing import Literal, Optional

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.models import Category, IntakeDraft
from app.schemas import IntakeAgentOutput
from app.services.llm import AIServiceError, generate_structured, transcribe_audio


class _IntakeLLMResult(BaseModel):
    english_summary: str = Field(
        description="Clear, concise English summary of the grievance (2-3 sentences), preserving facts."
    )
    category_id: str = Field(
        description="Exact category_id from the provided catalog (e.g. C001..C030)."
    )
    taluka: Optional[str] = Field(
        default=None,
        description="Taluka name in Nanded district if mentioned (e.g. Nanded, Bhokar, Kinwat, Loha, Mukhed, Degloor, Hadgaon, Biloli, Kandhar, Mudkhed, Ardhapur, Naigaon, Mahur, Dharmabad, Umri, Himayatnagar), else null.",
    )
    locality: Optional[str] = Field(
        default=None,
        description="Broad locality/village/ward name if mentioned, else null.",
    )
    urgency: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = "MEDIUM"
    sentiment: Literal["CALM", "CONCERNED", "FRUSTRATED", "DISTRESSED", "URGENT"] = "CONCERNED"
    affected_population: int = Field(default=1, ge=1)
    missing_details: list[str] = Field(
        default_factory=list,
        description="List of any missing details helpful for resolution (e.g. landmark, taluka, duration).",
    )
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(description="Brief classification rationale.")


def _resolve_category(db: Session, candidate_id: str) -> Category:
    cat = db.query(Category).filter(Category.category_id == candidate_id).first()
    if cat is not None:
        return cat
    fallback = db.query(Category).filter(Category.category_id == "C028").first()
    if fallback is not None:
        return fallback
    first_cat = db.query(Category).first()
    if first_cat is None:
        raise RuntimeError("Categories table is empty; run seed script first.")
    return first_cat


def run_intake_agent(
    db: Session,
    *,
    text: str | None = None,
    audio_bytes: bytes | None = None,
    audio_filename: str | None = None,
    language: str = "en",
) -> IntakeAgentOutput:
    """Agent 1: Intake (text or mr/hi/en audio -> english_summary, structured fields, missing_details)."""
    lang = language if language in ("mr", "hi", "en") else "en"

    original_text = (text or "").strip()
    if not original_text and audio_bytes:
        try:
            original_text = transcribe_audio(
                audio_bytes=audio_bytes,
                filename=audio_filename or "voice.wav",
                language=lang,
            )
        except AIServiceError as exc:
            fallback_cat = _resolve_category(db, "C028")
            return IntakeAgentOutput(
                original_text="[Audio transcription failed]",
                english_summary="Audio grievance submitted; transcription failed and requires human review.",
                category_id=fallback_cat.category_id,
                category_name=fallback_cat.category,
                subcategory=fallback_cat.subcategory,
                taluka=None,
                locality=None,
                urgency="MEDIUM",
                sentiment="CONCERNED",
                affected_population=1,
                missing_details=["Audio transcription unavailable; officer must review audio/details"],
                confidence=0.0,
                reasoning=f"Groq Whisper failed: {exc}",
                model_used="",
                ai_failed=True,
            )

    if not original_text:
        raise ValueError("Either text or non-empty audio must be provided.")

    categories = db.query(Category).order_by(Category.category_id).all()
    catalog_text = "\n".join(
        f"{c.category_id}: {c.category} -> {c.subcategory}" for c in categories
    )

    prompt = (
        "You are Agent 1 (Intake) for JanSetu AI civic grievance portal.\n"
        f"Citizen input language code: {lang}\n"
        "Category catalog (choose the single best category_id):\n"
        f"{catalog_text}\n\n"
        f"Citizen grievance text:\n{original_text}\n\n"
        "Extract an accurate English summary, best category_id, taluka, locality, urgency, sentiment, "
        "estimated affected_population (>=1), missing_details, and your classification confidence (0.0-1.0)."
    )

    try:
        parsed, model_used = generate_structured(
            prompt=prompt,
            response_schema=_IntakeLLMResult,
            system_instruction="Respond strictly with valid JSON matching the schema. Do not invent facts.",
            temperature=0.1,
        )
        cat = _resolve_category(db, parsed.category_id)
        return IntakeAgentOutput(
            original_text=original_text,
            english_summary=parsed.english_summary.strip() or original_text[:500],
            category_id=cat.category_id,
            category_name=cat.category,
            subcategory=cat.subcategory,
            taluka=parsed.taluka.strip() if parsed.taluka else None,
            locality=parsed.locality.strip() if parsed.locality else None,
            urgency=parsed.urgency,
            sentiment=parsed.sentiment,
            affected_population=max(1, int(parsed.affected_population)),
            missing_details=list(parsed.missing_details or []),
            confidence=max(0.0, min(1.0, float(parsed.confidence))),
            reasoning=parsed.reasoning,
            model_used=model_used,
            ai_failed=False,
        )
    except AIServiceError as exc:
        fallback_cat = _resolve_category(db, "C028")
        return IntakeAgentOutput(
            original_text=original_text,
            english_summary=original_text[:500],
            category_id=fallback_cat.category_id,
            category_name=fallback_cat.category,
            subcategory=fallback_cat.subcategory,
            taluka=None,
            locality=None,
            urgency="MEDIUM",
            sentiment="CONCERNED",
            affected_population=1,
            missing_details=["AI intake unavailable; queued for human review"],
            confidence=0.0,
            reasoning=f"Intake AI failed: {exc}",
            model_used="",
            ai_failed=True,
        )


def reassess_draft_with_edits(
    db: Session,
    draft: IntakeDraft,
    *,
    edited_description: str | None = None,
    edited_taluka: str | None = None,
    edited_locality: str | None = None,
) -> IntakeAgentOutput:
    """Re-run intake classification on server after citizen edits so client cannot bypass policy."""
    if edited_description and edited_description.strip():
        result = run_intake_agent(
            db,
            text=edited_description.strip(),
            language=draft.language,
        )
        if edited_taluka and edited_taluka.strip():
            result.taluka = edited_taluka.strip()
        elif not result.taluka:
            result.taluka = draft.taluka
        if edited_locality and edited_locality.strip():
            result.locality = edited_locality.strip()
        elif not result.locality:
            result.locality = draft.locality
        return result

    # No description edit; re-use draft's text & re-verify category exists in DB
    cat = _resolve_category(db, draft.category_id or "C028")
    return IntakeAgentOutput(
        original_text=draft.original_text,
        english_summary=draft.english_summary,
        category_id=cat.category_id,
        category_name=cat.category,
        subcategory=cat.subcategory,
        taluka=(edited_taluka.strip() if edited_taluka and edited_taluka.strip() else draft.taluka),
        locality=(edited_locality.strip() if edited_locality and edited_locality.strip() else draft.locality),
        urgency=draft.urgency if draft.urgency in ("LOW", "MEDIUM", "HIGH", "CRITICAL") else "MEDIUM",
        sentiment=draft.sentiment,
        affected_population=max(1, int(draft.affected_population or 1)),
        missing_details=list(draft.missing_details or []),
        confidence=0.0 if draft.ai_failed else float(draft.confidence or 0.0),
        reasoning=draft.ai_reasoning or "Verified stored draft on confirm",
        model_used=draft.model_used or "",
        ai_failed=bool(draft.ai_failed),
    )
