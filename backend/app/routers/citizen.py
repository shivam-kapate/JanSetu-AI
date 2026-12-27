import uuid
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.agents.action import handle_citizen_confirm, handle_citizen_dispute
from app.agents.intake import run_intake_agent
from app.auth import get_current_user
from app.database import get_db
from app.models import AuditLog, Grievance, IntakeDraft, Notification, User
from app.orchestrator import submit_grievance_pipeline
from app.schemas import (
    DisputeRequest,
    GrievanceCreateRequest,
    GrievanceOut,
    IntakeDraftOut,
    NotificationOut,
    serialize_grievance,
)


router = APIRouter(prefix="/api", tags=["citizen"])


@router.post("/intake/draft", response_model=IntakeDraftOut)
def create_intake_draft(
    text: Optional[str] = Form(default=None),
    audio: Optional[UploadFile] = File(default=None),
    language: str = Form(default="en"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> IntakeDraftOut:
    if language not in ("mr", "hi", "en"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="language must be one of: mr, hi, en",
        )

    audio_bytes: bytes | None = None
    audio_filename: str | None = None
    if audio is not None:
        audio_bytes = audio.file.read()
        audio_filename = audio.filename or "audio.wav"

    clean_text = (text or "").strip()
    if not clean_text and not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either text or an audio file",
        )

    intake = run_intake_agent(
        db,
        text=clean_text or None,
        audio_bytes=audio_bytes,
        audio_filename=audio_filename,
        language=language,
    )

    draft = IntakeDraft(
        draft_id=f"DRF-{uuid.uuid4().hex[:10].upper()}",
        citizen_id=current_user.id,
        language=language,
        source_type="audio" if audio_bytes else "text",
        original_text=intake.original_text,
        english_summary=intake.english_summary,
        category_id=intake.category_id,
        category_name=intake.category_name,
        subcategory=intake.subcategory,
        taluka=intake.taluka,
        locality=intake.locality,
        urgency=intake.urgency,
        sentiment=intake.sentiment,
        affected_population=intake.affected_population,
        missing_details=intake.missing_details,
        confidence=intake.confidence,
        ai_failed=intake.ai_failed,
        ai_reasoning=intake.reasoning,
        model_used=intake.model_used,
    )
    db.add(draft)
    db.commit()
    db.refresh(draft)

    return IntakeDraftOut(
        draft_id=draft.draft_id,
        original_text=draft.original_text,
        english_summary=draft.english_summary,
        category_id=draft.category_id,
        category_name=draft.category_name,
        subcategory=draft.subcategory,
        taluka=draft.taluka,
        locality=draft.locality,
        urgency=draft.urgency,
        sentiment=draft.sentiment,
        affected_population=draft.affected_population,
        missing_details=list(draft.missing_details or []),
        confidence=draft.confidence,
    )


@router.post("/grievances", response_model=GrievanceOut, status_code=status.HTTP_201_CREATED)
def submit_grievance(
    payload: GrievanceCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> GrievanceOut:
    draft = db.query(IntakeDraft).filter(IntakeDraft.draft_id == payload.draft_id).first()
    if draft is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Draft not found")
    if draft.citizen_id != current_user.id and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You cannot submit another user's draft",
        )
    if draft.confirmed:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Draft has already been submitted as a grievance",
        )

    grievance = submit_grievance_pipeline(
        db,
        draft=draft,
        citizen=current_user,
        edits=payload.edits,
    )
    return serialize_grievance(grievance)


@router.get("/grievances/my", response_model=list[GrievanceOut])
def my_grievances(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[GrievanceOut]:
    rows = (
        db.query(Grievance)
        .filter(Grievance.citizen_id == current_user.id)
        .order_by(Grievance.created_at.desc())
        .all()
    )
    return [serialize_grievance(g) for g in rows]


@router.post("/grievances/{grievance_id}/confirm-resolution", response_model=GrievanceOut)
def confirm_resolution(
    grievance_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> GrievanceOut:
    grievance = db.query(Grievance).filter(Grievance.id == grievance_id).first()
    if grievance is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Grievance not found")
    if grievance.citizen_id != current_user.id and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the complainant can confirm resolution",
        )
    if grievance.status != "RESOLVED":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot confirm resolution while status is {grievance.status}",
        )

    handle_citizen_confirm(db, grievance, current_user)
    db.add(
        AuditLog(
            id=f"AUD-{uuid.uuid4().hex[:12].upper()}",
            grievance_id=grievance.id,
            actor_type="CITIZEN",
            actor_id=current_user.id,
            action="RESOLUTION_CONFIRMED",
            reasoning="Citizen confirmed grievance resolution.",
        )
    )
    db.commit()
    db.refresh(grievance)
    return serialize_grievance(grievance)


@router.post("/grievances/{grievance_id}/dispute", response_model=GrievanceOut)
def dispute_resolution(
    grievance_id: str,
    payload: DisputeRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> GrievanceOut:
    grievance = db.query(Grievance).filter(Grievance.id == grievance_id).first()
    if grievance is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Grievance not found")
    if grievance.citizen_id != current_user.id and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the complainant can dispute resolution",
        )
    if grievance.status not in ("RESOLVED", "CLOSED"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot dispute while status is {grievance.status}",
        )

    handle_citizen_dispute(db, grievance, current_user, payload.reason)
    db.add(
        AuditLog(
            id=f"AUD-{uuid.uuid4().hex[:12].upper()}",
            grievance_id=grievance.id,
            actor_type="CITIZEN",
            actor_id=current_user.id,
            action="RESOLUTION_DISPUTED_REOPENED",
            reasoning=f"Citizen disputed resolution and reopened grievance: {payload.reason}",
        )
    )
    db.commit()
    db.refresh(grievance)
    return serialize_grievance(grievance)


@router.get("/notifications", response_model=list[NotificationOut])
def list_notifications(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[NotificationOut]:
    q = db.query(Notification)
    if current_user.role == "citizen":
        q = q.filter(Notification.user_id == current_user.id)
    elif current_user.role == "officer":
        q = q.filter(
            or_(
                Notification.user_id == current_user.id,
                Notification.department_id == current_user.department_id,
            )
        )
    rows = q.order_by(Notification.created_at.desc()).limit(100).all()
    return [NotificationOut.model_validate(n) for n in rows]


@router.patch("/notifications/{notification_id}/read", response_model=NotificationOut)
def mark_notification_read(
    notification_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> NotificationOut:
    ntf = db.query(Notification).filter(Notification.id == notification_id).first()
    if ntf is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Notification not found")

    if current_user.role == "citizen" and ntf.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authorized")
    if (
        current_user.role == "officer"
        and ntf.user_id != current_user.id
        and ntf.department_id != current_user.department_id
    ):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authorized")

    ntf.is_read = True
    db.commit()
    db.refresh(ntf)
    return NotificationOut.model_validate(ntf)
