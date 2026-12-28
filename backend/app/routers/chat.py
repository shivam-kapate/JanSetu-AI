from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.agents.chatbot import run_civic_chatbot
from app.auth import get_optional_user
from app.database import get_db
from app.models import ChatMessage, User
from app.schemas import ChatMessageOut, ChatRequest, ChatResponse


router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
def chat_endpoint(
    payload: ChatRequest,
    current_user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> ChatResponse:
    return run_civic_chatbot(
        db,
        message=payload.message.strip(),
        session_id=payload.session_id,
        language=payload.language,
        current_user=current_user,
    )


@router.get("/history/{session_id}", response_model=list[ChatMessageOut])
def get_chat_history(
    session_id: str,
    current_user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> list[ChatMessageOut]:
    rows = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
        .limit(100)
        .all()
    )
    if not rows:
        return []

    owner_ids = {r.user_id for r in rows if r.user_id is not None}
    if owner_ids:
        if current_user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required to view this chat session",
            )
        if current_user.role != "admin" and current_user.id not in owner_ids:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to access another user's chat session",
            )

    return [ChatMessageOut.model_validate(r) for r in rows]
