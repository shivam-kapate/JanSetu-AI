import uuid
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.agents.predictive import run_scheduled_sla_check
from app.config import get_settings
from app.database import get_db
from app.models import WebhookDelivery


router = APIRouter(tags=["internal"])


def _verify_shared_secret(secret_header: str | None) -> None:
    settings = get_settings()
    if not secret_header or secret_header != settings.WEBHOOK_SECRET:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing shared secret",
        )


@router.post("/api/mock-webhooks/receive")
async def receive_mock_webhook(
    request: Request,
    x_webhook_secret: str | None = Header(default=None),
    x_idempotency_key: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    _verify_shared_secret(x_webhook_secret)
    if not x_idempotency_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="X-Idempotency-Key header is required",
        )

    existing = (
        db.query(WebhookDelivery)
        .filter(WebhookDelivery.idempotency_key == x_idempotency_key)
        .first()
    )
    if existing is not None:
        return {
            "status": "duplicate_ignored",
            "idempotency_key": x_idempotency_key,
            "delivery_id": existing.id,
        }

    payload = await request.json()
    delivery = WebhookDelivery(
        id=f"WH-{uuid.uuid4().hex[:12].upper()}",
        idempotency_key=x_idempotency_key,
        mock_webhook_id=payload.get("mock_webhook_id"),
        payload=payload,
    )
    db.add(delivery)
    db.commit()
    return {
        "status": "received",
        "idempotency_key": x_idempotency_key,
        "delivery_id": delivery.id,
    }


@router.post("/api/internal/sla/check")
def internal_sla_check(
    x_internal_secret: str | None = Header(default=None),
    x_webhook_secret: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    _verify_shared_secret(x_internal_secret or x_webhook_secret)
    summary = run_scheduled_sla_check(db)
    return {"status": "ok", **summary}


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> JSONResponse:
    settings = get_settings()
    try:
        db.execute(text("SELECT 1"))
        pgvector_ready = False
        if db.bind is not None and db.bind.dialect.name == "postgresql":
            row = db.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            ).fetchone()
            pgvector_ready = row is not None
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": "ok",
                "database": "connected",
                "pgvector": pgvector_ready,
                "gemini_model": settings.GEMINI_MODEL,
                "embedding_model": settings.EMBEDDING_MODEL,
            },
        )
    except Exception as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "degraded",
                "database": "disconnected",
                "pgvector": False,
                "gemini_model": settings.GEMINI_MODEL,
                "embedding_model": settings.EMBEDDING_MODEL,
                "detail": str(exc)[:200],
            },
        )
