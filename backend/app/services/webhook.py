import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

import httpx
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Department, Grievance, WorkOrder


# Overridable in tests so httpx can target FastAPI TestClient/ASGITransport in-process.
_http_post_override: Callable[..., Any] | None = None


def set_http_post_override(fn: Callable[..., Any] | None) -> None:
    global _http_post_override
    _http_post_override = fn


def _post_webhook(url: str, headers: dict[str, str], json_body: dict[str, Any]) -> Any:
    if _http_post_override is not None:
        return _http_post_override(url, headers=headers, json=json_body)
    return httpx.post(url, headers=headers, json=json_body, timeout=5.0)


def create_and_dispatch_work_order(
    db: Session,
    grievance: Grievance,
    notes: str | None = None,
    idempotency_key: str | None = None,
) -> WorkOrder:
    """Create a WorkOrder and dispatch it to /api/mock-webhooks/receive with idempotency key and 3 retries."""
    settings = get_settings()
    dept = db.query(Department).filter(Department.department_id == grievance.department_id).first()
    mock_webhook_id = dept.mock_webhook_id if dept else f"MOCK-WEBHOOK-{grievance.department_id}"
    idem_key = idempotency_key or f"WO-{grievance.id}-{uuid.uuid4().hex[:10]}"

    existing = db.query(WorkOrder).filter(WorkOrder.idempotency_key == idem_key).first()
    if existing is not None:
        return existing

    work_order = WorkOrder(
        id=f"WO-{uuid.uuid4().hex[:12].upper()}",
        grievance_id=grievance.id,
        department_id=grievance.department_id,
        mock_webhook_id=mock_webhook_id,
        idempotency_key=idem_key,
        notes=notes,
        status="PENDING",
        attempts=0,
    )
    db.add(work_order)
    db.flush()

    url = f"{settings.WEBHOOK_BASE_URL.rstrip('/')}/api/mock-webhooks/receive"
    headers = {
        "X-Webhook-Secret": settings.WEBHOOK_SECRET,
        "X-Idempotency-Key": idem_key,
    }
    payload = {
        "work_order_id": work_order.id,
        "grievance_id": grievance.id,
        "department_id": grievance.department_id,
        "mock_webhook_id": mock_webhook_id,
        "category_id": grievance.category_id,
        "taluka": grievance.taluka,
        "locality": grievance.locality,
        "urgency": grievance.urgency,
        "priority_score": grievance.priority_score,
        "notes": notes,
    }

    last_error = None
    for attempt in range(1, 4):
        work_order.attempts = attempt
        try:
            resp = _post_webhook(url, headers=headers, json_body=payload)
            if 200 <= resp.status_code < 300:
                work_order.status = "DISPATCHED"
                work_order.dispatched_at = datetime.now(timezone.utc)
                work_order.response_payload = resp.json()
                work_order.last_error = None
                db.flush()
                return work_order
            last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as exc:
            last_error = str(exc)

        if attempt < 3:
            time.sleep(0.2 * attempt)

    work_order.status = "FAILED"
    work_order.last_error = last_error
    db.flush()
    return work_order
