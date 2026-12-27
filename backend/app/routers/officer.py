import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.auth import require_roles
from app.database import get_db
from app.models import (
    AuditLog,
    Department,
    Grievance,
    IncidentGroup,
    Notification,
    SLAAlert,
    User,
)
from app.schemas import (
    AssignRequest,
    AuditLogOut,
    GrievanceOut,
    IncidentGroupOut,
    SlaAlertOut,
    StatusUpdateRequest,
    WorkOrderCreateRequest,
    WorkOrderOut,
    serialize_grievance,
)
from app.services.webhook import create_and_dispatch_work_order


router = APIRouter(prefix="/api", tags=["officer"])


def _assert_dept_access(user: User, department_id: str) -> None:
    if user.role == "officer" and user.department_id != department_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Officers can only access grievances in their own department",
        )


@router.get("/officer/queue", response_model=list[GrievanceOut])
def officer_queue(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    sensitive: Optional[bool] = Query(default=None),
    taluka: Optional[str] = Query(default=None),
    department_id: Optional[str] = Query(default=None),
    current_user: User = Depends(require_roles("officer", "admin")),
    db: Session = Depends(get_db),
) -> list[GrievanceOut]:
    q = db.query(Grievance)

    if current_user.role == "officer":
        if department_id and department_id != current_user.department_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Officers cannot query another department's queue",
            )
        q = q.filter(Grievance.department_id == current_user.department_id)
    elif department_id:
        q = q.filter(Grievance.department_id == department_id)

    if status_filter:
        q = q.filter(Grievance.status == status_filter)
    if sensitive is not None:
        q = q.filter(Grievance.sensitive.is_(sensitive))
    if taluka:
        q = q.filter(func.lower(Grievance.taluka) == taluka.strip().lower())

    rows = q.order_by(Grievance.priority_score.desc(), Grievance.created_at.desc()).all()
    return [serialize_grievance(g) for g in rows]


@router.patch("/grievances/{grievance_id}/assign", response_model=GrievanceOut)
def assign_grievance(
    grievance_id: str,
    payload: AssignRequest,
    current_user: User = Depends(require_roles("officer", "admin")),
    db: Session = Depends(get_db),
) -> GrievanceOut:
    grievance = db.query(Grievance).filter(Grievance.id == grievance_id).first()
    if grievance is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Grievance not found")
    _assert_dept_access(current_user, grievance.department_id)

    dept = db.query(Department).filter(Department.department_id == payload.department_id).first()
    if dept is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Department not found")

    grievance.department_id = dept.department_id
    grievance.department_name = dept.department_name
    grievance.assignee = payload.assignee.strip()
    if grievance.status in ("SUBMITTED", "HUMAN_REVIEW", "REOPENED"):
        grievance.status = "ASSIGNED"

    hist = list(grievance.status_history or [])
    hist.append(
        {
            "status": grievance.status,
            "actor": f"{current_user.role.upper()}:{current_user.id}",
            "note": f"Assigned to {dept.department_name} / {grievance.assignee}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )
    grievance.status_history = hist

    db.add(
        AuditLog(
            id=f"AUD-{uuid.uuid4().hex[:12].upper()}",
            grievance_id=grievance.id,
            actor_type=current_user.role.upper(),
            actor_id=current_user.id,
            action="GRIEVANCE_ASSIGNED",
            reasoning=f"Assigned to department {dept.department_id} ({grievance.assignee})",
        )
    )
    db.add(
        Notification(
            id=f"NTF-{uuid.uuid4().hex[:10].upper()}",
            user_id=grievance.citizen_id,
            grievance_id=grievance.id,
            title=f"Grievance {grievance.id} Assigned",
            message=f"Assigned to {dept.department_name} ({grievance.assignee}).",
            notification_type="ASSIGNED",
        )
    )
    db.commit()
    db.refresh(grievance)
    return serialize_grievance(grievance)


@router.patch("/grievances/{grievance_id}/status", response_model=GrievanceOut)
def update_grievance_status(
    grievance_id: str,
    payload: StatusUpdateRequest,
    current_user: User = Depends(require_roles("officer", "admin")),
    db: Session = Depends(get_db),
) -> GrievanceOut:
    grievance = db.query(Grievance).filter(Grievance.id == grievance_id).first()
    if grievance is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Grievance not found")
    _assert_dept_access(current_user, grievance.department_id)

    grievance.status = payload.status
    if payload.resolution_text is not None:
        grievance.resolution_text = payload.resolution_text

    hist = list(grievance.status_history or [])
    hist.append(
        {
            "status": payload.status,
            "actor": f"{current_user.role.upper()}:{current_user.id}",
            "note": payload.resolution_text or f"Status updated to {payload.status}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )
    grievance.status_history = hist

    db.add(
        AuditLog(
            id=f"AUD-{uuid.uuid4().hex[:12].upper()}",
            grievance_id=grievance.id,
            actor_type=current_user.role.upper(),
            actor_id=current_user.id,
            action="STATUS_UPDATED",
            reasoning=f"Status updated to {payload.status}",
            details={"resolution_text": payload.resolution_text},
        )
    )
    db.add(
        Notification(
            id=f"NTF-{uuid.uuid4().hex[:10].upper()}",
            user_id=grievance.citizen_id,
            grievance_id=grievance.id,
            title=f"Grievance {grievance.id} Status: {payload.status}",
            message=payload.resolution_text or f"Your grievance status is now {payload.status}.",
            notification_type="STATUS_UPDATED",
        )
    )
    db.commit()
    db.refresh(grievance)
    return serialize_grievance(grievance)


@router.get("/incidents/duplicates", response_model=list[IncidentGroupOut])
def list_duplicate_incidents(
    current_user: User = Depends(require_roles("officer", "admin")),
    db: Session = Depends(get_db),
) -> list[IncidentGroupOut]:
    groups = db.query(IncidentGroup).order_by(IncidentGroup.created_at.desc()).all()
    results: list[IncidentGroupOut] = []
    for grp in groups:
        gq = db.query(Grievance).filter(Grievance.incident_group_id == grp.group_id)
        if current_user.role == "officer":
            gq = gq.filter(Grievance.department_id == current_user.department_id)
        grievances = gq.order_by(Grievance.created_at.asc()).all()
        if current_user.role == "officer" and not grievances:
            continue
        results.append(
            IncidentGroupOut(
                group_id=grp.group_id,
                title=grp.title,
                category_id=grp.category_id,
                taluka=grp.taluka,
                locality=grp.locality,
                status=grp.status,
                similarity_score=grp.similarity_score,
                primary_grievance_id=grp.primary_grievance_id,
                confirmed_by=grp.confirmed_by,
                confirmed_at=grp.confirmed_at,
                created_at=grp.created_at,
                grievances=[serialize_grievance(g) for g in grievances],
            )
        )
    return results


@router.post("/incidents/{group_id}/confirm", response_model=IncidentGroupOut)
def confirm_duplicate_incident(
    group_id: str,
    current_user: User = Depends(require_roles("officer", "admin")),
    db: Session = Depends(get_db),
) -> IncidentGroupOut:
    grp = db.query(IncidentGroup).filter(IncidentGroup.group_id == group_id).first()
    if grp is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident group not found")

    grievances = (
        db.query(Grievance)
        .filter(Grievance.incident_group_id == grp.group_id)
        .order_by(Grievance.created_at.asc())
        .all()
    )
    if current_user.role == "officer" and not any(
        g.department_id == current_user.department_id for g in grievances
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Officers can only confirm incident groups for their own department",
        )

    grp.status = "CONFIRMED"
    grp.confirmed_by = current_user.id
    grp.confirmed_at = datetime.now(timezone.utc)

    for g in grievances:
        db.add(
            AuditLog(
                id=f"AUD-{uuid.uuid4().hex[:12].upper()}",
                grievance_id=g.id,
                actor_type=current_user.role.upper(),
                actor_id=current_user.id,
                action="INCIDENT_GROUP_CONFIRMED",
                reasoning=f"Confirmed duplicate incident group {grp.group_id}; grievance retained its own ID {g.id}.",
            )
        )

    db.commit()
    db.refresh(grp)

    visible_grievances = (
        [g for g in grievances if g.department_id == current_user.department_id]
        if current_user.role == "officer"
        else grievances
    )
    return IncidentGroupOut(
        group_id=grp.group_id,
        title=grp.title,
        category_id=grp.category_id,
        taluka=grp.taluka,
        locality=grp.locality,
        status=grp.status,
        similarity_score=grp.similarity_score,
        primary_grievance_id=grp.primary_grievance_id,
        confirmed_by=grp.confirmed_by,
        confirmed_at=grp.confirmed_at,
        created_at=grp.created_at,
        grievances=[serialize_grievance(g) for g in visible_grievances],
    )


@router.get("/alerts/sla", response_model=list[SlaAlertOut])
def list_sla_alerts(
    current_user: User = Depends(require_roles("officer", "admin")),
    db: Session = Depends(get_db),
) -> list[SlaAlertOut]:
    q = db.query(SLAAlert)
    if current_user.role == "officer":
        q = q.filter(SLAAlert.department_id == current_user.department_id)
    rows = q.order_by(SLAAlert.created_at.desc()).all()
    return [SlaAlertOut.model_validate(a) for a in rows]


@router.get("/audit-logs", response_model=list[AuditLogOut])
def list_audit_logs(
    grievance_id: Optional[str] = Query(default=None),
    current_user: User = Depends(require_roles("officer", "admin")),
    db: Session = Depends(get_db),
) -> list[AuditLogOut]:
    if current_user.role == "officer":
        if grievance_id:
            g = db.query(Grievance).filter(Grievance.id == grievance_id).first()
            if g is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Grievance not found")
            _assert_dept_access(current_user, g.department_id)
            rows = (
                db.query(AuditLog)
                .filter(AuditLog.grievance_id == grievance_id)
                .order_by(AuditLog.created_at.desc())
                .all()
            )
        else:
            rows = (
                db.query(AuditLog)
                .join(Grievance, AuditLog.grievance_id == Grievance.id)
                .filter(Grievance.department_id == current_user.department_id)
                .order_by(AuditLog.created_at.desc())
                .limit(200)
                .all()
            )
    else:
        q = db.query(AuditLog)
        if grievance_id:
            q = q.filter(AuditLog.grievance_id == grievance_id)
        rows = q.order_by(AuditLog.created_at.desc()).limit(200).all()

    return [AuditLogOut.model_validate(r) for r in rows]


@router.post("/work-orders", response_model=WorkOrderOut, status_code=status.HTTP_201_CREATED)
def create_work_order(
    payload: WorkOrderCreateRequest,
    current_user: User = Depends(require_roles("officer", "admin")),
    db: Session = Depends(get_db),
) -> WorkOrderOut:
    grievance = db.query(Grievance).filter(Grievance.id == payload.grievance_id).first()
    if grievance is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Grievance not found")
    _assert_dept_access(current_user, grievance.department_id)

    wo = create_and_dispatch_work_order(db, grievance, notes=payload.notes)
    db.add(
        AuditLog(
            id=f"AUD-{uuid.uuid4().hex[:12].upper()}",
            grievance_id=grievance.id,
            actor_type=current_user.role.upper(),
            actor_id=current_user.id,
            action="WORK_ORDER_DISPATCHED",
            reasoning=f"Work order {wo.id} status={wo.status} attempts={wo.attempts}",
            details={"work_order_id": wo.id, "idempotency_key": wo.idempotency_key},
        )
    )
    db.commit()
    db.refresh(wo)
    return WorkOrderOut.model_validate(wo)
