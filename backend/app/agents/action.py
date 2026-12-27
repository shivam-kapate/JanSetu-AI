import uuid
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models import Grievance, Notification, User
from app.schemas import ActionAgentOutput, PolicyAgentOutput, RagAgentOutput
from app.services.webhook import create_and_dispatch_work_order


def _append_status(grievance: Grievance, status: str, actor: str, note: str) -> None:
    history = list(grievance.status_history or [])
    history.append(
        {
            "status": status,
            "actor": actor,
            "note": note,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )
    grievance.status_history = history


def run_action_agent(
    db: Session,
    *,
    grievance: Grievance,
    policy: PolicyAgentOutput,
    rag: RagAgentOutput,
) -> ActionAgentOutput:
    """
    Agent 6: Action — assign, update status, dispatch work order with idempotency & retries, notify.
    Safety Invariant 1: AI never closes or resolves a case flagged sensitive or identity_hiding.
    Safety Invariant 6: Never claim a physical problem was fixed; citizen can confirm or dispute.
    """
    notification_ids: list[str] = []
    work_order_id: str | None = None
    webhook_dispatched = False
    resolution_text: str | None = None

    grievance.department_id = policy.department_id
    grievance.department_name = policy.department_name
    grievance.assignee = policy.assignee

    _append_status(
        grievance,
        "SUBMITTED",
        "AI_SYSTEM",
        "Grievance recorded and evaluated by JanSetu AI pipeline.",
    )

    if policy.policy_decision == "AUTO_ELIGIBLE" and not policy.sensitive and not policy.identity_hiding:
        wo = create_and_dispatch_work_order(
            db,
            grievance,
            notes=f"Auto-dispatched work order for {grievance.category_name} in {grievance.taluka or 'district'}.",
            idempotency_key=f"WO-{grievance.id}-INIT",
        )
        work_order_id = wo.id
        webhook_dispatched = wo.status == "DISPATCHED"

        precedent_ids = ", ".join(item.case_id for item in rag.evidence[:3]) or "standard SOP"
        resolution_text = (
            f"Routed to {policy.department_name} (Work Order {wo.id} status: {wo.status}). "
            f"Advisory resolution issued based on similar historical cases ({precedent_ids}). "
            f"Physical field remediation is not yet confirmed fixed; please confirm or dispute."
        )
        grievance.status = "RESOLVED"
        grievance.resolution_text = resolution_text
        _append_status(
            grievance,
            "RESOLVED",
            "AI_SYSTEM",
            f"Auto-resolved with work order {wo.id}; awaiting citizen confirmation.",
        )

        ntf = Notification(
            id=f"NTF-{uuid.uuid4().hex[:10].upper()}",
            user_id=grievance.citizen_id,
            grievance_id=grievance.id,
            title=f"Grievance {grievance.id}: Action & Resolution Advisory",
            message=(
                f"Your complaint was routed to {policy.department_name} (Work Order {wo.id}). "
                "Please confirm if resolved or dispute to reopen."
            ),
            notification_type="RESOLUTION_PROPOSED",
        )
        db.add(ntf)
        notification_ids.append(ntf.id)
        reasoning = (
            f"Policy AUTO_ELIGIBLE: assigned to {policy.department_name}, dispatched work order {wo.id} "
            f"(webhook_dispatched={webhook_dispatched}), status set to RESOLVED pending citizen confirmation."
        )
    else:
        grievance.status = "HUMAN_REVIEW"
        _append_status(
            grievance,
            "HUMAN_REVIEW",
            "AI_SYSTEM",
            f"Routed to human review: {policy.policy_reason}",
        )

        ntf_citizen = Notification(
            id=f"NTF-{uuid.uuid4().hex[:10].upper()}",
            user_id=grievance.citizen_id,
            grievance_id=grievance.id,
            title=f"Grievance {grievance.id} Under Human Review",
            message=f"Your grievance has been assigned to {policy.department_name} for officer review.",
            notification_type="HUMAN_REVIEW_ROUTED",
        )
        ntf_officer = Notification(
            id=f"NTF-{uuid.uuid4().hex[:10].upper()}",
            department_id=policy.department_id,
            grievance_id=grievance.id,
            title=f"Human Review Required: {grievance.id}",
            message=f"{grievance.category_name} grievance requires officer review ({policy.policy_reason}).",
            notification_type="OFFICER_REVIEW_REQUIRED",
        )
        db.add(ntf_citizen)
        db.add(ntf_officer)
        notification_ids.extend([ntf_citizen.id, ntf_officer.id])
        reasoning = (
            f"Policy HUMAN_REVIEW: assigned to {policy.department_name}, status set to HUMAN_REVIEW, "
            "citizen and department officers notified."
        )

    db.flush()
    return ActionAgentOutput(
        status=grievance.status,  # type: ignore[arg-type]
        department_id=grievance.department_id,
        department_name=grievance.department_name,
        assignee=grievance.assignee or "",
        work_order_id=work_order_id,
        webhook_dispatched=webhook_dispatched,
        resolution_text=resolution_text,
        notification_ids=notification_ids,
        reasoning=reasoning,
        model_used="action-orchestrator-v1",
    )


def handle_citizen_confirm(db: Session, grievance: Grievance, citizen: User) -> Grievance:
    grievance.status = "CLOSED"
    grievance.citizen_confirmed = True
    _append_status(
        grievance,
        "CLOSED",
        f"CITIZEN:{citizen.id}",
        "Citizen confirmed resolution.",
    )
    db.add(
        Notification(
            id=f"NTF-{uuid.uuid4().hex[:10].upper()}",
            department_id=grievance.department_id,
            grievance_id=grievance.id,
            title=f"Resolution Confirmed: {grievance.id}",
            message=f"Citizen confirmed resolution for {grievance.id}.",
            notification_type="RESOLUTION_CONFIRMED",
        )
    )
    db.flush()
    return grievance


def handle_citizen_dispute(
    db: Session, grievance: Grievance, citizen: User, reason: str
) -> Grievance:
    grievance.status = "REOPENED"
    grievance.citizen_confirmed = False
    grievance.dispute_reason = reason
    grievance.policy_decision = "HUMAN_REVIEW"
    _append_status(
        grievance,
        "REOPENED",
        f"CITIZEN:{citizen.id}",
        f"Citizen disputed resolution: {reason}",
    )
    db.add(
        Notification(
            id=f"NTF-{uuid.uuid4().hex[:10].upper()}",
            department_id=grievance.department_id,
            grievance_id=grievance.id,
            title=f"Grievance Reopened (Disputed): {grievance.id}",
            message=f"Citizen disputed resolution: {reason}",
            notification_type="RESOLUTION_DISPUTED",
        )
    )
    db.flush()
    return grievance
