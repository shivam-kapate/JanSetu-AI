import math
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models import Category, Grievance, GrievanceHistory, Notification, SLAAlert
from app.schemas import PredictiveAgentOutput, SlaRiskLevel


PRIORITY_BASE = {
    "CRITICAL": 85.0,
    "HIGH": 70.0,
    "MEDIUM": 45.0,
    "LOW": 25.0,
}

URGENCY_DELTA = {
    "CRITICAL": 12.0,
    "HIGH": 6.0,
    "MEDIUM": 0.0,
    "LOW": -6.0,
}


def compute_sla_risk_level(
    *,
    created_at: datetime,
    sla_due_at: datetime,
    sla_days: int,
    historical_resolution_rate: float,
    recurrence_count: int,
    now: datetime | None = None,
) -> SlaRiskLevel:
    current = now or datetime.now(timezone.utc)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    if sla_due_at.tzinfo is None:
        sla_due_at = sla_due_at.replace(tzinfo=timezone.utc)

    if current >= sla_due_at:
        return "BREACHED"

    total_seconds = max(1.0, (sla_due_at - created_at).total_seconds())
    elapsed_ratio = max(0.0, (current - created_at).total_seconds() / total_seconds)

    if (
        elapsed_ratio >= 0.80
        or (sla_days <= 1 and historical_resolution_rate < 0.70)
        or (elapsed_ratio >= 0.50 and historical_resolution_rate < 0.60)
    ):
        return "HIGH"
    if (
        elapsed_ratio >= 0.40
        or historical_resolution_rate < 0.75
        or recurrence_count >= 5
    ):
        return "MEDIUM"
    return "LOW"


def run_predictive_agent(
    db: Session,
    *,
    category_id: str,
    taluka: str | None,
    urgency: str,
    affected_population: int,
    sensitive: bool,
    sla_days: int,
    created_at: datetime | None = None,
) -> PredictiveAgentOutput:
    """Agent 5: Predictive — priority score, SLA due date, SLA risk from history/elapsed time, recurrence."""
    now = created_at or datetime.now(timezone.utc)
    cat = db.query(Category).filter(Category.category_id == category_id).first()
    default_prio = cat.default_priority if cat else "MEDIUM"

    # Historical resolution rate for this category (and taluka if enough history exists)
    hist_q = db.query(GrievanceHistory).filter(GrievanceHistory.category_id == category_id)
    if taluka:
        taluka_hist = hist_q.filter(
            func.lower(GrievanceHistory.broad_location_taluka) == taluka.strip().lower()
        ).all()
        hist_rows = taluka_hist if len(taluka_hist) >= 3 else hist_q.all()
    else:
        hist_rows = hist_q.all()

    if hist_rows:
        resolved_count = sum(
            1 for r in hist_rows if r.status in ("Resolved", "Closed")
        )
        resolution_rate = resolved_count / len(hist_rows)
    else:
        resolution_rate = 0.75

    # Recurrence count: recent live grievances (30 days) + matching category/taluka history
    cutoff_30d = now - timedelta(days=30)
    live_rec_q = db.query(Grievance).filter(
        Grievance.category_id == category_id,
        Grievance.created_at >= cutoff_30d,
    )
    if taluka:
        live_rec_q = live_rec_q.filter(
            func.lower(Grievance.taluka) == taluka.strip().lower()
        )
    live_recurrence = live_rec_q.count()
    recurrence_count = live_recurrence + len(hist_rows)

    base = PRIORITY_BASE.get(default_prio, 45.0)
    urg_delta = URGENCY_DELTA.get(urgency, 0.0)
    pop_boost = min(15.0, math.log1p(max(1, affected_population)) * 3.0)
    sens_boost = 10.0 if sensitive else 0.0
    rec_boost = min(8.0, live_recurrence * 2.0)

    priority_score = round(max(0.0, min(100.0, base + urg_delta + pop_boost + sens_boost + rec_boost)), 2)
    sla_due_at = now + timedelta(days=max(1, int(sla_days)))
    sla_risk = compute_sla_risk_level(
        created_at=now,
        sla_due_at=sla_due_at,
        sla_days=sla_days,
        historical_resolution_rate=resolution_rate,
        recurrence_count=live_recurrence,
        now=now,
    )

    reasoning = (
        f"Priority {priority_score:.1f}/100 (base={default_prio}, urgency={urgency}, "
        f"affected={affected_population}, sensitive={sensitive}); "
        f"SLA {sla_days}d due {sla_due_at.isoformat()}; "
        f"hist_resolution_rate={resolution_rate:.2f} across {len(hist_rows)} cases -> risk={sla_risk}."
    )

    return PredictiveAgentOutput(
        priority_score=priority_score,
        sla_due_at=sla_due_at,
        sla_risk_level=sla_risk,
        recurrence_count=recurrence_count,
        historical_resolution_rate=round(resolution_rate, 4),
        reasoning=reasoning,
        model_used="predictive-heuristic-v1",
    )


def run_scheduled_sla_check(db: Session, now: datetime | None = None) -> dict[str, int]:
    """Scan open grievances, refresh SLA risk levels, and emit alerts/notifications for HIGH/BREACHED."""
    current = now or datetime.now(timezone.utc)
    open_statuses = ("SUBMITTED", "HUMAN_REVIEW", "ASSIGNED", "IN_PROGRESS", "REOPENED")
    grievances = db.query(Grievance).filter(Grievance.status.in_(open_statuses)).all()

    checked = 0
    escalated = 0
    alerts_created = 0

    for g in grievances:
        if g.sla_due_at is None:
            continue
        checked += 1
        cat = db.query(Category).filter(Category.category_id == g.category_id).first()
        sla_days = cat.sla_days if cat else 5

        hist_rows = (
            db.query(GrievanceHistory)
            .filter(GrievanceHistory.category_id == g.category_id)
            .all()
        )
        res_rate = (
            sum(1 for r in hist_rows if r.status in ("Resolved", "Closed")) / len(hist_rows)
            if hist_rows
            else 0.75
        )

        new_risk = compute_sla_risk_level(
            created_at=g.created_at,
            sla_due_at=g.sla_due_at,
            sla_days=sla_days,
            historical_resolution_rate=res_rate,
            recurrence_count=g.recurrence_count,
            now=current,
        )
        if new_risk != g.sla_risk_level:
            g.sla_risk_level = new_risk
            escalated += 1

        if new_risk in ("HIGH", "BREACHED"):
            existing = (
                db.query(SLAAlert)
                .filter(
                    SLAAlert.grievance_id == g.id,
                    SLAAlert.risk_level == new_risk,
                    SLAAlert.acknowledged.is_(False),
                )
                .first()
            )
            if existing is None:
                msg = (
                    f"SLA {new_risk} alert for {g.id} ({g.category_name}, "
                    f"due {g.sla_due_at.isoformat()})"
                )
                db.add(
                    SLAAlert(
                        id=f"SLA-{uuid.uuid4().hex[:10].upper()}",
                        grievance_id=g.id,
                        department_id=g.department_id,
                        risk_level=new_risk,
                        message=msg,
                    )
                )
                db.add(
                    Notification(
                        id=f"NTF-{uuid.uuid4().hex[:10].upper()}",
                        department_id=g.department_id,
                        grievance_id=g.id,
                        title=f"SLA {new_risk} Alert: {g.id}",
                        message=msg,
                        notification_type="SLA_ALERT",
                    )
                )
                alerts_created += 1

    db.commit()
    return {
        "checked": checked,
        "risk_updated": escalated,
        "alerts_created": alerts_created,
    }
