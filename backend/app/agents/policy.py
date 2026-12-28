from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Category, Department
from app.schemas import PolicyAgentOutput, SafetyScreenOutput
from app.services.safety import screen_safety


def run_policy_agent(
    db: Session,
    *,
    category_id: str,
    raw_text: str,
    confidence: float,
    any_ai_failed: bool = False,
    safety_override: SafetyScreenOutput | None = None,
) -> tuple[PolicyAgentOutput, SafetyScreenOutput]:
    """
    Agent 2: Policy — authoritative flags, SLA, department & assignee from DB + separate safety screen.
    Enforces Safety Invariants 1-5: DB policy + safety screen ALWAYS override LLM suggestions.
    """
    settings = get_settings()
    cat = db.query(Category).filter(Category.category_id == category_id).first()
    if cat is None:
        cat = db.query(Category).filter(Category.category_id == "C028").first()
    if cat is None:
        raise RuntimeError("Categories table is empty; run seed script first.")

    dept = db.query(Department).filter(Department.department_id == cat.responsible_department_id).first()
    dept_name = dept.department_name if dept else cat.responsible_department

    safety = safety_override if safety_override is not None else screen_safety(raw_text)

    effective_sensitive = bool(cat.sensitive) or bool(safety.suspected_sensitive)
    effective_identity_hiding = bool(cat.identity_hiding) or effective_sensitive
    safety_clear = (not safety.suspected_sensitive) and (not safety.ai_failed)
    upstream_ok = (not any_ai_failed) and (not safety.ai_failed)

    reasons: list[str] = []
    if cat.sensitive:
        reasons.append(f"Category {cat.category_id} is marked sensitive in database")
    if cat.identity_hiding:
        reasons.append(f"Category {cat.category_id} requires identity_hiding in database")
    if not cat.auto_resolution_allowed:
        reasons.append(f"Category {cat.category_id} has auto_resolution_allowed=false")
    if safety.suspected_sensitive:
        reasons.append(f"Safety screen flagged raw text: {safety.reason}")
    if any_ai_failed or safety.ai_failed:
        reasons.append("One or more AI steps failed; failing safe to HUMAN_REVIEW")
    if confidence < settings.CONFIDENCE_THRESHOLD:
        reasons.append(
            f"Confidence {confidence:.2f} < threshold {settings.CONFIDENCE_THRESHOLD:.2f}"
        )

    auto_eligible = (
        bool(cat.auto_resolution_allowed)
        and (not effective_sensitive)
        and (not effective_identity_hiding)
        and safety_clear
        and upstream_ok
        and (confidence >= settings.CONFIDENCE_THRESHOLD)
    )

    if auto_eligible:
        decision = "AUTO_ELIGIBLE"
        policy_reason = (
            f"Eligible for auto-routing/advisory resolution: category {cat.category_id} allows auto-resolution, "
            f"not sensitive, safety screen clear, confidence {confidence:.2f} >= {settings.CONFIDENCE_THRESHOLD:.2f}."
        )
    else:
        decision = "HUMAN_REVIEW"
        policy_reason = "; ".join(reasons) if reasons else "Routed to human review per policy."

    return (
        PolicyAgentOutput(
            policy_decision=decision,
            policy_reason=policy_reason,
            sensitive=effective_sensitive,
            identity_hiding=effective_identity_hiding,
            safety_screen_flagged=bool(safety.suspected_sensitive),
            safety_screen_reason=safety.reason,
            department_id=cat.responsible_department_id,
            department_name=dept_name,
            assignee=cat.default_assignee,
            sla_days=cat.sla_days,
            confidence=confidence,
            reasoning=policy_reason,
            model_used=safety.model_used or "policy-db-rules",
        ),
        safety,
    )
