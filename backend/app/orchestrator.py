import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agents.action import run_action_agent
from app.agents.duplicate import run_duplicate_agent
from app.agents.intake import reassess_draft_with_edits
from app.agents.policy import run_policy_agent
from app.agents.predictive import run_predictive_agent
from app.agents.rag import run_rag_agent
from app.models import AuditLog, Category, Department, Grievance, IntakeDraft, Notification, User
from app.schemas import (
    ActionAgentOutput,
    DuplicateAgentOutput,
    GrievanceEdits,
    IntakeAgentOutput,
    PolicyAgentOutput,
    PredictiveAgentOutput,
    RagAgentOutput,
    SafetyScreenOutput,
)
from app.services.observability import TraceSession
from app.services.safety import scrub_text


logger = logging.getLogger(__name__)


class PipelineContext(BaseModel):
    """Typed context passed sequentially through the 6-agent pipeline."""

    grievance_id: str
    draft_id: str
    citizen_id: str
    language: str = "en"
    intake: Optional[IntakeAgentOutput] = None
    query_embedding: Optional[list[float]] = None
    rag: Optional[RagAgentOutput] = None
    duplicate: Optional[DuplicateAgentOutput] = None
    safety: Optional[SafetyScreenOutput] = None
    policy: Optional[PolicyAgentOutput] = None
    predictive: Optional[PredictiveAgentOutput] = None
    action: Optional[ActionAgentOutput] = None
    errors: list[str] = Field(default_factory=list)


def _write_ai_log(
    db: Session,
    *,
    grievance_id: str,
    agent_name: str,
    action: str,
    model: str | None,
    confidence: float | None,
    reasoning: str,
    details: dict | None = None,
) -> None:
    db.add(
        AuditLog(
            id=f"AUD-{uuid.uuid4().hex[:12].upper()}",
            grievance_id=grievance_id,
            actor_type="AI_SYSTEM",
            actor_id="AI_SYSTEM",
            agent_name=agent_name,
            action=action,
            model=model or "deterministic-rule",
            confidence=confidence,
            reasoning=reasoning,
            details=details,
        )
    )


def submit_grievance_pipeline(
    db: Session,
    *,
    draft: IntakeDraft,
    citizen: User,
    edits: GrievanceEdits,
) -> Grievance:
    """
    Plain Python orchestrator executing agents strictly one-by-one after citizen confirms:
      Step 1 -> Agent 3: RAG
      Step 2 -> Agent 4: Duplicate
      Step 3 -> Agent 2: Policy & Safety
      Step 4 -> Agent 5: Predictive
      Step 5 -> Agent 6: Action
    Fail-safe: if any AI call or downstream agent fails, always save safely in HUMAN_REVIEW.
    """
    grievance_id = f"GRV-{uuid.uuid4().hex[:10].upper()}"
    now = datetime.now(timezone.utc)
    ctx = PipelineContext(
        grievance_id=grievance_id,
        draft_id=draft.draft_id,
        citizen_id=citizen.id,
        language=draft.language,
    )

    with TraceSession(
        grievance_id=grievance_id,
        known_names=[citizen.name],
        known_contacts=[citizen.email, citizen.contact or ""],
    ) as trace:
        try:
            # Re-assess Agent 1 Intake on server after citizen edits
            with trace.agent_span("agent_1_intake", {"draft_id": draft.draft_id}) as span_out:
                ctx.intake = reassess_draft_with_edits(
                    db,
                    draft,
                    edited_description=edits.description,
                    edited_taluka=edits.taluka,
                    edited_locality=edits.locality,
                )
                span_out.update(
                    {
                        "category_id": ctx.intake.category_id,
                        "confidence": ctx.intake.confidence,
                        "ai_failed": ctx.intake.ai_failed,
                    }
                )

            # Step 1 -> Agent 3: RAG (isolated fail-safe)
            rag_query = (
                f"{ctx.intake.english_summary}. {ctx.intake.original_text}. "
                f"Category: {ctx.intake.category_name} - {ctx.intake.subcategory}. "
                f"Taluka: {ctx.intake.taluka or ''}. Locality: {ctx.intake.locality or ''}."
            )
            with trace.agent_span(
                "agent_3_rag",
                {"category_id": ctx.intake.category_id, "summary": ctx.intake.english_summary},
            ) as span_out:
                try:
                    ctx.rag, ctx.query_embedding = run_rag_agent(db, query_text=rag_query, top_k=3)
                except Exception as rag_exc:
                    logger.warning("Agent 3 (RAG) failed cleanly: %s", rag_exc)
                    ctx.errors.append(f"RAG: {rag_exc}")
                    ctx.rag = RagAgentOutput(
                        evidence=[],
                        reasoning=f"RAG isolated fallback: {rag_exc}",
                        model_used="rag-fallback",
                        ai_failed=True,
                    )
                    ctx.query_embedding = None
                span_out.update(
                    {
                        "evidence_count": len(ctx.rag.evidence),
                        "ai_failed": ctx.rag.ai_failed,
                    }
                )

            # Step 2 -> Agent 4: Duplicate (isolated fail-safe)
            with trace.agent_span(
                "agent_4_duplicate",
                {"taluka": ctx.intake.taluka, "locality": ctx.intake.locality},
            ) as span_out:
                try:
                    ctx.duplicate = run_duplicate_agent(
                        db,
                        query_embedding=ctx.query_embedding,
                        category_id=ctx.intake.category_id,
                        category_name=ctx.intake.category_name,
                        taluka=ctx.intake.taluka,
                        locality=ctx.intake.locality,
                    )
                except Exception as dup_exc:
                    logger.warning("Agent 4 (Duplicate) failed cleanly: %s", dup_exc)
                    ctx.errors.append(f"Duplicate: {dup_exc}")
                    ctx.duplicate = DuplicateAgentOutput(
                        is_duplicate_suggested=False,
                        reasoning=f"Duplicate check isolated fallback: {dup_exc}",
                        model_used="duplicate-fallback",
                        ai_failed=True,
                    )
                span_out.update(
                    {
                        "is_duplicate_suggested": ctx.duplicate.is_duplicate_suggested,
                        "incident_group_id": ctx.duplicate.incident_group_id,
                        "max_similarity": ctx.duplicate.max_similarity,
                    }
                )

            # Step 3 -> Agent 2: Policy & Safety
            any_ai_failed = bool(
                ctx.intake.ai_failed
                or ctx.rag.ai_failed
                or ctx.duplicate.ai_failed
                or ctx.errors
            )
            with trace.agent_span(
                "agent_2_policy",
                {"category_id": ctx.intake.category_id, "raw_text": ctx.intake.original_text},
            ) as span_out:
                ctx.policy, ctx.safety = run_policy_agent(
                    db,
                    category_id=ctx.intake.category_id,
                    raw_text=ctx.intake.original_text,
                    confidence=ctx.intake.confidence,
                    any_ai_failed=any_ai_failed,
                )
                span_out.update(
                    {
                        "policy_decision": ctx.policy.policy_decision,
                        "sensitive": ctx.policy.sensitive,
                        "identity_hiding": ctx.policy.identity_hiding,
                        "safety_screen_flagged": ctx.policy.safety_screen_flagged,
                    }
                )

            # Step 4 -> Agent 5: Predictive
            with trace.agent_span(
                "agent_5_predictive",
                {"category_id": ctx.intake.category_id, "urgency": ctx.intake.urgency},
            ) as span_out:
                ctx.predictive = run_predictive_agent(
                    db,
                    category_id=ctx.intake.category_id,
                    taluka=ctx.intake.taluka,
                    urgency=ctx.intake.urgency,
                    affected_population=ctx.intake.affected_population,
                    sensitive=ctx.policy.sensitive,
                    sla_days=ctx.policy.sla_days,
                    created_at=now,
                )
                span_out.update(
                    {
                        "priority_score": ctx.predictive.priority_score,
                        "sla_risk_level": ctx.predictive.sla_risk_level,
                        "recurrence_count": ctx.predictive.recurrence_count,
                    }
                )

            # Persist Grievance before Action dispatches work order / notifications
            grievance = Grievance(
                id=grievance_id,
                draft_id=draft.draft_id,
                citizen_id=citizen.id,
                complainant_name=citizen.name,
                complainant_contact=citizen.contact or citizen.email,
                status="SUBMITTED",
                category_id=ctx.intake.category_id,
                category_name=ctx.intake.category_name,
                subcategory=ctx.intake.subcategory,
                department_id=ctx.policy.department_id,
                department_name=ctx.policy.department_name,
                assignee=ctx.policy.assignee,
                ai_summary=ctx.intake.english_summary,
                original_text=ctx.intake.original_text,
                language=draft.language,
                taluka=ctx.intake.taluka,
                locality=ctx.intake.locality,
                urgency=ctx.intake.urgency,
                sentiment=ctx.intake.sentiment,
                affected_population=ctx.intake.affected_population,
                confidence=ctx.intake.confidence,
                priority_score=ctx.predictive.priority_score,
                policy_decision=ctx.policy.policy_decision,
                policy_reason=ctx.policy.policy_reason,
                sensitive=ctx.policy.sensitive,
                identity_hiding=ctx.policy.identity_hiding,
                safety_screen_flagged=ctx.policy.safety_screen_flagged,
                safety_screen_reason=ctx.policy.safety_screen_reason,
                sla_due_at=ctx.predictive.sla_due_at,
                sla_risk_level=ctx.predictive.sla_risk_level,
                recurrence_count=ctx.predictive.recurrence_count,
                incident_group_id=ctx.duplicate.incident_group_id,
                rag_evidence=[item.model_dump() for item in ctx.rag.evidence],
                status_history=[],
                langfuse_trace_id=trace.trace_id,
                langfuse_trace_url=trace.trace_url,
                embedding=ctx.query_embedding,
                created_at=now,
                updated_at=now,
            )
            db.add(grievance)
            db.flush()

            # Step 5 -> Agent 6: Action
            with trace.agent_span(
                "agent_6_action",
                {
                    "policy_decision": ctx.policy.policy_decision,
                    "department_id": ctx.policy.department_id,
                },
            ) as span_out:
                ctx.action = run_action_agent(
                    db,
                    grievance=grievance,
                    policy=ctx.policy,
                    rag=ctx.rag,
                )
                span_out.update(
                    {
                        "status": ctx.action.status,
                        "work_order_id": ctx.action.work_order_id,
                        "webhook_dispatched": ctx.action.webhook_dispatched,
                    }
                )

            # Audit logs for every agent step
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="Intake",
                action="INTAKE_CLASSIFIED",
                model=ctx.intake.model_used,
                confidence=ctx.intake.confidence,
                reasoning=ctx.intake.reasoning or "Classified grievance intake",
                details={"category_id": ctx.intake.category_id, "ai_failed": ctx.intake.ai_failed},
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="RAG",
                action="RAG_EVIDENCE_RETRIEVED",
                model=ctx.rag.model_used,
                confidence=None,
                reasoning=ctx.rag.reasoning,
                details={
                    "case_ids": [e.case_id for e in ctx.rag.evidence],
                    "avg_historical_resolution_days": ctx.rag.avg_historical_resolution_days,
                },
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="Duplicate",
                action="DUPLICATE_CHECKED",
                model=ctx.duplicate.model_used,
                confidence=ctx.duplicate.max_similarity,
                reasoning=ctx.duplicate.reasoning,
                details={
                    "incident_group_id": ctx.duplicate.incident_group_id,
                    "matched_ids": ctx.duplicate.matched_grievance_ids,
                },
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="SafetyScreen",
                action="SAFETY_SCREEN_EVALUATED",
                model=ctx.safety.model_used,
                confidence=None,
                reasoning=ctx.safety.reason,
                details={
                    "suspected_sensitive": ctx.safety.suspected_sensitive,
                    "keyword_hits": ctx.safety.keyword_hits,
                    "llm_flagged": ctx.safety.llm_flagged,
                },
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="Policy",
                action="POLICY_DECIDED",
                model=ctx.policy.model_used,
                confidence=ctx.policy.confidence,
                reasoning=ctx.policy.policy_reason,
                details={"policy_decision": ctx.policy.policy_decision},
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="Predictive",
                action="PRIORITY_AND_SLA_COMPUTED",
                model=ctx.predictive.model_used,
                confidence=None,
                reasoning=ctx.predictive.reasoning,
                details={
                    "priority_score": ctx.predictive.priority_score,
                    "sla_risk_level": ctx.predictive.sla_risk_level,
                },
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="Action",
                action="ACTION_EXECUTED",
                model=ctx.action.model_used,
                confidence=ctx.policy.confidence,
                reasoning=ctx.action.reasoning,
                details={
                    "status": ctx.action.status,
                    "work_order_id": ctx.action.work_order_id,
                    "webhook_dispatched": ctx.action.webhook_dispatched,
                },
            )

            draft.confirmed = True
            grievance.langfuse_trace_id = trace.trace_id
            grievance.langfuse_trace_url = trace.trace_url
            trace.update_root_output(
                {
                    "status": grievance.status,
                    "policy_decision": grievance.policy_decision,
                    "department_id": grievance.department_id,
                    "sensitive": grievance.sensitive,
                }
            )
            db.commit()
            db.refresh(grievance)
            return grievance

        except Exception as exc:
            # Mandatory fail-safe: NEVER lose a citizen's complaint, NEVER return 500 on AI failure
            logger.exception("Pipeline failed for draft %s; routing to HUMAN_REVIEW", draft.draft_id)
            db.rollback()
            fallback_cat = (
                db.query(Category).filter(Category.category_id == (draft.category_id or "C028")).first()
                or db.query(Category).filter(Category.category_id == "C028").first()
                or db.query(Category).first()
            )
            dept = (
                db.query(Department)
                .filter(Department.department_id == fallback_cat.responsible_department_id)
                .first()
                if fallback_cat
                else None
            )
            raw_text = (edits.description or "").strip() or draft.original_text
            safe_err = scrub_text(str(exc), [citizen.name], [citizen.email, citizen.contact or ""])

            grievance = Grievance(
                id=grievance_id,
                draft_id=draft.draft_id,
                citizen_id=citizen.id,
                complainant_name=citizen.name,
                complainant_contact=citizen.contact or citizen.email,
                status="HUMAN_REVIEW",
                category_id=fallback_cat.category_id if fallback_cat else "C028",
                category_name=fallback_cat.category if fallback_cat else "District Coordination",
                subcategory=fallback_cat.subcategory if fallback_cat else None,
                department_id=fallback_cat.responsible_department_id if fallback_cat else "D020",
                department_name=dept.department_name if dept else "District Grievance Coordination Cell",
                assignee=fallback_cat.default_assignee if fallback_cat else "District Coordination Officer",
                ai_summary=draft.english_summary or raw_text[:500],
                original_text=raw_text,
                language=draft.language,
                taluka=edits.taluka or draft.taluka,
                locality=edits.locality or draft.locality,
                urgency=draft.urgency or "MEDIUM",
                sentiment=draft.sentiment or "CONCERNED",
                affected_population=max(1, int(draft.affected_population or 1)),
                confidence=0.0,
                priority_score=65.0,
                policy_decision="HUMAN_REVIEW",
                policy_reason=f"Pipeline fallback to HUMAN_REVIEW due to processing error: {safe_err[:300]}",
                sensitive=bool(fallback_cat.sensitive) if fallback_cat else False,
                identity_hiding=bool(fallback_cat.identity_hiding) if fallback_cat else False,
                safety_screen_flagged=False,
                safety_screen_reason="Pending manual review after fallback",
                sla_due_at=now + timedelta(days=fallback_cat.sla_days if fallback_cat else 3),
                sla_risk_level="MEDIUM",
                recurrence_count=0,
                rag_evidence=[],
                status_history=[
                    {
                        "status": "HUMAN_REVIEW",
                        "actor": "AI_SYSTEM",
                        "note": "Saved safely in HUMAN_REVIEW after pipeline error.",
                        "timestamp": now.isoformat(),
                    }
                ],
                langfuse_trace_id=trace.trace_id,
                langfuse_trace_url=trace.trace_url,
                created_at=now,
                updated_at=now,
            )
            db.add(grievance)
            draft.confirmed = True
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="Orchestrator",
                action="PIPELINE_FALLBACK_HUMAN_REVIEW",
                model="fail-safe",
                confidence=0.0,
                reasoning=f"Pipeline error safely routed grievance to HUMAN_REVIEW: {safe_err[:400]}",
            )
            db.add(
                Notification(
                    id=f"NTF-{uuid.uuid4().hex[:10].upper()}",
                    department_id=grievance.department_id,
                    grievance_id=grievance.id,
                    title=f"Fallback Human Review: {grievance.id}",
                    message="Complaint saved via fail-safe fallback and requires human review.",
                    notification_type="HUMAN_REVIEW_ROUTED",
                )
            )
            db.commit()
            db.refresh(grievance)
            return grievance
