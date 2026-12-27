import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.agents.action import run_action_agent
from app.agents.duplicate import run_duplicate_agent
from app.agents.intake import reassess_draft_with_edits
from app.agents.policy import run_policy_agent
from app.agents.predictive import run_predictive_agent
from app.agents.rag import run_rag_agent
from app.models import AuditLog, Category, Department, Grievance, IntakeDraft, Notification, User
from app.observability import TraceSession, scrub_text
from app.schemas import GrievanceEdits, PolicyAgentOutput, RagAgentOutput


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
    Plain Python orchestrator executing agents in strict order after citizen confirms:
      3 (RAG) -> 4 (Duplicate) -> 2 (Policy) -> 5 (Predictive) -> 6 (Action)
    Fail-safe: if any AI call or downstream agent fails, always save the grievance in HUMAN_REVIEW.
    """
    grievance_id = f"GRV-{uuid.uuid4().hex[:10].upper()}"
    now = datetime.now(timezone.utc)

    with TraceSession(
        grievance_id=grievance_id,
        known_names=[citizen.name],
        known_contacts=[citizen.email, citizen.contact or ""],
    ) as trace:
        try:
            # Re-assess intake on server after edits (client never controls flags or confidence)
            with trace.agent_span("IntakeConfirm", {"draft_id": draft.draft_id}) as span_out:
                intake = reassess_draft_with_edits(
                    db,
                    draft,
                    edited_description=edits.description,
                    edited_taluka=edits.taluka,
                    edited_locality=edits.locality,
                )
                span_out.update(
                    {
                        "category_id": intake.category_id,
                        "confidence": intake.confidence,
                        "ai_failed": intake.ai_failed,
                    }
                )

            # 3. RAG Agent (top 3 similar historical cases, evidence only)
            rag_query = (
                f"{intake.english_summary}. Category: {intake.category_name} - {intake.subcategory}. "
                f"Taluka: {intake.taluka or ''}. Locality: {intake.locality or ''}."
            )
            with trace.agent_span(
                "RAG",
                {"category_id": intake.category_id, "summary": intake.english_summary},
            ) as span_out:
                rag_out, query_vec = run_rag_agent(db, query_text=rag_query, top_k=3)
                span_out.update(
                    {
                        "evidence_count": len(rag_out.evidence),
                        "ai_failed": rag_out.ai_failed,
                    }
                )

            # 4. Duplicate Agent (live complaints, similarity + locality + 7 days; suggest only)
            with trace.agent_span(
                "Duplicate",
                {"taluka": intake.taluka, "locality": intake.locality},
            ) as span_out:
                dup_out = run_duplicate_agent(
                    db,
                    query_embedding=query_vec,
                    category_id=intake.category_id,
                    category_name=intake.category_name,
                    taluka=intake.taluka,
                    locality=intake.locality,
                )
                span_out.update(
                    {
                        "is_duplicate_suggested": dup_out.is_duplicate_suggested,
                        "incident_group_id": dup_out.incident_group_id,
                        "max_similarity": dup_out.max_similarity,
                    }
                )

            # 2. Policy Agent (DB rules + separate safety screen on raw text)
            any_ai_failed = bool(intake.ai_failed or rag_out.ai_failed or dup_out.ai_failed)
            with trace.agent_span(
                "Policy",
                {"category_id": intake.category_id, "raw_text": intake.original_text},
            ) as span_out:
                policy_out, safety_out = run_policy_agent(
                    db,
                    category_id=intake.category_id,
                    raw_text=intake.original_text,
                    confidence=intake.confidence,
                    any_ai_failed=any_ai_failed,
                )
                span_out.update(
                    {
                        "policy_decision": policy_out.policy_decision,
                        "sensitive": policy_out.sensitive,
                        "identity_hiding": policy_out.identity_hiding,
                        "safety_screen_flagged": policy_out.safety_screen_flagged,
                    }
                )

            # 5. Predictive Agent (priority, SLA due at, SLA risk, recurrence)
            with trace.agent_span(
                "Predictive",
                {"category_id": intake.category_id, "urgency": intake.urgency},
            ) as span_out:
                pred_out = run_predictive_agent(
                    db,
                    category_id=intake.category_id,
                    taluka=intake.taluka,
                    urgency=intake.urgency,
                    affected_population=intake.affected_population,
                    sensitive=policy_out.sensitive,
                    sla_days=policy_out.sla_days,
                    created_at=now,
                )
                span_out.update(
                    {
                        "priority_score": pred_out.priority_score,
                        "sla_risk_level": pred_out.sla_risk_level,
                        "recurrence_count": pred_out.recurrence_count,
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
                category_id=intake.category_id,
                category_name=intake.category_name,
                subcategory=intake.subcategory,
                department_id=policy_out.department_id,
                department_name=policy_out.department_name,
                assignee=policy_out.assignee,
                ai_summary=intake.english_summary,
                original_text=intake.original_text,
                language=draft.language,
                taluka=intake.taluka,
                locality=intake.locality,
                urgency=intake.urgency,
                sentiment=intake.sentiment,
                affected_population=intake.affected_population,
                confidence=intake.confidence,
                priority_score=pred_out.priority_score,
                policy_decision=policy_out.policy_decision,
                policy_reason=policy_out.policy_reason,
                sensitive=policy_out.sensitive,
                identity_hiding=policy_out.identity_hiding,
                safety_screen_flagged=policy_out.safety_screen_flagged,
                safety_screen_reason=policy_out.safety_screen_reason,
                sla_due_at=pred_out.sla_due_at,
                sla_risk_level=pred_out.sla_risk_level,
                recurrence_count=pred_out.recurrence_count,
                incident_group_id=dup_out.incident_group_id,
                rag_evidence=[item.model_dump() for item in rag_out.evidence],
                status_history=[],
                langfuse_trace_id=trace.trace_id,
                langfuse_trace_url=trace.trace_url,
                embedding=query_vec,
                created_at=now,
                updated_at=now,
            )
            db.add(grievance)
            db.flush()

            # 6. Action Agent (assign, status, work order webhook, notifications)
            with trace.agent_span(
                "Action",
                {"policy_decision": policy_out.policy_decision, "department_id": policy_out.department_id},
            ) as span_out:
                action_out = run_action_agent(
                    db,
                    grievance=grievance,
                    policy=policy_out,
                    rag=rag_out,
                )
                span_out.update(
                    {
                        "status": action_out.status,
                        "work_order_id": action_out.work_order_id,
                        "webhook_dispatched": action_out.webhook_dispatched,
                    }
                )

            # Write AI_SYSTEM audit log rows for every AI action
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="Intake",
                action="INTAKE_CLASSIFIED",
                model=intake.model_used,
                confidence=intake.confidence,
                reasoning=intake.reasoning or "Classified grievance intake",
                details={"category_id": intake.category_id, "ai_failed": intake.ai_failed},
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="RAG",
                action="RAG_EVIDENCE_RETRIEVED",
                model=rag_out.model_used,
                confidence=None,
                reasoning=rag_out.reasoning,
                details={"case_ids": [e.case_id for e in rag_out.evidence]},
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="Duplicate",
                action="DUPLICATE_CHECKED",
                model=dup_out.model_used,
                confidence=dup_out.max_similarity,
                reasoning=dup_out.reasoning,
                details={
                    "incident_group_id": dup_out.incident_group_id,
                    "matched_ids": dup_out.matched_grievance_ids,
                },
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="SafetyScreen",
                action="SAFETY_SCREEN_EVALUATED",
                model=safety_out.model_used,
                confidence=None,
                reasoning=safety_out.reason,
                details={
                    "suspected_sensitive": safety_out.suspected_sensitive,
                    "keyword_hits": safety_out.keyword_hits,
                    "llm_flagged": safety_out.llm_flagged,
                },
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="Policy",
                action="POLICY_DECIDED",
                model=policy_out.model_used,
                confidence=policy_out.confidence,
                reasoning=policy_out.policy_reason,
                details={"policy_decision": policy_out.policy_decision},
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="Predictive",
                action="PRIORITY_AND_SLA_COMPUTED",
                model=pred_out.model_used,
                confidence=None,
                reasoning=pred_out.reasoning,
                details={
                    "priority_score": pred_out.priority_score,
                    "sla_risk_level": pred_out.sla_risk_level,
                },
            )
            _write_ai_log(
                db,
                grievance_id=grievance.id,
                agent_name="Action",
                action="ACTION_EXECUTED",
                model=action_out.model_used,
                confidence=policy_out.confidence,
                reasoning=action_out.reasoning,
                details={
                    "status": action_out.status,
                    "work_order_id": action_out.work_order_id,
                    "webhook_dispatched": action_out.webhook_dispatched,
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
            # FAILURES: if any AI call or pipeline step fails, NEVER lose the complaint,
            # NEVER auto-resolve it — save safely in HUMAN_REVIEW!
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
