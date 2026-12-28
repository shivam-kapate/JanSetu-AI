from datetime import date, datetime, timezone
from typing import Any, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="citizen")
    department_id: Mapped[Optional[str]] = mapped_column(
        String(20), ForeignKey("departments.department_id"), nullable=True
    )
    contact: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Department(Base):
    __tablename__ = "departments"

    department_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    department_name: Mapped[str] = mapped_column(String(255), nullable=False)
    service_scope: Mapped[str] = mapped_column(Text, nullable=False)
    jurisdiction_type: Mapped[str] = mapped_column(String(100), nullable=False)
    jurisdiction_mapping: Mapped[str] = mapped_column(Text, nullable=False)
    contact_email_demo: Mapped[str] = mapped_column(String(255), nullable=False)
    contact_channel: Mapped[str] = mapped_column(String(100), nullable=False)
    mock_webhook_id: Mapped[str] = mapped_column(String(100), nullable=False)
    is_real_contact: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    notes: Mapped[str] = mapped_column(Text, nullable=False)


class Category(Base):
    __tablename__ = "categories"

    category_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    category: Mapped[str] = mapped_column(String(255), nullable=False)
    subcategory: Mapped[str] = mapped_column(String(255), nullable=False)
    responsible_department_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("departments.department_id"), nullable=False
    )
    responsible_department: Mapped[str] = mapped_column(String(255), nullable=False)
    default_assignee: Mapped[str] = mapped_column(String(255), nullable=False)
    sla_days: Mapped[int] = mapped_column(Integer, nullable=False)
    sensitive: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    identity_hiding: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    default_priority: Mapped[str] = mapped_column(String(20), nullable=False)
    auto_resolution_allowed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    policy_note: Mapped[str] = mapped_column(Text, nullable=False)


class GrievanceHistory(Base):
    __tablename__ = "grievance_history"

    grievance_id: Mapped[str] = mapped_column(String(30), primary_key=True)
    complaint_text: Mapped[str] = mapped_column(Text, nullable=False)
    category_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("categories.category_id"), index=True, nullable=False
    )
    category: Mapped[str] = mapped_column(String(255), nullable=False)
    subcategory: Mapped[str] = mapped_column(String(255), nullable=False)
    department_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("departments.department_id"), index=True, nullable=False
    )
    broad_location_taluka: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    broad_location_locality: Mapped[str] = mapped_column(String(200), nullable=False)
    submission_date: Mapped[date] = mapped_column(Date, nullable=False)
    resolution_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    status: Mapped[str] = mapped_column(String(50), nullable=False)
    resolution_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    citizen_feedback: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    priority: Mapped[str] = mapped_column(String(20), nullable=False)
    sla_days: Mapped[int] = mapped_column(Integer, nullable=False)
    sensitive: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    identity_hiding: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    resolution_actor: Mapped[str] = mapped_column(String(50), nullable=False)
    ai_auto_closed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    data_origin: Mapped[str] = mapped_column(String(50), nullable=False)
    embedding: Mapped[Optional[Any]] = mapped_column(Vector(768), nullable=True)


class IntakeDraft(Base):
    __tablename__ = "intake_drafts"

    draft_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    citizen_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), index=True, nullable=False)
    language: Mapped[str] = mapped_column(String(10), nullable=False, default="en")
    source_type: Mapped[str] = mapped_column(String(20), nullable=False, default="text")
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    english_summary: Mapped[str] = mapped_column(Text, nullable=False)
    category_id: Mapped[Optional[str]] = mapped_column(
        String(20), ForeignKey("categories.category_id"), nullable=True
    )
    category_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    subcategory: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    taluka: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    locality: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    urgency: Mapped[str] = mapped_column(String(20), nullable=False, default="MEDIUM")
    sentiment: Mapped[str] = mapped_column(String(30), nullable=False, default="CONCERNED")
    affected_population: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    missing_details: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ai_failed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ai_reasoning: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    model_used: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class IncidentGroup(Base):
    __tablename__ = "incident_groups"

    group_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    category_id: Mapped[Optional[str]] = mapped_column(
        String(20), ForeignKey("categories.category_id"), nullable=True
    )
    taluka: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    locality: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="SUGGESTED")
    similarity_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    primary_grievance_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    confirmed_by: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True
    )
    confirmed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Grievance(Base):
    __tablename__ = "grievances"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    draft_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("intake_drafts.draft_id"), nullable=True
    )
    citizen_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), index=True, nullable=False)
    complainant_name: Mapped[str] = mapped_column(String(200), nullable=False)
    complainant_contact: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    status: Mapped[str] = mapped_column(String(30), index=True, nullable=False, default="SUBMITTED")
    category_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("categories.category_id"), index=True, nullable=False
    )
    category_name: Mapped[str] = mapped_column(String(255), nullable=False)
    subcategory: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    department_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("departments.department_id"), index=True, nullable=False
    )
    department_name: Mapped[str] = mapped_column(String(255), nullable=False)
    assignee: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    ai_summary: Mapped[str] = mapped_column(Text, nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(10), nullable=False, default="en")
    taluka: Mapped[Optional[str]] = mapped_column(String(100), index=True, nullable=True)
    locality: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    urgency: Mapped[str] = mapped_column(String(20), nullable=False, default="MEDIUM")
    sentiment: Mapped[str] = mapped_column(String(30), nullable=False, default="CONCERNED")
    affected_population: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    priority_score: Mapped[float] = mapped_column(Float, nullable=False, default=50.0)
    policy_decision: Mapped[str] = mapped_column(String(30), nullable=False, default="HUMAN_REVIEW")
    policy_reason: Mapped[str] = mapped_column(Text, nullable=False)
    sensitive: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    identity_hiding: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    safety_screen_flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    safety_screen_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sla_due_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    sla_risk_level: Mapped[str] = mapped_column(String(20), nullable=False, default="LOW")
    recurrence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    incident_group_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("incident_groups.group_id"), nullable=True
    )
    rag_evidence: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    status_history: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    resolution_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    dispute_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    citizen_confirmed: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    langfuse_trace_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    langfuse_trace_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    embedding: Mapped[Optional[Any]] = mapped_column(Vector(768), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    grievance_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("grievances.id"), index=True, nullable=True
    )
    actor_type: Mapped[str] = mapped_column(String(30), nullable=False)
    actor_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    agent_name: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    action: Mapped[str] = mapped_column(String(100), nullable=False)
    model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    reasoning: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    details: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WorkOrder(Base):
    __tablename__ = "work_orders"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    grievance_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("grievances.id"), index=True, nullable=False
    )
    department_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("departments.department_id"), nullable=False
    )
    mock_webhook_id: Mapped[str] = mapped_column(String(100), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="PENDING")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    response_payload: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    dispatched_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class WebhookDelivery(Base):
    __tablename__ = "webhook_deliveries"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    mock_webhook_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Notification(Base):
    __tablename__ = "notifications"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id"), index=True, nullable=True
    )
    department_id: Mapped[Optional[str]] = mapped_column(
        String(20), ForeignKey("departments.department_id"), index=True, nullable=True
    )
    grievance_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("grievances.id"), nullable=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    notification_type: Mapped[str] = mapped_column(String(50), nullable=False)
    is_read: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class SLAAlert(Base):
    __tablename__ = "sla_alerts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    grievance_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("grievances.id"), index=True, nullable=False
    )
    department_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("departments.department_id"), index=True, nullable=False
    )
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id"), index=True, nullable=True
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # user | assistant
    content: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(10), nullable=False, default="en")
    intent: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    related_grievance_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
