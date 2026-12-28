from datetime import date, datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


REDACTED_PLACEHOLDER = "[REDACTED - IDENTITY HIDING]"

GrievanceStatus = Literal[
    "SUBMITTED",
    "HUMAN_REVIEW",
    "ASSIGNED",
    "IN_PROGRESS",
    "RESOLVED",
    "REOPENED",
    "CLOSED",
]
PolicyDecisionType = Literal["AUTO_ELIGIBLE", "HUMAN_REVIEW"]
UrgencyLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
SlaRiskLevel = Literal["LOW", "MEDIUM", "HIGH", "BREACHED"]


# ---------- Auth ----------
class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(min_length=1, max_length=200)
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    email: str
    role: str
    department_id: Optional[str] = None
    contact: Optional[str] = None


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    user: UserOut


# ---------- Master Data ----------
class DepartmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    department_id: str
    department_name: str
    service_scope: str
    jurisdiction_type: str
    jurisdiction_mapping: str
    contact_email_demo: str
    contact_channel: str
    mock_webhook_id: str
    is_real_contact: bool
    notes: str


class CategoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    category_id: str
    category: str
    subcategory: str
    responsible_department_id: str
    responsible_department: str
    default_assignee: str
    sla_days: int
    sensitive: bool
    identity_hiding: bool
    default_priority: str
    auto_resolution_allowed: bool
    policy_note: str


class GrievanceHistoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    grievance_id: str
    complaint_text: str
    category_id: str
    category: str
    subcategory: str
    department_id: str
    broad_location_taluka: str
    broad_location_locality: str
    submission_date: date
    resolution_date: Optional[date] = None
    status: str
    resolution_text: Optional[str] = None
    citizen_feedback: Optional[str] = None
    priority: str
    sla_days: int
    sensitive: bool
    identity_hiding: bool
    resolution_actor: str
    ai_auto_closed: bool
    data_origin: str


# ---------- Typed Agent Outputs ----------
class IntakeAgentOutput(BaseModel):
    original_text: str
    english_summary: str
    category_id: str
    category_name: str
    subcategory: str
    taluka: Optional[str] = None
    locality: Optional[str] = None
    urgency: UrgencyLevel = "MEDIUM"
    sentiment: str = "CONCERNED"
    affected_population: int = Field(default=1, ge=1)
    missing_details: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning: str = ""
    model_used: str = ""
    ai_failed: bool = False


class SafetyScreenOutput(BaseModel):
    suspected_sensitive: bool
    keyword_hits: list[str] = Field(default_factory=list)
    llm_flagged: bool = False
    reason: str = ""
    model_used: str = ""
    ai_failed: bool = False


class RagEvidenceItem(BaseModel):
    case_id: str
    similarity: float
    resolution_text: Optional[str] = None


class RagAgentOutput(BaseModel):
    evidence: list[RagEvidenceItem] = Field(default_factory=list)
    avg_historical_resolution_days: Optional[float] = None
    historical_resolution_rate: Optional[float] = None
    reasoning: str = ""
    model_used: str = ""
    ai_failed: bool = False


class DuplicateAgentOutput(BaseModel):
    is_duplicate_suggested: bool = False
    incident_group_id: Optional[str] = None
    matched_grievance_ids: list[str] = Field(default_factory=list)
    max_similarity: float = 0.0
    reasoning: str = ""
    model_used: str = ""
    ai_failed: bool = False


class PolicyAgentOutput(BaseModel):
    policy_decision: PolicyDecisionType
    policy_reason: str
    sensitive: bool
    identity_hiding: bool
    safety_screen_flagged: bool
    safety_screen_reason: str = ""
    department_id: str
    department_name: str
    assignee: str
    sla_days: int
    confidence: float
    reasoning: str = ""
    model_used: str = ""


class PredictiveAgentOutput(BaseModel):
    priority_score: float = Field(ge=0.0, le=100.0)
    sla_due_at: datetime
    sla_risk_level: SlaRiskLevel
    recurrence_count: int = 0
    historical_resolution_rate: float = 0.0
    reasoning: str = ""
    model_used: str = ""


class ActionAgentOutput(BaseModel):
    status: GrievanceStatus
    department_id: str
    department_name: str
    assignee: str
    work_order_id: Optional[str] = None
    webhook_dispatched: bool = False
    resolution_text: Optional[str] = None
    notification_ids: list[str] = Field(default_factory=list)
    reasoning: str = ""
    model_used: str = ""


# ---------- Citizen / Officer API Payloads ----------
class IntakeDraftOut(BaseModel):
    draft_id: str
    original_text: str
    english_summary: str
    category_id: Optional[str] = None
    category_name: Optional[str] = None
    subcategory: Optional[str] = None
    taluka: Optional[str] = None
    locality: Optional[str] = None
    urgency: str
    sentiment: str
    affected_population: int
    missing_details: list[str]
    confidence: float


class GrievanceEdits(BaseModel):
    model_config = ConfigDict(extra="ignore")
    description: Optional[str] = None
    taluka: Optional[str] = None
    locality: Optional[str] = None


class GrievanceCreateRequest(BaseModel):
    # Extra fields (e.g. client trying to tamper with sensitive/policy/confidence) are ignored.
    model_config = ConfigDict(extra="ignore")
    draft_id: str
    edits: GrievanceEdits = Field(default_factory=GrievanceEdits)


class DisputeRequest(BaseModel):
    reason: str = Field(min_length=2, max_length=2000)


class AssignRequest(BaseModel):
    department_id: str
    assignee: str = Field(min_length=1, max_length=255)


class StatusUpdateRequest(BaseModel):
    status: GrievanceStatus
    resolution_text: Optional[str] = None


class WorkOrderCreateRequest(BaseModel):
    grievance_id: str
    notes: Optional[str] = None


class GrievanceOut(BaseModel):
    id: str
    status: str
    category_id: str
    category_name: str
    subcategory: Optional[str] = None
    department_id: str
    department_name: str
    assignee: Optional[str] = None
    complainant_name: str
    complainant_contact: Optional[str] = None
    ai_summary: str
    original_text: str
    language: str
    taluka: Optional[str] = None
    locality: Optional[str] = None
    urgency: str
    sentiment: str
    affected_population: int = 1
    confidence: float
    priority_score: float
    policy_decision: str
    policy_reason: str
    sensitive: bool
    identity_hiding: bool
    sla_due_at: Optional[datetime] = None
    sla_risk_level: str
    recurrence_count: int = 0
    incident_group_id: Optional[str] = None
    rag_evidence: list[RagEvidenceItem] = Field(default_factory=list)
    status_history: list[dict[str, Any]] = Field(default_factory=list)
    resolution_text: Optional[str] = None
    dispute_reason: Optional[str] = None
    citizen_confirmed: Optional[bool] = None
    langfuse_trace_url: Optional[str] = None
    created_at: datetime


class NotificationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    user_id: Optional[str] = None
    department_id: Optional[str] = None
    grievance_id: Optional[str] = None
    title: str
    message: str
    notification_type: str
    is_read: bool
    created_at: datetime


class AuditLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    grievance_id: Optional[str] = None
    actor_type: str
    actor_id: Optional[str] = None
    agent_name: Optional[str] = None
    action: str
    model: Optional[str] = None
    confidence: Optional[float] = None
    reasoning: Optional[str] = None
    details: Optional[dict[str, Any]] = None
    created_at: datetime


class IncidentGroupOut(BaseModel):
    group_id: str
    title: Optional[str] = None
    category_id: Optional[str] = None
    taluka: Optional[str] = None
    locality: Optional[str] = None
    status: str
    similarity_score: Optional[float] = None
    primary_grievance_id: Optional[str] = None
    confirmed_by: Optional[str] = None
    confirmed_at: Optional[datetime] = None
    created_at: datetime
    grievances: list[GrievanceOut] = Field(default_factory=list)


class SlaAlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    grievance_id: str
    department_id: str
    risk_level: str
    message: str
    acknowledged: bool
    created_at: datetime


class WorkOrderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    grievance_id: str
    department_id: str
    mock_webhook_id: str
    idempotency_key: str
    notes: Optional[str] = None
    status: str
    attempts: int
    last_error: Optional[str] = None
    created_at: datetime
    dispatched_at: Optional[datetime] = None


# ---------- Chatbot ----------
ChatLanguageInput = Literal["auto", "en", "hi", "mr"]
ChatLanguageOut = Literal["en", "hi", "mr"]
ChatIntent = Literal["TRACK_STATUS", "FILE_HELP", "SLA_INFO", "EMERGENCY_SAFETY", "GENERAL"]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    message: str = Field(min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default=None, max_length=64)
    language: ChatLanguageInput = "auto"


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    language: ChatLanguageOut
    intent: ChatIntent
    suggested_actions: list[str] = Field(default_factory=list)
    related_grievance_id: Optional[str] = None


class ChatMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    session_id: str
    role: str
    content: str
    language: str
    intent: Optional[str] = None
    related_grievance_id: Optional[str] = None
    created_at: datetime


def serialize_grievance(g: Any) -> GrievanceOut:
    """Convert ORM Grievance to API schema, redacting personal details when identity_hiding is True."""
    hide = bool(g.identity_hiding)
    complainant_name = REDACTED_PLACEHOLDER if hide else g.complainant_name
    complainant_contact = REDACTED_PLACEHOLDER if hide else g.complainant_contact
    evidence = [
        RagEvidenceItem(
            case_id=item.get("case_id", ""),
            similarity=float(item.get("similarity", 0.0)),
            resolution_text=item.get("resolution_text"),
        )
        for item in (g.rag_evidence or [])
    ]
    return GrievanceOut(
        id=g.id,
        status=g.status,
        category_id=g.category_id,
        category_name=g.category_name,
        subcategory=g.subcategory,
        department_id=g.department_id,
        department_name=g.department_name,
        assignee=g.assignee,
        complainant_name=complainant_name,
        complainant_contact=complainant_contact,
        ai_summary=g.ai_summary,
        original_text=g.original_text,
        language=g.language,
        taluka=g.taluka,
        locality=g.locality,
        urgency=g.urgency,
        sentiment=g.sentiment,
        affected_population=g.affected_population,
        confidence=g.confidence,
        priority_score=g.priority_score,
        policy_decision=g.policy_decision,
        policy_reason=g.policy_reason,
        sensitive=bool(g.sensitive),
        identity_hiding=hide,
        sla_due_at=g.sla_due_at,
        sla_risk_level=g.sla_risk_level,
        recurrence_count=g.recurrence_count,
        incident_group_id=g.incident_group_id,
        rag_evidence=evidence,
        status_history=list(g.status_history or []),
        resolution_text=g.resolution_text,
        dispute_reason=g.dispute_reason,
        citizen_confirmed=g.citizen_confirmed,
        langfuse_trace_url=g.langfuse_trace_url,
        created_at=g.created_at,
    )
