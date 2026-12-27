# JanSetu AI API contract
Base: http://localhost:8000 | Auth: `Authorization: Bearer <jwt>` | Errors: `{ "detail": "string" }`
Roles: citizen, officer, admin

## Auth
- POST /api/auth/register {name,email,password} (citizen only)
- POST /api/auth/login {email,password} -> {access_token, role, user}
- GET /api/auth/me

## Data
- GET /api/categories
- GET /api/departments
- GET /api/grievances/history?category_id=&taluka=&limit=

## Citizen
- POST /api/intake/draft (multipart: text OR audio, language mr|hi|en)
  -> {draft_id, original_text, english_summary, category_id, category_name, subcategory,
      taluka, locality, urgency, sentiment, affected_population, missing_details[], confidence}
  The server stores the draft.
- POST /api/grievances {draft_id, edits:{description?, taluka?, locality?}}
  The client never sends category flags or confidence. Server re-checks everything after edits.
  -> Grievance
- GET /api/grievances/my -> Grievance[]
- POST /api/grievances/{id}/confirm-resolution
- POST /api/grievances/{id}/dispute {reason}  (reopens automatically)
- GET /api/notifications ; PATCH /api/notifications/{id}/read

## Officer / Admin (officer sees own department only)
- GET /api/officer/queue?status=&sensitive=&taluka=&department_id= -> Grievance[]
- PATCH /api/grievances/{id}/assign {department_id, assignee}
- PATCH /api/grievances/{id}/status {status, resolution_text}
- GET /api/incidents/duplicates ; POST /api/incidents/{group_id}/confirm
- GET /api/alerts/sla
- GET /api/audit-logs?grievance_id=
- POST /api/work-orders {grievance_id, notes}

## Internal
- POST /api/mock-webhooks/receive (shared-secret header, idempotency key)
- POST /api/internal/sla/check (shared-secret header)
- GET /health

## Grievance object
{id, status, category_id, category_name, department_id, department_name, assignee,
 complainant_name, ai_summary, original_text, language, taluka, locality, urgency, sentiment,
 confidence, priority_score, policy_decision, policy_reason, sensitive, identity_hiding,
 sla_due_at, sla_risk_level, incident_group_id, rag_evidence[{case_id,similarity,resolution_text}],
 status_history[], langfuse_trace_url, created_at}

status: SUBMITTED | HUMAN_REVIEW | ASSIGNED | IN_PROGRESS | RESOLVED | REOPENED | CLOSED
policy_decision: AUTO_ELIGIBLE | HUMAN_REVIEW
When identity_hiding=true, complainant_name and contact details are "[REDACTED - IDENTITY HIDING]".