# JanSetu AI — Backend (Team Trident, HackFusion 4.0)

FastAPI + SQLAlchemy + Supabase PostgreSQL (`pgvector`) + Google Gemini + Groq Whisper + Langfuse backend for the JanSetu AI civic grievance redressal system.

## Architecture

- **Framework**: FastAPI (`app/main.py`) with CORS enabled for `http://localhost:5173`.
- **Database**: Supabase PostgreSQL + `pgvector` (`768`-dim cosine HNSW index). Row Level Security (`ENABLE ROW LEVEL SECURITY`) is enabled on every table and `anon`/`authenticated` PostgREST roles have no table privileges.
- **Plain Python Orchestrator** (`app/orchestrator.py`): After citizen confirmation on `POST /api/grievances`, agents run in strict order:
  1. **Agent 3 — RAG** (`app/agents/rag.py`): Embeds complaint (`EMBEDDING_MODEL`, 768 dims) and retrieves top 3 historical cases from `grievance_history` as evidence only.
  2. **Agent 4 — Duplicate** (`app/agents/duplicate.py`): Searches live non-closed grievances within `DUPLICATE_WINDOW_DAYS` (7 days), matching taluka/locality and cosine similarity `>= DUPLICATE_SIMILARITY_THRESHOLD` (`0.82`). Suggests an `IncidentGroup` (`SUGGESTED`); never merges grievances.
  3. **Agent 2 — Policy** (`app/agents/policy.py`): Loads authoritative `sensitive`, `identity_hiding`, `auto_resolution_allowed`, `sla_days`, `department`, and `assignee` from the database, and runs a separate safety screen (`app/services/safety.py`, deterministic keywords + dedicated LLM check) on raw text.
  4. **Agent 5 — Predictive** (`app/agents/predictive.py`): Computes `priority_score` (severity, urgency, affected population, sensitivity, recurrence), `sla_due_at` from DB `sla_days`, and `sla_risk_level` from historical resolution rates and elapsed time.
  5. **Agent 6 — Action** (`app/agents/action.py`): Assigns department/officer, sets `RESOLVED` (advisory only, awaiting citizen confirmation) or `HUMAN_REVIEW`, dispatches work order to `/api/mock-webhooks/receive` with `X-Idempotency-Key` and 3 retries, and creates notifications.
- **Agent 1 — Intake** (`app/agents/intake.py`): Processes text or `mr|hi|en` audio (via Groq Whisper) into a stored `IntakeDraft` with `english_summary`, structured fields, `missing_details`, and `confidence`. Re-runs on citizen edits before Policy runs.
- **Fail-Safe**: Any AI/pipeline failure saves the grievance safely in `HUMAN_REVIEW` (never lost, never auto-resolved).
- **Observability**: Every AI action writes an `AI_SYSTEM` row to `audit_logs`. Each grievance submission creates one public Langfuse trace (`langfuse_trace_url` stored on the grievance) with PII scrubbed (`scrub_pii`) and one child span per agent.
- **Civic Chatbot** (`app/agents/chatbot.py`, `app/routers/chat.py`):
  - `POST /api/chat` (`{message, session_id?, language: "auto|en|hi|mr"}`) — optional Bearer auth; multilingual (`en`/`hi`/`Hinglish`/`mr`), grounded in live PostgreSQL grievances/categories/SLAs, emergency-first (`112`, `100`, `181`, `1098`), 15s timeout with rule-based fallback, persisted to `chat_messages`, and PII-scrubbed in Langfuse.
  - `GET /api/chat/history/{session_id}` — returns recent chat turns for the session.

## Setup

1. Create and populate `backend/.env` from `backend/.env.example`:
   ```bash
   cp backend/.env.example backend/.env
   ```
2. Install dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```
3. Seed tables, enable RLS, seed demo users, and embed historical grievances once (idempotent):
   ```bash
   python backend/scripts/seed.py
   ```
   Demo credentials (password `password123`):
   - Citizen: `citizen@jansetu.in`
   - Officer (`D001` Public Works Department): `officer@jansetu.in`
   - Admin: `admin@jansetu.in`

## Run Server

From `backend/`:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## Run Tests

From repo root:
```bash
pytest backend/tests/test_jansetu.py -v
```
