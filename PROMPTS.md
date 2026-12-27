# Prompts (ek time pe ek; test pass hone ke baad hi agla)

## Antigravity (backend)

### B1: skeleton + data
Read AGENTS.md, API_CONTRACT.md and datasets/. Edit only backend/.
First print the real CSV columns, row counts, NULL counts and which categories have
auto_resolution_allowed=true. Stop and tell me if anything differs from the docs.
Then build FastAPI, Supabase models with pgvector, an idempotent seed script
(empty resolution fields become NULL), JWT auth with 3 demo users, /health and the data endpoints.

### B2: one full flow
Build text intake draft -> confirm -> Policy -> Action (assign, work order, mock webhook,
notification, AI_SYSTEM log) -> Langfuse trace. Include the safety screen.
Add pytest tests: routine case, sensitive case, client tampering cannot bypass policy.

### B3: intelligence
Add RAG (embed history once in batches, skip rows already embedded), duplicate suggestions
(live grievances, same taluka/locality, 7 days, threshold in env), priority and SLA risk.

### B4: rest
Voice via Groq Whisper, officer endpoints, confirm/dispute, redaction, webhook retry,
scheduled SLA check, public trace URL. Run all tests.

## Codex (frontend)

### F1
Read AGENTS.md and API_CONTRACT.md. Edit only frontend/. React + Vite + Tailwind.
Login, role routing, one src/api/client.js matching the contract, mock mode via VITE_USE_MOCK.

### F2
Citizen portal: chat, mr/hi/en switch, mic recording, draft card with edit and confirm,
my grievances, tracker, confirm and dispute, notifications.

### F3
Officer/Admin: queue (summary, sentiment, confidence, policy reason), detail with RAG evidence,
duplicate groups, SLA alerts, audit log, trace link, "AI output is a recommendation" note.
No invented statistics.
