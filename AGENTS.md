# JanSetu AI: rules for every coding tool (Team Trident, HackFusion 4.0)

## Ownership
- Antigravity edits only `backend/`. Codex edits only `frontend/`.
- `API_CONTRACT.md` changes only when a human approves it, in its own commit.

## Stack (do not add to it)
React + Vite + Tailwind | FastAPI | Supabase PostgreSQL + pgvector | Gemini | Groq Whisper | Langfuse | plain Python orchestrator

## Models (read from env, never hard-code)
- GEMINI_MODEL=gemini-3.8-flash (confirm it works with our key before use)
- EMBEDDING_MODEL=gemini-embedding-2, output dimension 768
- Do NOT use text-embedding-004 (shut down) or gemini-2.5-flash (deprecated)

## Six agents
1 Intake, 2 Policy, 3 RAG, 4 Duplicate, 5 Predictive, 6 Action.
Run order after citizen confirms: RAG -> Duplicate -> Policy -> Predictive -> Action.

## Safety invariants (each needs a test)
1. AI never closes or resolves a case flagged sensitive or identity_hiding.
2. AI never rejects a grievance or decides legal liability.
3. Flags, SLA, department and assignee come from the database, never from code or the client.
4. A separate safety screen (keywords + LLM) runs on the raw text. If it suspects a sensitive issue,
   the case goes to human review even when the chosen category is not sensitive.
5. Auto-resolve only if: category auto_resolution_allowed=true, not sensitive, not identity_hiding,
   safety screen clear, confidence >= CONFIDENCE_THRESHOLD (default 0.80).
6. Never claim a physical problem was fixed. Citizen can confirm or dispute every resolution.
7. Duplicates are only SUGGESTED; an officer confirms. Every grievance keeps its own ID.
8. No name, phone or exact address in Langfuse.
9. Every AI action writes an AI_SYSTEM log: model, confidence, timestamp, reasoning.

## Code rules
- No fake metrics or hard-coded demo results. Judging uses unseen scenarios.
- Secrets only in `.env`. Commit after each working step.
