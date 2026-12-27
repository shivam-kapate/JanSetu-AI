import math
from typing import Sequence

from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import GrievanceHistory
from app.schemas import RagAgentOutput, RagEvidenceItem
from app.services.llm import AIServiceError, embed_query


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def run_rag_agent(
    db: Session,
    *,
    query_text: str,
    top_k: int = 3,
) -> tuple[RagAgentOutput, list[float] | None]:
    """Agent 3: RAG — retrieve top 3 similar historical cases as evidence only."""
    settings = get_settings()
    try:
        query_vec = embed_query(query_text)
    except AIServiceError as exc:
        return (
            RagAgentOutput(
                evidence=[],
                reasoning=f"Embedding failed during RAG: {exc}",
                model_used=settings.EMBEDDING_MODEL,
                ai_failed=True,
            ),
            None,
        )

    evidence: list[RagEvidenceItem] = []
    is_postgres = db.bind is not None and db.bind.dialect.name == "postgresql"

    if is_postgres:
        distance_col = GrievanceHistory.embedding.cosine_distance(query_vec).label("distance")
        rows = (
            db.query(GrievanceHistory, distance_col)
            .filter(GrievanceHistory.embedding.is_not(None))
            .order_by(distance_col.asc())
            .limit(top_k)
            .all()
        )
        for row, dist in rows:
            sim = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
            evidence.append(
                RagEvidenceItem(
                    case_id=row.grievance_id,
                    similarity=sim,
                    resolution_text=row.resolution_text,
                )
            )
    else:
        rows = (
            db.query(GrievanceHistory)
            .filter(GrievanceHistory.embedding.is_not(None))
            .all()
        )
        scored = []
        for row in rows:
            sim = _cosine_similarity(query_vec, list(row.embedding))
            scored.append((sim, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        for sim, row in scored[:top_k]:
            evidence.append(
                RagEvidenceItem(
                    case_id=row.grievance_id,
                    similarity=round(sim, 4),
                    resolution_text=row.resolution_text,
                )
            )

    return (
        RagAgentOutput(
            evidence=evidence,
            reasoning=f"Retrieved {len(evidence)} similar historical cases via pgvector cosine similarity (evidence only).",
            model_used=settings.EMBEDDING_MODEL,
            ai_failed=False,
        ),
        query_vec,
    )
