import logging
import math
from typing import Sequence

from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import GrievanceHistory
from app.schemas import RagAgentOutput, RagEvidenceItem
from app.services.llm import AIServiceError, EmbeddingError, get_embedding


logger = logging.getLogger(__name__)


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
        query_vec = get_embedding(query_text)
    except (EmbeddingError, AIServiceError) as exc:
        logger.warning("RAG embedding failed: %s", exc)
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
    matched_rows: list[GrievanceHistory] = []

    try:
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
                matched_rows.append(row)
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
            scored = [
                (_cosine_similarity(query_vec, list(row.embedding)), row) for row in rows
            ]
            scored.sort(key=lambda item: item[0], reverse=True)
            for sim, row in scored[:top_k]:
                matched_rows.append(row)
                evidence.append(
                    RagEvidenceItem(
                        case_id=row.grievance_id,
                        similarity=round(sim, 4),
                        resolution_text=row.resolution_text,
                    )
                )
    except Exception as exc:
        logger.warning("RAG vector query failed: %s", exc)
        return (
            RagAgentOutput(
                evidence=[],
                reasoning=f"RAG vector query failed: {exc}",
                model_used=settings.EMBEDDING_MODEL,
                ai_failed=True,
            ),
            query_vec,
        )

    res_days = [
        (r.resolution_date - r.submission_date).days
        for r in matched_rows
        if r.resolution_date is not None and r.submission_date is not None
    ]
    avg_days = round(sum(res_days) / len(res_days), 2) if res_days else None
    res_rate = (
        round(
            sum(1 for r in matched_rows if r.status in ("Resolved", "Closed")) / len(matched_rows),
            4,
        )
        if matched_rows
        else None
    )

    return (
        RagAgentOutput(
            evidence=evidence,
            avg_historical_resolution_days=avg_days,
            historical_resolution_rate=res_rate,
            reasoning=(
                f"Retrieved {len(evidence)} similar historical cases via pgvector cosine similarity "
                f"(evidence only; avg_resolution_days={avg_days})."
            ),
            model_used=settings.EMBEDDING_MODEL,
            ai_failed=False,
        ),
        query_vec,
    )
