import logging
import math
import uuid
from datetime import datetime, timedelta, timezone
from typing import Sequence

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Grievance, IncidentGroup
from app.schemas import DuplicateAgentOutput


logger = logging.getLogger(__name__)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _norm(value: str | None) -> str:
    return (value or "").strip().lower()


def run_duplicate_agent(
    db: Session,
    *,
    query_embedding: list[float] | None,
    category_id: str,
    category_name: str,
    taluka: str | None,
    locality: str | None,
    exclude_grievance_id: str | None = None,
) -> DuplicateAgentOutput:
    """
    Agent 4: Duplicate — check live non-closed complaints matching similarity + taluka/locality + 7-day window.
    Safety Invariant 7: Duplicates are only SUGGESTED; an officer confirms. Every grievance keeps its own ID.
    """
    settings = get_settings()
    if query_embedding is None:
        return DuplicateAgentOutput(
            is_duplicate_suggested=False,
            reasoning="Skipped duplicate similarity search because embedding was unavailable.",
            model_used=settings.EMBEDDING_MODEL,
            ai_failed=True,
        )

    cutoff = datetime.now(timezone.utc) - timedelta(days=settings.DUPLICATE_WINDOW_DAYS)
    q = db.query(Grievance).filter(
        Grievance.created_at >= cutoff,
        Grievance.status != "CLOSED",
        Grievance.embedding.is_not(None),
    )
    if exclude_grievance_id:
        q = q.filter(Grievance.id != exclude_grievance_id)

    norm_taluka = _norm(taluka)
    norm_locality = _norm(locality)

    location_filters = []
    if norm_taluka:
        location_filters.append(func.lower(Grievance.taluka) == norm_taluka)
    if norm_locality:
        location_filters.append(func.lower(Grievance.locality) == norm_locality)
    if location_filters:
        q = q.filter(or_(*location_filters))

    candidates = q.all()
    if norm_taluka and norm_locality:
        # When both records carry locality, prefer matching locality; otherwise match taluka.
        candidates = [
            c
            for c in candidates
            if (
                (_norm(c.locality) == norm_locality)
                or ((not _norm(c.locality)) and _norm(c.taluka) == norm_taluka)
            )
        ]

    if not candidates:
        return DuplicateAgentOutput(
            is_duplicate_suggested=False,
            reasoning=(
                f"No live grievances found in taluka='{taluka}' locality='{locality}' "
                f"within {settings.DUPLICATE_WINDOW_DAYS} days."
            ),
            model_used=settings.EMBEDDING_MODEL,
            ai_failed=False,
        )

    matches: list[tuple[float, Grievance]] = []
    for cand in candidates:
        sim = _cosine_similarity(query_embedding, list(cand.embedding))
        if sim >= settings.DUPLICATE_SIMILARITY_THRESHOLD:
            matches.append((sim, cand))

    if not matches:
        best_sim = max(_cosine_similarity(query_embedding, list(c.embedding)) for c in candidates)
        return DuplicateAgentOutput(
            is_duplicate_suggested=False,
            max_similarity=round(best_sim, 4),
            reasoning=(
                f"Checked {len(candidates)} recent local grievances; max similarity {best_sim:.3f} "
                f"< threshold {settings.DUPLICATE_SIMILARITY_THRESHOLD:.2f}."
            ),
            model_used=settings.EMBEDDING_MODEL,
            ai_failed=False,
        )

    matches.sort(key=lambda item: item[0], reverse=True)
    max_sim = round(matches[0][0], 4)
    matched_ids = [m[1].id for m in matches]

    existing_group_id = next((m[1].incident_group_id for m in matches if m[1].incident_group_id), None)
    if existing_group_id:
        group = db.query(IncidentGroup).filter(IncidentGroup.group_id == existing_group_id).first()
        if group is not None:
            if group.similarity_score is None or max_sim > group.similarity_score:
                group.similarity_score = max_sim
            db.flush()
            return DuplicateAgentOutput(
                is_duplicate_suggested=True,
                incident_group_id=group.group_id,
                matched_grievance_ids=matched_ids,
                max_similarity=max_sim,
                reasoning=(
                    f"Suggested grouping with existing incident group {group.group_id} "
                    f"(similarity={max_sim:.3f}, status={group.status}; never auto-merged)."
                ),
                model_used=settings.EMBEDDING_MODEL,
                ai_failed=False,
            )

    new_group = IncidentGroup(
        group_id=f"INC-{uuid.uuid4().hex[:10].upper()}",
        title=f"{category_name} cluster in {locality or taluka or 'local area'}",
        category_id=category_id,
        taluka=taluka,
        locality=locality,
        status="SUGGESTED",
        similarity_score=max_sim,
        primary_grievance_id=matches[0][1].id,
    )
    db.add(new_group)
    db.flush()

    for _, cand in matches:
        if not cand.incident_group_id:
            cand.incident_group_id = new_group.group_id
    db.flush()

    return DuplicateAgentOutput(
        is_duplicate_suggested=True,
        incident_group_id=new_group.group_id,
        matched_grievance_ids=matched_ids,
        max_similarity=max_sim,
        reasoning=(
            f"Created SUGGESTED incident group {new_group.group_id} with {len(matched_ids)} live match(es) "
            f"(max_similarity={max_sim:.3f}, {settings.DUPLICATE_WINDOW_DAYS}-day window). Officer confirmation required."
        ),
        model_used=settings.EMBEDDING_MODEL,
        ai_failed=False,
    )
