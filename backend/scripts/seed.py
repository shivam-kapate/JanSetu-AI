"""Idempotent seed script for JanSetu AI PostgreSQL + pgvector database."""

import argparse
import csv
import sys
import uuid
from datetime import date
from pathlib import Path

from sqlalchemy.orm import Session

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
DATASETS_DIR = REPO_ROOT / "datasets"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.auth import hash_password
from app.database import SessionLocal, engine, ensure_schema_and_rls
from app.models import Category, Department, GrievanceHistory, User
from app.services.llm import embed_texts


def _parse_bool(val: str | None) -> bool:
    return str(val or "").strip().lower() in ("true", "1", "yes")


def _clean_text(val: str | None) -> str | None:
    s = (val or "").strip()
    return s if s else None


def _parse_date(val: str | None) -> date | None:
    s = _clean_text(val)
    return date.fromisoformat(s) if s else None


def seed_departments(db: Session) -> int:
    path = DATASETS_DIR / "department_directory.csv"
    count = 0
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            dept = Department(
                department_id=row["department_id"].strip(),
                department_name=row["department_name"].strip(),
                service_scope=row["service_scope"].strip(),
                jurisdiction_type=row["jurisdiction_type"].strip(),
                jurisdiction_mapping=row["jurisdiction_mapping"].strip(),
                contact_email_demo=row["contact_email_demo"].strip(),
                contact_channel=row["contact_channel"].strip(),
                mock_webhook_id=row["mock_webhook_id"].strip(),
                is_real_contact=_parse_bool(row["is_real_contact"]),
                notes=row["notes"].strip(),
            )
            db.merge(dept)
            count += 1
    db.commit()
    return count


def seed_categories(db: Session) -> int:
    path = DATASETS_DIR / "grievance_category_master.csv"
    count = 0
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cat = Category(
                category_id=row["category_id"].strip(),
                category=row["category"].strip(),
                subcategory=row["subcategory"].strip(),
                responsible_department_id=row["responsible_department_id"].strip(),
                responsible_department=row["responsible_department"].strip(),
                default_assignee=row["default_assignee"].strip(),
                sla_days=int(row["sla_days"]),
                sensitive=_parse_bool(row["sensitive"]),
                identity_hiding=_parse_bool(row["identity_hiding"]),
                default_priority=row["default_priority"].strip(),
                auto_resolution_allowed=_parse_bool(row["auto_resolution_allowed"]),
                policy_note=row["policy_note"].strip(),
            )
            db.merge(cat)
            count += 1
    db.commit()
    return count


def seed_history(db: Session) -> int:
    path = DATASETS_DIR / "mock_grievance_history.csv"
    existing_ids = {
        r[0] for r in db.query(GrievanceHistory.grievance_id).all()
    }
    inserted = 0
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gid = row["grievance_id"].strip()
            if gid in existing_ids:
                continue
            item = GrievanceHistory(
                grievance_id=gid,
                complaint_text=row["complaint_text"].strip(),
                category_id=row["category_id"].strip(),
                category=row["category"].strip(),
                subcategory=row["subcategory"].strip(),
                department_id=row["department_id"].strip(),
                broad_location_taluka=row["broad_location_taluka"].strip(),
                broad_location_locality=row["broad_location_locality"].strip(),
                submission_date=date.fromisoformat(row["submission_date"].strip()),
                resolution_date=_parse_date(row["resolution_date"]),
                status=row["status"].strip(),
                resolution_text=_clean_text(row["resolution_text"]),
                citizen_feedback=_clean_text(row["citizen_feedback"]),
                priority=row["priority"].strip(),
                sla_days=int(row["sla_days"]),
                sensitive=_parse_bool(row["sensitive"]),
                identity_hiding=_parse_bool(row["identity_hiding"]),
                resolution_actor=row["resolution_actor"].strip(),
                ai_auto_closed=_parse_bool(row["ai_auto_closed"]),
                data_origin=row["data_origin"].strip(),
            )
            db.add(item)
            inserted += 1
    db.commit()
    return inserted


def seed_demo_users(db: Session) -> int:
    demos = [
        {
            "name": "Demo Citizen",
            "email": "citizen@jansetu.in",
            "role": "citizen",
            "department_id": None,
            "contact": "+91-9000000001",
        },
        {
            "name": "Demo PWD Officer",
            "email": "officer@jansetu.in",
            "role": "officer",
            "department_id": "D001",
            "contact": "+91-9000000002",
        },
        {
            "name": "Demo Admin",
            "email": "admin@jansetu.in",
            "role": "admin",
            "department_id": None,
            "contact": "+91-9000000003",
        },
    ]
    created = 0
    for item in demos:
        user = db.query(User).filter(User.email == item["email"]).first()
        if user is None:
            db.add(
                User(
                    id=str(uuid.uuid4()),
                    name=item["name"],
                    email=item["email"],
                    password_hash=hash_password("password123"),
                    role=item["role"],
                    department_id=item["department_id"],
                    contact=item["contact"],
                )
            )
            created += 1
    db.commit()
    return created


def embed_missing_history(db: Session, batch_size: int = 40) -> int:
    """Embed grievance_history rows once in batches, skipping rows already embedded."""
    rows = (
        db.query(GrievanceHistory)
        .filter(GrievanceHistory.embedding.is_(None))
        .order_by(GrievanceHistory.grievance_id.asc())
        .all()
    )
    if not rows:
        print("History embeddings: 0 remaining (all already embedded).")
        return 0

    total = len(rows)
    embedded = 0
    for i in range(0, total, batch_size):
        chunk = rows[i : i + batch_size]
        texts = [
            f"{r.complaint_text} | Category: {r.category} - {r.subcategory} | "
            f"Taluka: {r.broad_location_taluka} | Locality: {r.broad_location_locality}"
            for r in chunk
        ]
        vectors = embed_texts(texts, batch_size=len(texts))
        for row, vec in zip(chunk, vectors):
            row.embedding = vec
        db.commit()
        embedded += len(chunk)
        print(f"Embedded {embedded}/{total} history rows...", flush=True)
    return embedded


def run_seed(skip_embeddings: bool = False) -> None:
    print("Ensuring schema, pgvector extension, and RLS...")
    ensure_schema_and_rls(engine)
    db = SessionLocal()
    try:
        d_count = seed_departments(db)
        c_count = seed_categories(db)
        h_inserted = seed_history(db)
        u_created = seed_demo_users(db)
        total_hist = db.query(GrievanceHistory).count()
        print(
            f"Seeded departments={d_count}, categories={c_count}, "
            f"history_inserted={h_inserted} (total={total_hist}), demo_users_created={u_created}"
        )
        if not skip_embeddings:
            emb_count = embed_missing_history(db)
            print(f"Newly embedded history rows: {emb_count}")
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed JanSetu AI database")
    parser.add_argument("--skip-embeddings", action="store_true", help="Skip Gemini embedding step")
    args = parser.parse_args()
    run_seed(skip_embeddings=args.skip_embeddings)
