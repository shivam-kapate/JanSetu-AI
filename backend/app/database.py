from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


def get_engine() -> Engine:
    settings = get_settings()
    if settings.DATABASE_URL.startswith("sqlite"):
        return create_engine(
            settings.DATABASE_URL,
            pool_pre_ping=True,
            connect_args={"check_same_thread": False},
        )
    return create_engine(
        settings.DATABASE_URL,
        pool_pre_ping=True,
        pool_recycle=300,
        pool_size=5,
        max_overflow=10,
    )


engine = get_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def ensure_schema_and_rls(target_engine: Engine | None = None) -> None:
    """Create pgvector extension, tables, vector indexes, and enable RLS on all tables."""
    eng = target_engine or engine
    is_postgres = eng.dialect.name == "postgresql"

    if is_postgres:
        with eng.connect() as conn:
            existing = conn.execute(
                text(
                    "SELECT count(*) FROM pg_tables WHERE schemaname = 'public' "
                    "AND tablename = ANY(:names)"
                ),
                {"names": list(Base.metadata.tables.keys())},
            ).scalar()
            if existing == len(Base.metadata.tables):
                return

    if is_postgres:
        with eng.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))

    Base.metadata.create_all(bind=eng)

    if is_postgres:
        with eng.begin() as conn:
            for table_name in Base.metadata.tables.keys():
                conn.execute(text(f'ALTER TABLE "{table_name}" ENABLE ROW LEVEL SECURITY;'))
                conn.execute(
                    text(
                        f"""
                        DO $$
                        BEGIN
                            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
                                REVOKE ALL ON TABLE "{table_name}" FROM anon;
                            END IF;
                            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
                                REVOKE ALL ON TABLE "{table_name}" FROM authenticated;
                            END IF;
                        END
                        $$;
                        """
                    )
                )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_grievance_history_embedding "
                    "ON grievance_history USING hnsw (embedding vector_cosine_ops);"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_grievances_embedding "
                    "ON grievances USING hnsw (embedding vector_cosine_ops);"
                )
            )
