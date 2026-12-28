import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agents.predictive import run_scheduled_sla_check
from app.config import get_settings
from app.database import SessionLocal, engine, ensure_schema_and_rls
from app.routers import auth, chat, citizen, data, internal, officer


async def _sla_scheduler_loop(interval_seconds: int) -> None:
    while True:
        await asyncio.sleep(interval_seconds)
        db = SessionLocal()
        try:
            run_scheduled_sla_check(db)
        except Exception:
            db.rollback()
        finally:
            db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_schema_and_rls(engine)
    settings = get_settings()
    scheduler_task = None
    if not os.getenv("PYTEST_CURRENT_TEST") and settings.SLA_CHECK_INTERVAL_SECONDS > 0:
        scheduler_task = asyncio.create_task(
            _sla_scheduler_loop(settings.SLA_CHECK_INTERVAL_SECONDS)
        )
    try:
        yield
    finally:
        if scheduler_task is not None:
            scheduler_task.cancel()
            try:
                await scheduler_task
            except asyncio.CancelledError:
                pass


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="JanSetu AI Backend",
        version="1.0.0",
        description="Civic Grievance Redressal Backend (Team Trident, HackFusion 4.0)",
        lifespan=lifespan,
    )

    origins = settings.cors_origins_list
    if origins == ["*"]:
        app.add_middleware(
            CORSMiddleware,
            allow_origin_regex=".*",
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    else:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.include_router(auth.router)
    app.include_router(data.router)
    app.include_router(citizen.router)
    app.include_router(officer.router)
    app.include_router(internal.router)
    app.include_router(chat.router)
    return app


app = create_app()
