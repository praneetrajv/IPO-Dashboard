"""Health-check endpoints."""
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database.session import get_db

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict:
    """Liveness: the API process is up."""
    return {"status": "ok"}


@router.get("/health/db")
def health_db(db: Session = Depends(get_db)) -> dict:
    """Readiness: the database is reachable and pgvector is installed."""
    try:
        version = db.execute(text("SELECT version()")).scalar_one()
        pgvector = db.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
    except SQLAlchemyError as exc:
        return {"status": "error", "database": "unreachable", "detail": type(exc).__name__}
    return {
        "status": "ok" if pgvector else "degraded",
        "database": version.split(",")[0],
        "pgvector": pgvector,
    }
