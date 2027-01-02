"""FastAPI application entry point. Run from backend/: uvicorn app.main:app --reload"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import logging

from app.api.v1 import checklist, documents, financials, health, offer, risks
from app.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

settings = get_settings()

app = FastAPI(title=settings.app_name, version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api/v1")
app.include_router(documents.router, prefix="/api/v1")
app.include_router(financials.router, prefix="/api/v1")
app.include_router(offer.router, prefix="/api/v1")
app.include_router(checklist.router, prefix="/api/v1")
app.include_router(risks.router, prefix="/api/v1")
