"""
PowerMind — FastAPI Server
Application factory with CORS, lifespan, and route registration.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config.settings import get_settings, setup_logging
from api.routes import router
from auth.auth_routes import auth_router
from database import init_db, SessionLocal
from database.cleanup import cleanup_expired_documents

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    setup_logging()
    settings = get_settings()
    logger.info("PowerMind starting up...")

    # 1. Initialize database tables
    init_db()

    # 2. Run expired document cleanup
    db = SessionLocal()
    try:
        cleanup_expired_documents(db)
    finally:
        db.close()

    # Pipelines are now initialized dynamically per-user in routes.py
    # 4. Create upload directories
    os.makedirs("uploads", exist_ok=True)

    logger.info("PowerMind ready — http://%s:%d", settings.api.host, settings.api.port)
    yield
    logger.info("PowerMind shutting down...")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="PowerMind RAG API",
        description="Production-grade RAG pipeline with hybrid search and 3-level confidence scoring.",
        version="2.0.0",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register auth routes (no auth required)
    app.include_router(auth_router)

    # Register main routes
    app.include_router(router, prefix="/api/v1")
    app.include_router(router)  # For frontend integration endpoints at root

    # Serve static frontend
    os.makedirs("frontend", exist_ok=True)
    app.mount("/static", StaticFiles(directory="frontend"), name="static")

    return app


app = create_app()
