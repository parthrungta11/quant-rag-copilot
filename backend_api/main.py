"""Isolated FastAPI application entrypoint for Quant RAG Copilot."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend_api.routes.copilot import router as copilot_router
from backend_api.routes.factors import router as factors_router
from backend_api.routes.predict import router as predict_router
from backend_api.routes.research import router as research_router
from backend_api.schemas import HealthResponse
from src.rag.copilot import QuantFilingCopilot
from src.rag.vector_store import DEFAULT_QDRANT_PATH, LocalBGEEmbedder


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared QuantFilingCopilot once and close cleanly on shutdown."""
    embedder = LocalBGEEmbedder()
    copilot = QuantFilingCopilot(db_path=DEFAULT_QDRANT_PATH, embedder=embedder)
    app.state.copilot = copilot
    try:
        yield
    finally:
        copilot.close()


app = FastAPI(
    title="Quant RAG Copilot API",
    version="1.0.0",
    description="Segregated FastAPI layer wrapping Quant RAG Copilot core modules.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse, tags=["health"])
def health_check() -> HealthResponse:
    """Return API and Qdrant store readiness status."""
    copilot = getattr(app.state, "copilot", None)
    in_memory = False
    points = None
    if copilot is not None and getattr(copilot, "vector_store", None) is not None:
        in_memory = bool(getattr(copilot.vector_store, "is_in_memory_fallback", False))
        try:
            points = int(copilot.vector_store.count())
        except Exception:
            points = None

    return HealthResponse(
        status="ok",
        tier2_cutoff_date="2025-08-10",
        qdrant_in_memory_fallback=in_memory,
        qdrant_points=points,
    )


app.include_router(predict_router, prefix="/api")
app.include_router(copilot_router, prefix="/api")
app.include_router(factors_router, prefix="/api")
app.include_router(research_router, prefix="/api")
