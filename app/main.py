"""
app/main.py
───────────
FastAPI application entry point.

Endpoints:
  POST /query          — main clinical Q&A endpoint
  GET  /health         — liveness check
  GET  /patients       — list all ingested MRD numbers
  GET  /patients/{mrd} — patient summary (demographics + doc types)

Error handling covers all specified failure modes:
  • Invalid MRD
  • Empty query
  • No retrieval match
  • LLM timeout
  • Unsupported question types
  • Internal errors
"""

from __future__ import annotations

import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import ValidationError

from app.config import settings
from app.schemas import (
    QueryRequest,
    QueryResponse,
    ErrorResponse,
    ErrorCode,
    ConfidenceLevel,
)
from app import database as db
from app import vector_store as vs
from app.retriever import retrieve
from app.context_builder import build_context
from app.llm import generate_answer, preload_model


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    On startup:
      1. Ensure SQLite schema exists.
      2. Pre-load embedding model into memory.
      3. Pre-load LLM into memory (comment out if memory is tight — it will lazy-load).
    """
    logger.info("=== Medical NLP Chatbot starting up ===")

    # Ensure DB is initialised
    db.init_db()
    logger.info("SQLite ready.")

    # Pre-load embedding model (fast — ~500ms)
    vs.get_embedding_model()
    logger.info("Embedding model ready.")

    # Pre-load LLM (slow — 30s–3min depending on model/hardware)
    # Comment the line below if you want faster startup and are OK with first-request latency.
    preload_model()

    logger.info("=== All services ready. Accepting requests. ===")
    yield
    logger.info("=== Shutting down. ===")


# ── App instance ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Medical NLP Chatbot API",
    description=(
        "Clinical Q&A API powered by hybrid SQL + vector retrieval "
        "and a local LLM. Answers questions about patient records."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _error(code: ErrorCode, message: str, mrd: str = None, http_status: int = 400) -> JSONResponse:
    return JSONResponse(
        status_code=http_status,
        content=ErrorResponse(error_code=code, message=message, mrd_number=mrd).model_dump(),
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """Liveness probe — returns 200 if the service is running."""
    return {
        "status": "ok",
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
    }


@app.get("/patients", tags=["Patients"])
async def list_patients():
    """Return all ingested MRD numbers."""
    with db.get_connection() as conn:
        rows = conn.execute(
            "SELECT DISTINCT mrd_number FROM patient_records ORDER BY mrd_number;"
        ).fetchall()
    return {"patients": [r["mrd_number"] for r in rows]}


@app.get("/patients/{mrd_number}", tags=["Patients"])
async def patient_summary(mrd_number: str):
    """Return demographics + document type breakdown for a patient."""
    mrd_number = mrd_number.strip()

    if not db.mrd_exists(mrd_number):
        return _error(
            ErrorCode.INVALID_MRD,
            f"No records found for MRD: {mrd_number}",
            mrd=mrd_number,
            http_status=404,
        )

    demo     = db.get_patient_demographics(mrd_number)
    doc_types = db.get_document_types(mrd_number)
    doctors  = db.get_doctors(mrd_number)
    visits   = db.get_visit_summary(mrd_number)

    return {
        "mrd_number":   mrd_number,
        "demographics": demo,
        "document_types": doc_types,
        "doctors":      doctors,
        "visit_summary": visits,
    }


@app.post(
    "/query",
    response_model=QueryResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Bad request"},
        404: {"model": ErrorResponse, "description": "MRD not found"},
        408: {"model": ErrorResponse, "description": "LLM timeout"},
        422: {"model": ErrorResponse, "description": "Validation error"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
    tags=["Query"],
)
async def query_patient(request: QueryRequest):
    """
    Main clinical Q&A endpoint.

    Submit a natural language question about a patient identified by MRD number.
    Returns a clinically-toned answer grounded strictly in the patient's documents.
    """
    mrd    = request.mrd_number.strip()
    query  = request.query.strip()

    # ── 1. Validate MRD exists ────────────────────────────────────────────
    if not db.mrd_exists(mrd):
        return _error(
            ErrorCode.INVALID_MRD,
            f"No patient records found for MRD number: {mrd}. "
            "Please verify the MRD number and ensure patient data has been ingested.",
            mrd=mrd,
            http_status=404,
        )

    # ── 2. Validate vector store is ready ─────────────────────────────────
    if not vs.collection_exists(mrd):
        return _error(
            ErrorCode.NO_RETRIEVAL_MATCH,
            f"Patient records for MRD {mrd} exist in the database but have not been "
            "indexed for semantic search. Please run the ingestion script.",
            mrd=mrd,
            http_status=503,
        )

    # ── 3. Retrieve context ───────────────────────────────────────────────
    try:
        retrieval_result = retrieve(mrd, query)
    except Exception as e:
        logger.error(f"Retrieval error: {e}\n{traceback.format_exc()}")
        return _error(
            ErrorCode.INTERNAL_ERROR,
            "An error occurred during document retrieval. Please try again.",
            mrd=mrd,
            http_status=500,
        )

    # ── 4. Check if any context was found ─────────────────────────────────
    has_vector_results = bool(retrieval_result.chunks)
    has_sql_results    = bool(
        retrieval_result.sql_metadata and retrieval_result.sql_metadata.get("context")
    )

    if not has_vector_results and not has_sql_results:
        return _error(
            ErrorCode.NO_RETRIEVAL_MATCH,
            "No relevant documents found for this query. "
            "The patient's records may not contain information related to your question.",
            mrd=mrd,
            http_status=200,   # not an error per se — just no match
        )

    # ── 5. Build context ──────────────────────────────────────────────────
    context, sources = build_context(retrieval_result)

    # ── 6. Generate answer ────────────────────────────────────────────────
    vector_scores = [c.score for c in retrieval_result.chunks]

    try:
        answer, confidence = await generate_answer(
            query=query,
            context=context,
            vector_scores=vector_scores,
        )
    except TimeoutError:
        return _error(
            ErrorCode.LLM_TIMEOUT,
            f"The language model did not respond within {settings.llm_timeout_seconds} seconds. "
            "Please try a simpler query or try again.",
            mrd=mrd,
            http_status=408,
        )
    except Exception as e:
        logger.error(f"LLM error: {e}\n{traceback.format_exc()}")
        return _error(
            ErrorCode.LLM_ERROR,
            "The language model encountered an error while generating the answer.",
            mrd=mrd,
            http_status=500,
        )

    # ── 7. Return response ────────────────────────────────────────────────
    logger.info(
        f"Query complete | MRD={mrd} | Confidence={confidence} "
        f"| Sources={sources} | Answer[:80]='{answer[:80]}'"
    )

    return QueryResponse(
        mrd_number=mrd,
        answer=answer,
        confidence=confidence,
        sources_used=sources,
    )


# ── Global exception handler ──────────────────────────────────────────────────

@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError):
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            error_code=ErrorCode.EMPTY_QUERY,
            message=str(exc),
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}\n{traceback.format_exc()}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error_code=ErrorCode.INTERNAL_ERROR,
            message="An unexpected error occurred.",
        ).model_dump(),
    )
