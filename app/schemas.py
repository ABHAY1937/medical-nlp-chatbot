"""
app/schemas.py
──────────────
All Pydantic models used for request validation, response serialisation,
and internal data transfer objects (DTOs).
"""

from __future__ import annotations

from enum import Enum
from typing import Optional, List
from pydantic import BaseModel, Field, field_validator


# ── Enums ─────────────────────────────────────────────────────────────────────

class ConfidenceLevel(str, Enum):
    HIGH   = "High"
    MEDIUM = "Medium"
    LOW    = "Low"
    NONE   = "None"


class ErrorCode(str, Enum):
    INVALID_MRD          = "INVALID_MRD"
    EMPTY_QUERY          = "EMPTY_QUERY"
    UNSUPPORTED_QUESTION = "UNSUPPORTED_QUESTION"
    NO_RETRIEVAL_MATCH   = "NO_RETRIEVAL_MATCH"
    LLM_TIMEOUT          = "LLM_TIMEOUT"
    LLM_ERROR            = "LLM_ERROR"
    UNSUPPORTED_DOC_TYPE = "UNSUPPORTED_DOC_TYPE"
    INTERNAL_ERROR       = "INTERNAL_ERROR"


# ── Request ───────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    mrd_number: str = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Patient MRD number (e.g. '10109')",
        examples=["10109"],
    )
    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Clinical question about the patient",
        examples=["What medications was the patient discharged with?"],
    )

    @field_validator("mrd_number")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Query cannot be empty or whitespace only.")
        return v


# ── Successful response ───────────────────────────────────────────────────────

class QueryResponse(BaseModel):
    mrd_number: str
    answer: str
    confidence: ConfidenceLevel
    sources_used: List[str] = Field(
        default_factory=list,
        description="Document types that contributed to the answer",
    )


# ── Error response ────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    error_code: ErrorCode
    message: str
    mrd_number: Optional[str] = None


# ── Internal DTOs ─────────────────────────────────────────────────────────────

class PatientRecord(BaseModel):
    """Represents a single row from the patient JSON / SQLite table."""
    patient_id: int
    mrd_number: str
    patient_name: str
    dob: Optional[str]
    gender: Optional[str]
    patient_category: Optional[str]
    visit_id: str
    visit_type: Optional[str]
    visit_code: Optional[str]
    adm_date: Optional[str]
    dschg_date: Optional[str]
    document_type: str
    form_name: str
    description: str
    doctor_name: Optional[str]
    doctor_speciality: Optional[str]
    number: Optional[int]


class RetrievedChunk(BaseModel):
    """A chunk of text retrieved from vector or SQL search."""
    text: str
    document_type: str
    form_name: str
    visit_date: Optional[str]
    mrd_number: str
    score: float = 0.0          # cosine similarity (vector) or 1.0 (SQL exact)
    source: str = "vector"      # "vector" | "sql"


class RetrievalResult(BaseModel):
    chunks: List[RetrievedChunk] = Field(default_factory=list)
    sql_metadata: Optional[dict] = None   # for structured answers (counts, dates)
