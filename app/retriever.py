"""
app/retriever.py
────────────────
Hybrid retrieval engine — combines SQL structured queries with vector RAG.

Query Classification
─────────────────────
Before retrieval, we classify the incoming query into one of:
  • STRUCTURED  — answered from SQL metadata (counts, dates, demographics, doc list)
  • SEMANTIC    — requires clinical text search (medications, diagnoses, findings)
  • HYBRID      — both (e.g. "What did the cardiologist prescribe in 2024?")

This avoids sending every query to the LLM and allows precise answers
for structured questions (e.g. "How many visits?") without RAG.
"""

from __future__ import annotations

import re
from enum import Enum, auto
from typing import List, Dict, Any, Tuple, Optional

from loguru import logger

from app.schemas import RetrievedChunk, RetrievalResult
from app import database as db
from app import vector_store as vs
from app.config import settings


# ── Query Intent Classification ───────────────────────────────────────────────

class QueryIntent(Enum):
    STRUCTURED  = auto()   # Pure SQL answer
    SEMANTIC    = auto()   # Pure vector RAG
    HYBRID      = auto()   # Both sources needed


# Keywords that signal a structured / metadata question
_STRUCTURED_PATTERNS = [
    r"\b(how many|count|total|number of)\b",
    r"\b(date|when|admission)\b",
    r"\b(who is|who was|which doctor|attending|specialist)\b",
    r"\b(name|age|dob|date of birth|gender|sex|category)\b",
    r"\b(what type|which type|list (all|the) document)\b",
    r"\b(last visit|first visit|recent visit|number of visits|how many visits)\b",
    r"\b(what documents|which documents|list of documents)\b",
]

# Keywords that indicate clinical text is required
_SEMANTIC_PATTERNS = [
    r"\b(medic(ation|ine)|drug|prescri(bed|ption)|tablet|syrup|capsule|dose|mg|given)\b",
    r"\b(diagnos(is|ed)|condition|disease|complaint|symptom|finding)\b",
    r"\b(treatment|therapy|procedure|surgery|operation|operated)\b",
    r"\b(report|result|radiology|ultrasound|mammograph|xray|x-ray|scan|biopsy)\b",
    r"\b(discharg(ed with|ed on)|discharg(e )?summar)\b",
    r"\b(blood|lab|investigation|test result|hemoglobin|platelet|wbc)\b",
    r"\b(allerg|history|past|chronic|complaint|pain|fever|weight)\b",
    r"\b(advice|counsel|instruction|follow.?up|referr)\b",
    r"\b(note|progress note|nursing|anaesthes|anesthes|pre.?op|post.?op)\b",
    r"\b(impression|conclusion|recommendation|plan|management)\b",
    r"\b(visit|discharg(ed|e))\b",   # moved here — visit context is clinical
]


def classify_intent(query: str) -> QueryIntent:
    q = query.lower()
    is_structured = any(re.search(p, q) for p in _STRUCTURED_PATTERNS)
    is_semantic   = any(re.search(p, q) for p in _SEMANTIC_PATTERNS)

    if is_structured and not is_semantic:
        return QueryIntent.STRUCTURED
    if is_semantic and not is_structured:
        return QueryIntent.SEMANTIC
    # When both match (or neither matches), use HYBRID for maximum recall
    return QueryIntent.HYBRID


# ── Context builders for SQL answers ─────────────────────────────────────────

def build_sql_context(mrd_number: str, query: str) -> Tuple[str, List[str]]:
    """
    Run structured SQL queries relevant to the query.
    Returns (context_text, list_of_source_labels).
    """
    parts: List[str] = []
    sources: List[str] = []
    q = query.lower()

    # Demographics
    if re.search(r"\b(name|age|dob|date of birth|gender|sex|patient info|demographic)\b", q):
        demo = db.get_patient_demographics(mrd_number)
        if demo:
            parts.append(
                f"Patient demographics: Name={demo.get('patient_name')}, "
                f"DOB={demo.get('dob')}, Gender={demo.get('gender')}, "
                f"Category={demo.get('patient_category')}."
            )
            sources.append("Demographics")

    # Visit summary / counts
    if re.search(r"\b(visit|admission|how many|count|total)\b", q):
        summary = db.get_visit_summary(mrd_number)
        parts.append(f"Total distinct visits: {summary['total_visits']}.")
        for v in summary["visits"]:
            adm = v.get("adm_date") or "N/A"
            dsc = v.get("dschg_date") or "N/A"
            parts.append(f"  Visit {v['visit_id']}: type={v['visit_type']}, admitted={adm}, discharged={dsc}.")
        sources.append("Visit Records")

    # Documents list
    if re.search(r"\b(document|record|report|type|available)\b", q):
        doc_types = db.get_document_types(mrd_number)
        lines = [f"  {d['document_type']}: {d['count']} record(s)" for d in doc_types]
        parts.append("Available document types:\n" + "\n".join(lines))
        sources.append("Document Index")

    # Doctors
    if re.search(r"\b(doctor|physician|specialist|attending|who|dr\.?)\b", q):
        doctors = db.get_doctors(mrd_number)
        if doctors:
            doc_lines = [
                f"  Dr/Consultant: {d.get('doctor_name', 'N/A')} ({d.get('doctor_speciality', 'N/A')})"
                for d in doctors
            ]
            parts.append("Attending doctors/specialists:\n" + "\n".join(doc_lines))
            sources.append("Doctor Records")

    context = "\n\n".join(parts)
    return context, sources


# ── Main Retriever ────────────────────────────────────────────────────────────

def retrieve(mrd_number: str, query: str) -> RetrievalResult:
    """
    Entry point for all retrieval.

    Strategy:
      1. Classify intent.
      2. Run SQL retrieval if STRUCTURED or HYBRID.
      3. Run vector search if SEMANTIC or HYBRID.
      4. For SEMANTIC: also run SQL keyword search as fallback.
      5. Merge, de-duplicate, and rank results.
      6. Return top-K chunks plus any SQL metadata.
    """
    intent = classify_intent(query)
    logger.info(f"Query intent: {intent.name} | Query: '{query[:80]}'")

    all_chunks: List[RetrievedChunk] = []
    sql_metadata: Optional[Dict[str, Any]] = None

    # ── SQL retrieval ──────────────────────────────────────────────────────
    if intent in (QueryIntent.STRUCTURED, QueryIntent.HYBRID):
        sql_context, sql_sources = build_sql_context(mrd_number, query)
        if sql_context:
            sql_metadata = {"context": sql_context, "sources": sql_sources}

    # ── Vector retrieval ───────────────────────────────────────────────────
    if intent in (QueryIntent.SEMANTIC, QueryIntent.HYBRID):
        vector_chunks = vs.semantic_search(mrd_number, query, top_k=settings.top_k_vector)
        all_chunks.extend(vector_chunks)
        logger.info(f"Vector search returned {len(vector_chunks)} chunks.")

    # ── SQL keyword fallback (when vector returns low-confidence results) ──
    max_vector_score = max((c.score for c in all_chunks), default=0.0)
    if max_vector_score < 0.30:
        keywords = _extract_keywords(query)
        logger.info(f"Low vector confidence ({max_vector_score:.2f}); running SQL keyword fallback: {keywords}")
        sql_rows = db.keyword_search(mrd_number, keywords)
        for row in sql_rows:
            all_chunks.append(
                RetrievedChunk(
                    text=_truncate(row.get("description", ""), settings.max_context_chars // 2),
                    document_type=row.get("document_type", ""),
                    form_name=row.get("form_name", ""),
                    visit_date=row.get("dschg_date") or "",
                    mrd_number=mrd_number,
                    score=0.25,   # fixed fallback score
                    source="sql_keyword",
                )
            )

    # ── Dedup + rank ───────────────────────────────────────────────────────
    all_chunks = _dedup_and_rank(all_chunks)

    return RetrievalResult(
        chunks=all_chunks[: settings.top_k_vector],
        sql_metadata=sql_metadata,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_keywords(query: str) -> List[str]:
    """
    Extract meaningful keywords from the query for SQL LIKE search.
    Removes common stop words.
    """
    stop = {
        "the","a","an","is","are","was","were","what","which","when","where",
        "how","did","does","do","has","have","had","for","of","in","at","to",
        "with","about","tell","me","show","give","list","find","all","any",
        "and","or","not","this","that","these","those","his","her","their",
        "its","my","your","our","patient","report","record",
    }
    words = re.findall(r"[a-z]{3,}", query.lower())
    return [w for w in words if w not in stop][:6]


def _dedup_and_rank(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """Remove near-duplicate chunks (same first 80 chars) and sort by score desc."""
    seen_prefixes: set = set()
    unique: List[RetrievedChunk] = []
    for chunk in sorted(chunks, key=lambda c: c.score, reverse=True):
        prefix = chunk.text[:80].strip().lower()
        if prefix not in seen_prefixes:
            seen_prefixes.add(prefix)
            unique.append(chunk)
    return unique


def _truncate(text: str, max_chars: int) -> str:
    return text[:max_chars] + "..." if len(text) > max_chars else text
