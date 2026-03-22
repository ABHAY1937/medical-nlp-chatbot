"""
app/context_builder.py
───────────────────────
Assembles retrieved chunks and SQL metadata into a clean, token-budgeted
context string to pass to the LLM.

"""

from __future__ import annotations

import re
from typing import List, Optional

from app.schemas import RetrievalResult, RetrievedChunk
from app.config import settings


def build_context(result: RetrievalResult) -> tuple[str, List[str]]:
    """
    Build the context string passed to the LLM.

    Returns:
        context (str)       — formatted context for the LLM prompt
        sources (List[str]) — unique document type labels used
    """
    parts: List[str] = []
    sources: List[str] = []
    budget = settings.max_context_chars

    # ── 1. SQL structured metadata (high precision, always first) ────────────
    if result.sql_metadata and result.sql_metadata.get("context"):
        sql_block = (
            "[STRUCTURED PATIENT RECORDS]\n"
            + result.sql_metadata["context"]
        )
        parts.append(sql_block)
        budget -= len(sql_block)
        sources.extend(result.sql_metadata.get("sources", []))

    # ── 2. Vector/text chunks (ordered by score) ──────────────────────────
    for chunk in result.chunks:
        if budget <= 0:
            break

        chunk_header = _format_chunk_header(chunk)
        chunk_body   = _clean_text(chunk.text)
        chunk_text   = f"{chunk_header}\n{chunk_body}"

        if len(chunk_text) > budget:
            # Fit what we can
            chunk_text = chunk_text[: budget - 3] + "..."

        parts.append(chunk_text)
        budget -= len(chunk_text)

        if chunk.document_type and chunk.document_type not in sources:
            sources.append(chunk.document_type)

    context = "\n\n---\n\n".join(parts)

    if not context.strip():
        context = "No relevant patient documents found."

    return context, list(dict.fromkeys(sources))   # deduplicated, order preserved


def _format_chunk_header(chunk: RetrievedChunk) -> str:
    date_str = f" | Date: {chunk.visit_date}" if chunk.visit_date and chunk.visit_date != "None" else ""
    form_str = f" | Form: {chunk.form_name}" if chunk.form_name else ""
    return f"[{chunk.document_type}{date_str}{form_str}]"


def _clean_text(text: str) -> str:
    """Final defensive clean — remove any residual HTML tags and extra whitespace."""
    # Strip any residual HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()
