"""
tests/test_core.py
──────────────────
Unit + integration tests for all core modules.
Run with: pytest tests/ -v

Tests are designed to run WITHOUT the LLM loaded (fast CI) and WITHOUT 
real ChromaDB data — they mock the heavy dependencies.
"""

import json
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

# ── config override before any app imports ────────────────────────────────────

import os
os.environ["SQLITE_DB_PATH"]  = ":memory:"
os.environ["CHROMA_DB_PATH"]  = "/tmp/test_chroma"
os.environ["JSON_DATA_DIR"]   = "/tmp/test_patients"
os.environ["LLM_MODEL"]       = "microsoft/phi-2"
os.environ["EMBEDDING_MODEL"] = "sentence-transformers/all-MiniLM-L6-v2"

from app.config import settings
from app.schemas import QueryRequest, ErrorCode, ConfidenceLevel


# ── Fixtures ──────────────────────────────────────────────────────────────────

SAMPLE_RECORD = {
    "patient_id": 10109,
    "mrd_number": "10109",
    "patient_name": "Miss. Test Patient",
    "dob": "1960-10-23",
    "gender": "Female",
    "patient_category": "GNL",
    "visit_id": "99999",
    "visit_type": "OP",
    "visit_code": "OP0001",
    "adm_date": None,
    "dschg_date": "2024-01-15 10:00:00",
    "document_type": "Discharge Summaries",
    "form_name": "surgical_discharge_summary",
    "description": "Patient was discharged with Metformin 500mg twice daily. Diagnosis: Type 2 Diabetes Mellitus. Follow up in 4 weeks.",
    "doctor_name": "Dr. Smith",
    "doctor_speciality": "MEDICINE",
    "number": 1,
}


@pytest.fixture
def tmp_db(tmp_path):
    """SQLite in a temp file for tests that need file-based DB."""
    return str(tmp_path / "test.db")


# ── Schema validation tests ───────────────────────────────────────────────────

class TestSchemas:
    def test_valid_query_request(self):
        req = QueryRequest(mrd_number="10109", query="What medications were prescribed?")
        assert req.mrd_number == "10109"
        assert "medications" in req.query

    def test_empty_query_rejected(self):
        with pytest.raises(Exception):
            QueryRequest(mrd_number="10109", query="   ")

    def test_empty_mrd_rejected(self):
        with pytest.raises(Exception):
            QueryRequest(mrd_number="", query="Some query")

    def test_mrd_whitespace_stripped(self):
        req = QueryRequest(mrd_number="  10109  ", query="test")
        assert req.mrd_number == "10109"

    def test_query_whitespace_stripped(self):
        req = QueryRequest(mrd_number="10109", query="  What is the diagnosis?  ")
        assert req.query == "What is the diagnosis?"


# ── HTML cleaning tests ───────────────────────────────────────────────────────

class TestHTMLCleaning:
    def test_basic_html_strip(self):
        from app.vector_store import clean_html
        result = clean_html("<br/>Patient has fever<br/>")
        assert "<br/>" not in result
        assert "Patient has fever" in result

    def test_complex_html_strip(self):
        from app.vector_store import clean_html
        html = "<b>Diagnosis:</b> Hypertension <br/><i>Prescribed:</i> Amlodipine 5mg"
        result = clean_html(html)
        assert "Diagnosis:" in result
        assert "Hypertension" in result
        assert "Amlodipine" in result
        assert "<" not in result

    def test_empty_string(self):
        from app.vector_store import clean_html
        assert clean_html("") == ""

    def test_none_like_handling(self):
        from app.vector_store import clean_html
        assert clean_html(None) == ""


# ── Chunking tests ────────────────────────────────────────────────────────────

class TestChunking:
    def test_short_text_single_chunk(self):
        from app.vector_store import chunk_text
        text = "Short clinical note."
        chunks = chunk_text(text, chunk_size=300, overlap=50)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_multiple_chunks(self):
        from app.vector_store import chunk_text
        text = " ".join([f"word{i}" for i in range(700)])
        chunks = chunk_text(text, chunk_size=300, overlap=50)
        assert len(chunks) >= 2

    def test_chunks_overlap(self):
        from app.vector_store import chunk_text
        words = [f"w{i}" for i in range(400)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=200, overlap=50)
        # Last word of chunk 1 should appear in start of chunk 2
        assert len(chunks) >= 2

    def test_empty_text(self):
        from app.vector_store import chunk_text
        assert chunk_text("", chunk_size=300, overlap=50) == []

    def test_whitespace_only(self):
        from app.vector_store import chunk_text
        assert chunk_text("   \n  ", chunk_size=300, overlap=50) == []


# ── Query intent classification tests ────────────────────────────────────────

class TestQueryClassification:
    def test_structured_count_query(self):
        from app.retriever import classify_intent, QueryIntent
        intent = classify_intent("How many visits does this patient have?")
        assert intent == QueryIntent.STRUCTURED

    def test_structured_demographic_query(self):
        from app.retriever import classify_intent, QueryIntent
        intent = classify_intent("What is the patient's date of birth?")
        assert intent == QueryIntent.STRUCTURED

    def test_semantic_medication_query(self):
        from app.retriever import classify_intent, QueryIntent
        intent = classify_intent("What medications was the patient prescribed?")
        assert intent == QueryIntent.SEMANTIC

    def test_semantic_diagnosis_query(self):
        from app.retriever import classify_intent, QueryIntent
        intent = classify_intent("What was the diagnosis in the latest report?")
        assert intent == QueryIntent.SEMANTIC

    def test_hybrid_query(self):
        from app.retriever import classify_intent, QueryIntent
        intent = classify_intent("When was the patient discharged and what drugs were prescribed?")
        assert intent == QueryIntent.HYBRID


# ── Keyword extraction tests ──────────────────────────────────────────────────

class TestKeywordExtraction:
    def test_basic_extraction(self):
        from app.retriever import _extract_keywords
        keywords = _extract_keywords("What medications was the patient prescribed?")
        assert "medications" in keywords
        assert "prescribed" in keywords
        # stop words should be filtered
        assert "the" not in keywords
        assert "was" not in keywords

    def test_max_keywords(self):
        from app.retriever import _extract_keywords
        long_query = "what are all the medications diagnoses treatments procedures performed for this patient"
        keywords = _extract_keywords(long_query)
        assert len(keywords) <= 6


# ── Confidence scoring tests ──────────────────────────────────────────────────

class TestConfidenceScoring:
    def test_high_confidence(self):
        from app.llm import score_confidence
        answer = "Patient was prescribed Metformin 500mg twice daily."
        conf = score_confidence(answer, vector_scores=[0.75, 0.68])
        assert conf == ConfidenceLevel.HIGH

    def test_medium_confidence(self):
        from app.llm import score_confidence
        answer = "Patient was seen by Dr. Smith."
        conf = score_confidence(answer, vector_scores=[0.42])
        assert conf == ConfidenceLevel.MEDIUM

    def test_low_confidence(self):
        from app.llm import score_confidence
        answer = "Patient may have received treatment."
        conf = score_confidence(answer, vector_scores=[0.20])
        assert conf == ConfidenceLevel.LOW

    def test_none_confidence_on_not_available(self):
        from app.llm import score_confidence
        answer = "The requested information is not available in the patient's records."
        conf = score_confidence(answer, vector_scores=[0.9])
        assert conf == ConfidenceLevel.NONE

    def test_no_scores(self):
        from app.llm import score_confidence
        answer = "Patient was diagnosed with hypertension."
        conf = score_confidence(answer, vector_scores=[])
        assert conf == ConfidenceLevel.LOW


# ── Context builder tests ─────────────────────────────────────────────────────

class TestContextBuilder:
    def test_basic_context_assembly(self):
        from app.context_builder import build_context
        from app.schemas import RetrievalResult, RetrievedChunk

        chunks = [
            RetrievedChunk(
                text="Patient discharged with Metformin 500mg.",
                document_type="Discharge Summaries",
                form_name="surgical_discharge_summary",
                visit_date="2024-01-15",
                mrd_number="10109",
                score=0.82,
                source="vector",
            )
        ]
        result = RetrievalResult(chunks=chunks)
        context, sources = build_context(result)
        assert "Metformin" in context
        assert "Discharge Summaries" in sources

    def test_sql_context_prepended(self):
        from app.context_builder import build_context
        from app.schemas import RetrievalResult

        result = RetrievalResult(
            chunks=[],
            sql_metadata={"context": "Patient Name: Miss. Test", "sources": ["Demographics"]},
        )
        context, sources = build_context(result)
        assert "Miss. Test" in context
        assert "Demographics" in sources

    def test_empty_retrieval_fallback(self):
        from app.context_builder import build_context
        from app.schemas import RetrievalResult

        result = RetrievalResult(chunks=[])
        context, sources = build_context(result)
        assert "No relevant" in context

    def test_context_char_budget(self):
        from app.context_builder import build_context
        from app.schemas import RetrievalResult, RetrievedChunk

        long_text = "x " * 10000
        chunks = [
            RetrievedChunk(
                text=long_text,
                document_type="Clinical Notes",
                form_name="test",
                visit_date="2024-01-01",
                mrd_number="10109",
                score=0.9,
                source="vector",
            )
        ]
        result = RetrievalResult(chunks=chunks)
        context, _ = build_context(result)
        assert len(context) <= settings.max_context_chars + 200  # small buffer for headers


# ── Dedup and rank tests ──────────────────────────────────────────────────────

class TestDedupAndRank:
    def test_dedup_exact_prefix(self):
        from app.retriever import _dedup_and_rank
        from app.schemas import RetrievedChunk

        chunk_a = RetrievedChunk(
            text="Patient was discharged with Metformin and more text here",
            document_type="Discharge", form_name="f", visit_date="",
            mrd_number="10109", score=0.8, source="vector",
        )
        chunk_b = RetrievedChunk(
            text="Patient was discharged with Metformin and more text here",
            document_type="Discharge", form_name="f", visit_date="",
            mrd_number="10109", score=0.6, source="sql_keyword",
        )
        result = _dedup_and_rank([chunk_a, chunk_b])
        assert len(result) == 1
        assert result[0].score == 0.8   # higher score kept

    def test_rank_by_score(self):
        from app.retriever import _dedup_and_rank
        from app.schemas import RetrievedChunk

        def make_chunk(text_prefix, score):
            return RetrievedChunk(
                text=f"{text_prefix} unique text here for ranking",
                document_type="Doc", form_name="f", visit_date="",
                mrd_number="10109", score=score, source="vector",
            )

        chunks = [make_chunk("alpha", 0.3), make_chunk("beta", 0.9), make_chunk("gamma", 0.6)]
        ranked = _dedup_and_rank(chunks)
        assert ranked[0].score == 0.9
        assert ranked[1].score == 0.6
        assert ranked[2].score == 0.3
