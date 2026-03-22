"""
app/database.py
───────────────
SQLite layer — schema creation, ingestion, and structured queries.

Handles questions that are inherently structured:
  • "How many visits does this patient have?"
  • "What documents exist for MRD 10109?"
  • "Who was the attending doctor?"
  • "When was the patient admitted / discharged?"
  • "What is the patient's date of birth / gender?"
"""

from __future__ import annotations

import sqlite3
import re
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional, Dict, Any

from loguru import logger

from app.config import settings


# ── Schema ────────────────────────────────────────────────────────────────────

CREATE_PATIENT_RECORDS = """
CREATE TABLE IF NOT EXISTS patient_records (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id       INTEGER,
    mrd_number       TEXT NOT NULL,
    patient_name     TEXT,
    dob              TEXT,
    gender           TEXT,
    patient_category TEXT,
    visit_id         TEXT,
    visit_type       TEXT,
    visit_code       TEXT,
    adm_date         TEXT,
    dschg_date       TEXT,
    document_type    TEXT,
    form_name        TEXT,
    description      TEXT,
    doctor_name      TEXT,
    doctor_speciality TEXT,
    number           INTEGER
);
"""

CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_mrd ON patient_records(mrd_number);",
    "CREATE INDEX IF NOT EXISTS idx_visit ON patient_records(visit_id);",
    "CREATE INDEX IF NOT EXISTS idx_doc_type ON patient_records(document_type);",
    "CREATE INDEX IF NOT EXISTS idx_dschg_date ON patient_records(dschg_date);",
]


# ── Connection management ─────────────────────────────────────────────────────

@contextmanager
def get_connection():
    db_path = Path(settings.sqlite_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create tables and indexes if they don't exist."""
    with get_connection() as conn:
        conn.execute(CREATE_PATIENT_RECORDS)
        for idx_sql in CREATE_INDEXES:
            conn.execute(idx_sql)
    logger.info("SQLite database initialised.")


# ── Ingestion ─────────────────────────────────────────────────────────────────

def ingest_records(records: List[Dict[str, Any]], mrd_number: str) -> int:
    """
    Insert records for one patient file.
    Skips duplicate (mrd_number + visit_id + form_name + number) rows.
    Returns count of newly inserted rows.
    """
    INSERT_SQL = """
    INSERT INTO patient_records
        (patient_id, mrd_number, patient_name, dob, gender, patient_category,
         visit_id, visit_type, visit_code, adm_date, dschg_date,
         document_type, form_name, description, doctor_name, doctor_speciality, number)
    SELECT ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
    WHERE NOT EXISTS (
        SELECT 1 FROM patient_records
        WHERE mrd_number=? AND visit_id=? AND form_name=? AND number=?
    );
    """
    inserted = 0
    with get_connection() as conn:
        for rec in records:
            params = (
                rec.get("patient_id"),
                str(rec.get("mrd_number", "")).strip(),
                rec.get("patient_name"),
                rec.get("dob"),
                rec.get("gender"),
                rec.get("patient_category"),
                str(rec.get("visit_id", "")),
                rec.get("visit_type"),
                rec.get("visit_code"),
                _normalise_date(rec.get("adm_date")),
                _normalise_date(rec.get("dschg_date")),
                rec.get("document_type"),
                rec.get("form_name"),
                rec.get("description"),
                rec.get("doctor_name"),
                rec.get("doctor_speciality"),
                rec.get("number"),
                # WHERE clause params
                str(rec.get("mrd_number", "")).strip(),
                str(rec.get("visit_id", "")),
                rec.get("form_name"),
                rec.get("number"),
            )
            cursor = conn.execute(INSERT_SQL, params)
            inserted += cursor.rowcount
    logger.info(f"MRD {mrd_number}: inserted {inserted} SQL rows.")
    return inserted


def _normalise_date(val) -> Optional[str]:
    """Return ISO date string or None for empty / None values."""
    if not val:
        return None
    s = str(val).strip()
    if s in ("", "None", "null"):
        return None
    return s


# ── Validation ────────────────────────────────────────────────────────────────

def mrd_exists(mrd_number: str) -> bool:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM patient_records WHERE mrd_number=? LIMIT 1;",
            (mrd_number,),
        ).fetchone()
        return row is not None


# ── Structured Queries ────────────────────────────────────────────────────────

def get_patient_demographics(mrd_number: str) -> Optional[Dict[str, Any]]:
    """Return basic patient info (name, dob, gender, etc.)."""
    with get_connection() as conn:
        row = conn.execute(
            """SELECT patient_name, dob, gender, patient_category
               FROM patient_records WHERE mrd_number=? LIMIT 1;""",
            (mrd_number,),
        ).fetchone()
        return dict(row) if row else None


def get_visit_summary(mrd_number: str) -> Dict[str, Any]:
    """Return visit counts and date ranges."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT visit_id, visit_type, adm_date, dschg_date
               FROM patient_records WHERE mrd_number=?
               GROUP BY visit_id;""",
            (mrd_number,),
        ).fetchall()
        visits = [dict(r) for r in rows]
        return {
            "total_visits": len(visits),
            "visits": visits,
        }


def get_document_types(mrd_number: str) -> List[Dict[str, Any]]:
    """Return distinct document types and their counts."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT document_type, COUNT(*) as count
               FROM patient_records WHERE mrd_number=?
               GROUP BY document_type ORDER BY count DESC;""",
            (mrd_number,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_doctors(mrd_number: str) -> List[str]:
    """Return all distinct doctors who attended this patient."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT DISTINCT doctor_name, doctor_speciality
               FROM patient_records WHERE mrd_number=?
               AND doctor_name IS NOT NULL AND doctor_name != '';""",
            (mrd_number,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_records_by_doc_type(mrd_number: str, doc_type: str) -> List[Dict[str, Any]]:
    """Return all records of a given document type for a patient."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT document_type, form_name, dschg_date, adm_date,
                      description, doctor_name
               FROM patient_records
               WHERE mrd_number=?
               AND LOWER(document_type) LIKE LOWER(?)
               ORDER BY dschg_date DESC;""",
            (mrd_number, f"%{doc_type}%"),
        ).fetchall()
        return [dict(r) for r in rows]


def get_discharge_records(mrd_number: str) -> List[Dict[str, Any]]:
    """Return discharge summary records specifically."""
    return get_records_by_doc_type(mrd_number, "Discharge")


def get_all_descriptions(mrd_number: str) -> List[Dict[str, Any]]:
    """Return all descriptions with metadata for chunking."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT id, mrd_number, visit_id, document_type, form_name,
                      adm_date, dschg_date, description, doctor_name
               FROM patient_records WHERE mrd_number=?
               ORDER BY dschg_date ASC;""",
            (mrd_number,),
        ).fetchall()
        return [dict(r) for r in rows]


def keyword_search(mrd_number: str, keywords: List[str]) -> List[Dict[str, Any]]:
    """
    Basic SQL LIKE keyword search across description field.
    Used as a fallback when vector search returns low-confidence results.
    """
    if not keywords:
        return []
    conditions = " OR ".join(["LOWER(description) LIKE ?" for _ in keywords])
    params = [mrd_number] + [f"%{kw.lower()}%" for kw in keywords]
    with get_connection() as conn:
        rows = conn.execute(
            f"""SELECT document_type, form_name, dschg_date, description
                FROM patient_records
                WHERE mrd_number=? AND ({conditions})
                ORDER BY dschg_date DESC LIMIT 10;""",
            params,
        ).fetchall()
        return [dict(r) for r in rows]
