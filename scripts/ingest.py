"""
scripts/ingest.py
──────────────────
One-time (idempotent) ingestion script.

Usage:
    python scripts/ingest.py                       # ingest all JSONs in JSON_DATA_DIR
    python scripts/ingest.py --file data/patients/xyz.json  # single file
    python scripts/ingest.py --reset               # wipe DBs and re-ingest

What it does:
  1. Reads every JSON file in data/patients/
  2. Inserts structured fields into SQLite (skips duplicates)
  3. Chunks clinical text, embeds, and stores in ChromaDB (idempotent by chunk ID)
"""

import sys
import json
import argparse
import shutil
import re
from pathlib import Path

# Ensure project root is on PYTHONPATH when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger
from app.config import settings
from app import database as db
from app import vector_store as vs


def load_json_file(path: Path) -> list:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
        raise ValueError(f"Unexpected JSON structure in {path}: {type(data)}")

    except json.JSONDecodeError as e:
        logger.warning(f"Malformed JSON in {path.name} at line {e.lineno} col {e.colno}: {e.msg}")
        logger.warning("Attempting line-by-line recovery...")

        # Recovery: read raw text and fix common issues
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()

        # Fix common JSON issues:
        # 1. Replace bare None/True/False (Python literals that aren't valid JSON)
        raw = re.sub(r':\s*None\b', ': null', raw)
        raw = re.sub(r':\s*True\b', ': true', raw)
        raw = re.sub(r':\s*False\b', ': false', raw)
        # 2. Remove trailing commas before ] or }
        raw = re.sub(r',\s*([}\]])', r'\1', raw)
        # 3. Replace NaN with null
        raw = re.sub(r':\s*NaN\b', ': null', raw)

        try:
            data = json.loads(raw)
            logger.info(f"Recovery successful for {path.name}")
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                return [data]
        except json.JSONDecodeError as e2:
            logger.error(f"Recovery failed for {path.name}: {e2.msg} at line {e2.lineno}")
            logger.error("Skipping this file and continuing with others.")
            return []   # return empty — don't crash the whole ingestion


def ingest_file(path: Path) -> None:
    logger.info(f"Processing: {path.name}")
    records = load_json_file(path)

    if not records:
        logger.warning(f"  No records found in {path.name}")
        return

    # Derive MRD from first record
    mrd_number = str(records[0].get("mrd_number", path.stem)).strip()
    logger.info(f"  MRD: {mrd_number} | Records: {len(records)}")

    # SQLite ingestion
    sql_inserted = db.ingest_records(records, mrd_number)
    logger.info(f"  SQL: {sql_inserted} new rows inserted.")

    # ChromaDB ingestion
    vec_inserted = vs.ingest_patient_records(records, mrd_number)
    logger.info(f"  Vector: {vec_inserted} new chunks embedded.")


def reset_databases() -> None:
    """Wipe all data stores for a clean re-ingest."""
    # SQLite
    db_path = Path(settings.sqlite_db_path)
    if db_path.exists():
        db_path.unlink()
        logger.info(f"Deleted SQLite DB: {db_path}")

    # ChromaDB
    chroma_path = Path(settings.chroma_db_path)
    if chroma_path.exists():
        shutil.rmtree(chroma_path)
        logger.info(f"Deleted ChromaDB store: {chroma_path}")


def main():
    parser = argparse.ArgumentParser(description="Ingest patient JSON files into SQLite + ChromaDB.")
    parser.add_argument("--file",  type=str, default=None, help="Ingest a single JSON file path.")
    parser.add_argument("--reset", action="store_true",    help="Wipe all data before ingesting.")
    args = parser.parse_args()

    if args.reset:
        logger.warning("--reset flag set: wiping all databases.")
        reset_databases()

    # Initialise SQLite schema
    db.init_db()

    # Pre-load embedding model so the first file isn't slow
    logger.info("Pre-loading embedding model...")
    vs.get_embedding_model()

    if args.file:
        target = Path(args.file)
        if not target.exists():
            logger.error(f"File not found: {target}")
            sys.exit(1)
        ingest_file(target)
    else:
        data_dir = Path(settings.json_data_dir)
        if not data_dir.exists():
            logger.error(f"JSON data directory not found: {data_dir}")
            logger.error("Create it and place your 6 patient JSON files there.")
            sys.exit(1)

        json_files = sorted(data_dir.glob("*.json"))
        if not json_files:
            logger.error(f"No JSON files found in {data_dir}")
            sys.exit(1)

        logger.info(f"Found {len(json_files)} JSON file(s) to ingest.")
        for json_file in json_files:
            ingest_file(json_file)

    logger.success("Ingestion complete.")


if __name__ == "__main__":
    main()
