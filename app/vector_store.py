"""
app/vector_store.py
───────────────────
ChromaDB vector store — embedding generation, chunking, and semantic search.

Design decisions:
  • One ChromaDB collection per patient (collection name = mrd_number).
    This allows per-patient isolation and fast filtering without metadata filtering overhead.
  • Chunks are created at the record level: HTML is stripped, text is split
    into overlapping windows of ~300 tokens.
  • Embeddings: sentence-transformers/all-MiniLM-L6-v2 — fully offline,
    384-dim, fast, good for clinical short-text.
  • Each chunk document ID is deterministic: {mrd}_{visit_id}_{form}_{chunk_idx}
    so re-ingestion is idempotent.
"""

from __future__ import annotations

import hashlib
import re
import warnings
from pathlib import Path
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from bs4 import BeautifulSoup
from loguru import logger

from app.config import settings
from app.schemas import RetrievedChunk
with warnings.catch_warnings():
    warnings.simplefilter("ignore")

# ── Singleton pattern for expensive objects ───────────────────────────────────

_embedding_model: Optional[SentenceTransformer] = None
_chroma_client: Optional[chromadb.PersistentClient] = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        _embedding_model = SentenceTransformer(settings.embedding_model)
        logger.info("Embedding model loaded.")
    return _embedding_model


def get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        Path(settings.chroma_db_path).mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(
            path=settings.chroma_db_path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        logger.info(f"ChromaDB client initialised at: {settings.chroma_db_path}")
    return _chroma_client


def _get_or_create_collection(mrd_number: str):
    """Return (or create) the ChromaDB collection for a patient."""
    client = get_chroma_client()
    collection_name = f"patient_{_sanitise_mrd(mrd_number)}"
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _sanitise_mrd(mrd: str) -> str:
    """ChromaDB collection names must be alphanumeric + underscores."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", mrd.strip())


# ── HTML cleaning ─────────────────────────────────────────────────────────────

def clean_html(html_text: str) -> str:
    """
    Strip HTML tags and normalise whitespace.
    Also removes boilerplate comma-separated metadata at the start
    (common pattern: 'TITLE,DATE,AGE,Content...')
    """
    if not html_text:
        return ""
    # BeautifulSoup for tag stripping
    soup = BeautifulSoup(html_text, "lxml")
    text = soup.get_text(separator=" ")

    # Collapse multiple spaces / newlines
    text = re.sub(r"\s+", " ", text).strip()

    # Remove lone commas and comma-separated header fragments
    # (e.g. "MAMMOGRAPHY OF BOTH BREASTS,05/06/2017,62,")
    text = re.sub(r"^[^a-zA-Z]*", "", text)  # strip leading non-alpha chars

    return text.strip()


# ── Chunking ──────────────────────────────────────────────────────────────────

def _simple_token_count(text: str) -> int:
    """Approximate token count: split on whitespace (fast, no tokenizer needed)."""
    return len(text.split())


def chunk_text(
    text: str,
    chunk_size: int = None,
    overlap: int = None,
) -> List[str]:
    """
    Split text into overlapping chunks by word count.
    Each chunk contains ~chunk_size words with `overlap` word overlap.
    Returns a list of text strings.
    """
    chunk_size = chunk_size or settings.chunk_size_tokens
    overlap = overlap or settings.chunk_overlap_tokens

    words = text.split()
    if len(words) <= chunk_size:
        return [text] if text.strip() else []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap  # slide forward with overlap

    return chunks


# ── Ingestion ─────────────────────────────────────────────────────────────────

def ingest_patient_records(records: List[Dict[str, Any]], mrd_number: str) -> int:
    """
    Chunk and embed all clinical text records for one patient.
    Returns total number of chunks stored.

    Each chunk is stored with metadata so we can reconstruct provenance:
      mrd_number, document_type, form_name, visit_date, doctor_name
    """
    collection = _get_or_create_collection(mrd_number)
    model = get_embedding_model()

    all_docs: List[str] = []
    all_ids: List[str] = []
    all_meta: List[Dict] = []

    for rec_idx, rec in enumerate(records):   
        raw_desc = rec.get("description", "") or ""
        if not raw_desc.strip():
            continue

        clean = clean_html(raw_desc)
        if not clean.strip():
            continue

        chunks = chunk_text(clean)
        if not chunks:
            continue

        visit_date = rec.get("dschg_date") or rec.get("adm_date") or ""

        for idx, chunk in enumerate(chunks):
            # Deterministic ID — safe to re-run ingestion
            chunk_id = _make_chunk_id(
    mrd_number,
    rec.get("visit_id", ""),
    rec.get("form_name", ""),
    str(rec_idx),   # ← use list position, guaranteed unique
    idx,
)

            meta = {
                "mrd_number":      str(mrd_number),
                "document_type":   str(rec.get("document_type", "")),
                "form_name":       str(rec.get("form_name", "")),
                "visit_date":      str(visit_date),
                "doctor_name":     str(rec.get("doctor_name", "") or ""),
                "visit_id":        str(rec.get("visit_id", "")),
                "chunk_index":     idx,
            }

            all_docs.append(chunk)
            all_ids.append(chunk_id)
            all_meta.append(meta)

    if not all_docs:
        logger.warning(f"MRD {mrd_number}: no text chunks to embed.")
        return 0

    # Check which IDs already exist (idempotent upsert)
    existing = set(collection.get(ids=all_ids)["ids"])
    new_docs  = [(d, i, m) for d, i, m in zip(all_docs, all_ids, all_meta) if i not in existing]

    if not new_docs:
        logger.info(f"MRD {mrd_number}: all {len(all_docs)} chunks already indexed.")
        return 0

    docs, ids, metas = zip(*new_docs)
    docs, ids, metas = list(docs), list(ids), list(metas)

    # Batch embedding (sentence-transformers handles batching internally)
    logger.info(f"MRD {mrd_number}: embedding {len(docs)} new chunks...")
    embeddings = model.encode(docs, show_progress_bar=False, batch_size=64).tolist()

    collection.add(documents=docs, embeddings=embeddings, ids=ids, metadatas=metas)
    logger.info(f"MRD {mrd_number}: stored {len(docs)} chunks in ChromaDB.")
    return len(docs)


def _make_chunk_id(mrd: str, visit_id: str, form: str, record_num: str, idx: int) -> str:
    raw = f"{mrd}_{visit_id}_{form}_{record_num}_{idx}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


# ── Semantic Search ───────────────────────────────────────────────────────────

def semantic_search(
    mrd_number: str,
    query: str,
    top_k: int = None,
) -> List[RetrievedChunk]:
    """
    Embed the query and perform cosine similarity search in the patient's collection.
    Returns a ranked list of RetrievedChunk objects.
    """
    top_k = top_k or settings.top_k_vector

    try:
        collection = _get_or_create_collection(mrd_number)
    except Exception as e:
        logger.error(f"ChromaDB collection error for MRD {mrd_number}: {e}")
        return []

    model = get_embedding_model()
    query_embedding = model.encode([query], show_progress_bar=False)[0].tolist()

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        logger.error(f"ChromaDB query error: {e}")
        return []

    chunks: List[RetrievedChunk] = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(documents, metadatas, distances):
        # ChromaDB cosine distance: 0=identical, 2=opposite. Convert to similarity.
        similarity = max(0.0, 1.0 - (dist / 2.0))
        chunks.append(
            RetrievedChunk(
                text=doc,
                document_type=meta.get("document_type", ""),
                form_name=meta.get("form_name", ""),
                visit_date=meta.get("visit_date", ""),
                mrd_number=meta.get("mrd_number", mrd_number),
                score=round(similarity, 4),
                source="vector",
            )
        )

    return chunks


def collection_exists(mrd_number: str) -> bool:
    """Check if a patient's vector collection has been created and is non-empty."""
    try:
        client = get_chroma_client()
        collection_name = f"patient_{_sanitise_mrd(mrd_number)}"
        col = client.get_collection(collection_name)
        return col.count() > 0
    except Exception:
        return False
