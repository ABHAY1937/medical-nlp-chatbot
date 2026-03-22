# Medical NLP Chatbot — Backend API

A production-grade clinical Q&A API that answers natural language questions about
patient records using **Hybrid Retrieval** (SQL + Vector RAG) and a **local LLM**.
Built and tested end-to-end with 6 real patient JSON files.

---

## Architecture

```
POST /query
    │
    ▼
┌─────────────────────────────────────────┐
│  Query Analyzer                         │
│  • Validate MRD exists in SQLite        │
│  • Classify intent:                     │
│    STRUCTURED / SEMANTIC / HYBRID       │
└─────────────────────────────────────────┘
    │
    ├─── STRUCTURED ──────────────────────┐
    │                                     ▼
    │                         ┌───────────────────────┐
    │                         │  SQLite               │
    │                         │  • Demographics       │
    │                         │  • Visit counts       │
    │                         │  • Doctor names       │
    │                         │  • Document types     │
    │                         │  • Admission/discharge│
    │                         │    dates              │
    │                         └───────────────────────┘
    │
    ├─── SEMANTIC ────────────────────────┐
    │                                     ▼
    │                         ┌───────────────────────┐
    │                         │  ChromaDB             │
    │                         │  • Cosine similarity  │
    │                         │  • Top-K chunks       │
    │                         │  • Per-patient        │
    │                         │    collection         │
    │                         └───────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│  Context Builder                        │
│  • SQL facts first (high precision)     │
│  • Vector chunks ranked by score        │
│  • Token-budget capped (3000 chars)     │
│  • HTML stripped, metadata annotated    │
└─────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│  Local LLM — Mistral-7B-Instruct-v0.2  │
│  • Clinical-only system prompt          │
│  • No hallucination constraints         │
│  • Async inference with timeout guard   │
│  • 4-bit quantisation (BitsAndBytes)    │
│  • Runs on 8GB VRAM GPU                 │
└─────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│  Response Formatter                     │
│  • mrd_number, answer, confidence       │
│  • sources_used                         │
│  • Structured error codes               │
└─────────────────────────────────────────┘
```

---

## Model Choice

| Component | Model | Rationale |
|---|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Fully offline, 384-dim, ~90MB, fast on CPU, strong on clinical short text |
| LLM | `mistralai/Mistral-7B-Instruct-v0.2` | Best local quality for medical Q&A, loaded in 4-bit on 8GB VRAM GPU |

---

## Retrieval Strategy

### Hybrid Architecture

**SQL Layer** handles structured questions:
- Patient demographics (name, DOB, gender)
- Visit counts and date ranges
- Document type inventory
- Attending doctors and specialities
- Admission / discharge dates

**Vector RAG Layer** handles clinical text questions:
- Medications and prescriptions
- Diagnoses and conditions
- Radiology findings
- Surgical notes and OT records
- Lab results and test findings
- Progress notes and nursing assessments

**Intent Classification** (rule-based regex, no ML needed):
- `STRUCTURED` — pure SQL answer, fast (avg 1s)
- `SEMANTIC` — vector search + LLM synthesis (avg 12s)
- `HYBRID` — both layers merged, used when query spans both domains

### Fallback Chain
1. Vector search (cosine similarity)
2. If vector score < 0.30 → SQL keyword `LIKE` search as fallback
3. SQL structured metadata for relevant fields

---

## Chunking Logic

Each patient JSON record is treated as one clinical document. The `description`
field (HTML-formatted clinical text) is processed as:

1. **HTML stripped** — BeautifulSoup removes tags, normalises whitespace
2. **Chunked** — overlapping windows of 300 words with 50-word overlap
3. **Embedded** — sentence-transformers encode each chunk to 384-dim vectors
4. **Stored** — ChromaDB with metadata: mrd_number, document_type, form_name, visit_date

Each chunk gets a **deterministic SHA-256 ID** built from:
```
SHA256(mrd_number + visit_id + form_name + record_position + chunk_index)
```
Using the record's list position (`rec_idx`) guarantees uniqueness even when
multiple records share the same `visit_id`, `form_name`, or `number` field.
Re-ingestion is fully idempotent — running `ingest.py` twice never creates duplicates.

Per-patient ChromaDB collections (e.g. `patient_10109`) isolate data per patient
and allow fast queries without metadata filtering overhead.

---

## Prompt Design

```
SYSTEM:
You are a precise clinical documentation assistant for a hospital information system.

STRICT RULES:
1. Answer ONLY using information present in the provided patient documents.
2. Do NOT add any medical knowledge, assumptions, or reasoning beyond the documents.
3. Do NOT speculate, infer, or guess if the information is not explicitly stated.
4. If the answer is not found in the documents, respond with:
   "The requested information is not available in the patient's records."
5. Use clinical, professional language only.
6. Be concise and factual.

CONTEXT:
[STRUCTURED PATIENT RECORDS]
... SQL metadata ...

[Discharge Summaries | Date: 2026-01-03 | Form: surgical_discharge_summary]
... vector chunk 1 ...

[Clinical Notes | Date: 2026-01-02 | Form: IP_Progress_Note_Child]
... vector chunk 2 ...

QUESTION: What medications was the patient prescribed?
```

The prompt uses Mistral's native `[INST] <<SYS>> ... <</SYS>> ... [/INST]` format
for best instruction-following performance.

---

## Input Data — JSON Structure

Each of the 6 patient JSON files is a list of clinical records. Each record contains:

| Field | Description |
|---|---|
| `mrd_number` | Patient identifier used for all queries |
| `patient_name`, `dob`, `gender` | Demographics stored in SQLite |
| `visit_id`, `visit_type`, `adm_date`, `dschg_date` | Visit metadata |
| `document_type` | One of: `Discharge Summaries`, `RADIOLOGY INVESTIGATION REPORT`, `OP_CON Reports`, `Clinical Notes` |
| `form_name` | Sub-type: e.g. `surgical_discharge_summary`, `OPD_Progress_Notes`, `RADIOLOGY_BLANK_TEMPLATE` |
| `description` | Raw HTML-formatted clinical text — the main content for RAG |
| `doctor_name`, `doctor_speciality` | Stored in SQLite for structured queries |

### JSON Issues Found and Fixed

**Issue 1 — Duplicate ChromaDB chunk IDs**
Multiple records within the same patient file shared identical `visit_id + form_name + number`
combinations, causing SHA-256 hash collisions. Fixed by using the record's list
position (`rec_idx` from `enumerate`) instead of `rec.get("number")` as part of the ID.

**Issue 2 — Malformed JSON in `patient_1124807.json`**
Line 74 had a missing opening quote on a string value:
```json
"doctor_name": Dr. Satish",   ← broken
"doctor_name": "Dr. Satish",  ← fixed
```
Fixed with:
```bash
sed -i 's/"doctor_name": Dr\. Satish"/"doctor_name": "Dr. Satish"/' 'data/patients/patient_1124807 .json'
```

**Issue 3 — NumPy 2.0 incompatibility with ChromaDB 0.5.0**
ChromaDB used `np.float_` which was removed in NumPy 2.0. Fixed by pinning:
```bash
pip install "numpy<2.0"
```

**Issue 4 — Conda/pip metadata corruption in existing env**
The `v12` conda environment had mixed conda+pip installs of `psutil`, `transformers`,
`tokenizers` causing `importlib_metadata.MetadataNotFound` errors. Fixed by creating
a clean Python 3.11 conda environment:
```bash
conda create -n chatbot python=3.11 -y
```

---

## Project Structure

```
chatbot_assaignment/
├── app/
│   ├── __init__.py
│   ├── config.py           # Settings via pydantic-settings + .env
│   ├── schemas.py          # Pydantic models (request, response, DTOs)
│   ├── database.py         # SQLite layer — schema, ingestion, structured queries
│   ├── vector_store.py     # ChromaDB — chunking, embedding, semantic search
│   ├── retriever.py        # Hybrid retrieval + query intent classification
│   ├── context_builder.py  # Assembles context string for LLM prompt
│   ├── llm.py              # HuggingFace inference, prompt templates, timeout
│   └── main.py             # FastAPI app — routes, error handling, lifespan
├── scripts/
│   └── ingest.py           # One-time ingestion: JSON → SQLite + ChromaDB
├── data/
│   └── patients/           # 6 patient JSON files
├── tests/
│   └── test_core.py        # Unit tests (pytest)
├── run.py                  # Server entry point
├── requirements.txt
├── .env
└── README.md
```

---

## Setup & Installation

### 1. Create a clean conda environment

```bash
conda create -n chatbot python=3.11 -y
conda activate chatbot
```

### 2. Install PyTorch with CUDA first

```bash
pip install torch==2.3.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Verify GPU
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

### 3. Install project dependencies

```bash
pip install fastapi==0.111.0 uvicorn[standard]==0.29.0
pip install pydantic==2.7.1 pydantic-settings==2.2.1
pip install sentence-transformers==2.7.0
pip install transformers==4.41.0 accelerate==0.30.0
pip install "numpy<2.0"
pip install chromadb==0.5.0
pip install beautifulsoup4==4.12.3 lxml==5.2.2
pip install python-dotenv==1.0.1 loguru==0.7.2 tenacity==8.3.0
pip install bitsandbytes
```

### 4. Configure environment

```bash
cp .env.example .env
```

Your `.env`:
```
HOST=0.0.0.0
PORT=8000
RELOAD=false

JSON_DATA_DIR=./data/patients
SQLITE_DB_PATH=./data/medical_records.db
CHROMA_DB_PATH=./data/chroma_db

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LLM_MODEL=mistralai/Mistral-7B-Instruct-v0.2

LLM_MAX_NEW_TOKENS=512
LLM_TEMPERATURE=0.1
LLM_TIMEOUT_SECONDS=120

TOP_K_VECTOR=5
MAX_CONTEXT_CHARS=3000

CHUNK_SIZE_TOKENS=300
CHUNK_OVERLAP_TOKENS=50
```

### 5. Validate JSON files before ingesting

```bash
python3 -c "
import json
from pathlib import Path
for f in sorted(Path('data/patients').glob('*.json')):
    try:
        data = json.load(open(f))
        print(f'[OK]   {f.name} — {len(data)} records')
    except json.JSONDecodeError as e:
        print(f'[FAIL] {f.name} — line {e.lineno}: {e.msg}')
"
```

### 6. Run ingestion

```bash
conda activate chatbot
cd ~/Downloads/chatbot_assaignment
PYTHONPATH=. python scripts/ingest.py

# To reset and re-ingest from scratch:
PYTHONPATH=. python scripts/ingest.py --reset
```

Expected output per patient:
```
INFO  | MRD 10109: inserted 26 SQL rows.
INFO  | MRD 10109: embedding 47 new chunks...
INFO  | MRD 10109: stored 47 chunks in ChromaDB.
```

### 7. Start the server

```bash
PYTHONPATH=. python run.py
```

Swagger UI available at: `http://localhost:8000/docs`

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/patients` | List all ingested MRD numbers |
| GET | `/patients/{mrd}` | Patient demographics + document summary |
| POST | `/query` | Main clinical Q&A endpoint |

---

## API Demo (Postman / curl)

### Health check
```bash
curl http://localhost:8000/health
```
```json
{"status": "ok", "llm_model": "mistralai/Mistral-7B-Instruct-v0.2", "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"}
```

### Clinical query — medications
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"mrd_number": "10109", "query": "What medications was the patient prescribed?"}'
```
```json
{
  "mrd_number": "10109",
  "answer": "The patient was administered the following medications intravenously (IV) during the visit...",
  "confidence": "High",
  "sources_used": ["OP_CON Reports", "Discharge Summaries", "Clinical Notes"]
}
```

### Structured query — visit count
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"mrd_number": "10109", "query": "How many visits does this patient have?"}'
```
```json
{
  "mrd_number": "10109",
  "answer": "The patient has a total of 10 documented visits.",
  "confidence": "Low",
  "sources_used": ["Visit Records"]
}
```

### Radiology query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"mrd_number": "10109", "query": "What were the findings in the mammography report?"}'
```

### Error — invalid MRD
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"mrd_number": "INVALID999", "query": "What is the diagnosis?"}'
```
```json
{
  "error_code": "INVALID_MRD",
  "message": "No patient records found for MRD number: INVALID999.",
  "mrd_number": "INVALID999"
}
```

### Error — empty query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"mrd_number": "10109", "query": ""}'
```
```json
{"error_code": "EMPTY_QUERY", "message": "..."}
```

---

## Error Codes

| Code | HTTP | Meaning |
|---|---|---|
| `INVALID_MRD` | 404 | MRD not found in database |
| `EMPTY_QUERY` | 422 | Query is blank or whitespace |
| `NO_RETRIEVAL_MATCH` | 200 | No relevant documents found |
| `LLM_TIMEOUT` | 408 | Inference exceeded 120s timeout |
| `LLM_ERROR` | 500 | Model inference failure |
| `INTERNAL_ERROR` | 500 | Unexpected server error |

---

## Hardware

| Component | Spec |
|---|---|
| GPU | NVIDIA (8GB VRAM) |
| LLM loading | 4-bit quantisation via BitsAndBytes |
| Embedding model | CPU (no GPU needed) |
| Avg inference time | ~12s (semantic), ~1s (structured) |
| Model cache | `~/.cache/huggingface/` — downloaded once, reused offline |

---

## Running Tests

```bash
conda activate chatbot
cd ~/Downloads/chatbot_assaignment
PYTHONPATH=. pytest tests/ -v
```
