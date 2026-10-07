# PDF Vectorisation Pipeline

An end-to-end vector search pipeline that extracts text from multi-page PDFs, chunks the text with configurable overlap, generates dense semantic embeddings using raw library SDKs, stores vectors in a persistent vector database, and serves semantically similar chunks over a high-performance HTTP API without LLM or conversational layers.

Built for the **Nestack Technical Assessment**.

---

## Deployment Information

- **Live Deployment Link:** `https://your-deployment-link.onrender.com` *(Replace with your deployed URL on Render / Railway / Fly.io)*
- **Local Endpoint:** `http://127.0.0.1:8000/query`
- **Interactive API Documentation:** `http://127.0.0.1:8000/docs`
- **Authentication Credentials:** None required (Public raw API endpoint).

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Technologies Used](#technologies-used)
3. [Architecture and Workflow](#architecture-and-workflow)
4. [Design Decisions & Justifications](#design-decisions--justifications)
   - [Chunk Size & Overlap Strategy](#1-chunk-size-and-overlap-strategy)
   - [Embedding Model Choice](#2-embedding-model-choice)
   - [Vector Database Choice](#3-vector-database-choice)
5. [Prerequisites](#prerequisites)
6. [Installation & Setup](#installation--setup)
7. [Environment & Configuration](#environment--configuration)
8. [Running the Application](#running-the-application)
   - [Step 1: PDF Ingestion](#step-1-pdf-ingestion)
   - [Step 2: Start Retrieval API Server](#step-2-start-retrieval-api-server)
   - [Step 3: Run Evaluation Queries](#step-3-run-evaluation-queries)
   - [Step 4: Run Automated Tests](#step-4-run-automated-tests)
9. [API Usage & Endpoints](#api-usage--endpoints)
10. [Sample Output from Provided PDF](#sample-output-from-provided-pdf)
11. [Project Folder Structure](#project-folder-structure)
12. [Troubleshooting & Common Issues](#troubleshooting--common-issues)
13. [Submission & Evaluation Compliance](#submission--evaluation-compliance)

---

## Project Overview

The objective of this assessment is to implement a modular, clean, and reliable PDF vectorisation and retrieval system with two distinct components:

1. **Ingestion Script (`ingest.py`):**
   - Extracts all text from a multi-page PDF while strictly tracking 1-based page numbers.
   - Normalizes whitespace and segments text into overlapping chunks using word-boundary snapping.
   - Computes 384-dimensional dense vector embeddings using `sentence-transformers` (`all-MiniLM-L6-v2`).
   - Persists embeddings, chunk text, and source page numbers into ChromaDB with cosine similarity index.
   - Command: `python ingest.py --file document.pdf`

2. **Retrieval API (`app.py`):**
   - Exposes a `POST /query` endpoint built with FastAPI.
   - Embeds incoming plain-text search queries using the exact same embedding model used during ingestion.
   - Performs nearest-neighbor vector similarity search against the stored collection in ChromaDB.
   - Returns raw structured chunk objects `{ "chunk_text": str, "page_number": int, "score": float }`.
   - Strictly satisfies all constraints: **no LangChain, no LlamaIndex, no RAG frameworks, and no LLM / conversational generation.**

---

## Technologies Used

| Technology | Purpose | Justification |
| :--- | :--- | :--- |
| **Python 3.10+** | Core Programming Language | High readability, native AI/ML ecosystem, clean standard library. |
| **PyMuPDF (`pymupdf`)** | PDF Text Extraction | Fast, C-backed parser that accurately extracts page-by-page text preserving layout and page indices without external dependencies. |
| **sentence-transformers** | Dense Vector Embeddings | Industry-standard PyTorch/HuggingFace library for high-quality sentence and chunk semantic embeddings. |
| **ChromaDB (`chromadb`)** | Vector Database | Lightweight, persistent, zero-configuration vector database with native SQLite and HNSW cosine indexing. |
| **FastAPI + Uvicorn** | HTTP API Server | High performance ASGI web framework providing automatic JSON schema validation via Pydantic and interactive Swagger UI. |
| **Pydantic v2** | Data Validation | Strict typing and validation for request/response schemas. |

---

## Architecture and Workflow

```
               [ Input PDF: data/document.pdf ]
                             │
                             ▼
              [ 1. Extraction: extract.py ]
          (PyMuPDF extracts text per 1-based page)
                             │
                             ▼
              [ 2. Chunking: chunk.py ]
         (Chunk size: 500 chars, Overlap: 100 chars,
             Word-boundary snapping at borders)
                             │
                             ▼
              [ 3. Embedding: embed.py ]
      (all-MiniLM-L6-v2 generates 384-dim normalized vectors)
                             │
                             ▼
              [ 4. Storage: store.py ]
         (ChromaDB persists document, metadata, vector)
                             │
    ┌────────────────────────┴────────────────────────┐
    ▼                                                 ▼
[ API Query Flow: app.py ]               [ Evaluation: run_queries.py ]
POST /query {"query": "...", "top_k": 3}      Executes sample queries
Embed query -> Cosine search ChromaDB         Generates results.json
Returns [{chunk_text, page_number, score}]
```

---

## Design Decisions & Justifications

### 1. Chunk Size and Overlap Strategy

- **Chunk Size: 500 characters (~100 to 120 words / tokens)**
  - *Context Window Safety:* The `all-MiniLM-L6-v2` model has a strict context limit of 256 WordPiece tokens (~1,000 characters). 500 characters comfortably remains within this limit, guaranteeing that no chunk suffers from truncation or unencoded trailing text.
  - *Semantic Cohesion:* In technical assessments and technical specifications, a single idea (such as deliverable requirements, API constraints, or evaluation weights) spans roughly 3 to 5 sentences (300–500 characters). Keeping chunks focused ensures dense semantic representations rather than diluted averages of multiple unrelated topics.
- **Chunk Overlap: 100 characters (20% overlap)**
  - *Context Continuity:* Sentence transitions occurring across chunk boundaries are retained in both adjacent chunks.
  - *Word-Boundary Snapping:* Rather than naively cutting strings at character indices (which leads to broken fragments like `"ed. State"` or `"ission"`), our chunker snaps both boundaries backwards/forwards to whitespace, guaranteeing that all chunks begin and terminate on full words.
- **Page-Preserving Isolation:**
  - Chunks are extracted per page. A single chunk never bridges across page boundaries. This ensures that every chunk has a distinct, 100% accurate `page_number` in the metadata.

### 2. Embedding Model Choice

- **Model: `sentence-transformers/all-MiniLM-L6-v2`**
  - *Embedding Dimensionality:* 384 dimensions.
  - *Efficiency & Portability:* Fast CPU inference (~5–10ms per sentence on standard hardware) without requiring a GPU or paid cloud API keys (e.g. OpenAI or Cohere).
  - *Self-Contained & Reproducible:* The model weights (~80MB) download once and execute offline, ensuring any evaluator can clone the repo and immediately run it without setting up third-party billing or API credentials.
  - *Semantic Accuracy:* High ranking on the MTEB (Massive Text Embedding Benchmark) for retrieval tasks, providing cosine similarities that clearly separate relevant content from noise.
  - *Consistency:* The exact same model instance is used during ingestion (`embed_texts`) and during live search (`embed_query`). Both apply `normalize_embeddings=True` so that inner dot products directly represent cosine similarity.

### 3. Vector Database Choice

- **Database: ChromaDB (`chromadb.PersistentClient`)**
  - *In-Process & Local Persistence:* Operates directly inside the application process using DuckDB/SQLite and local file storage (`chroma_db/`). No Docker daemon, external database server, or network setup is required.
  - *Integrated Metadata Storage:* Stores vectors alongside full document text and arbitrary JSON metadata (`page_number`), removing the need for an auxiliary relational database.
  - *True Vector Indexing:* Uses HNSW (Hierarchical Navigable Small World) with cosine distance metric (`"hnsw:space": "cosine"`). It strictly performs vector similarity search, adhering to the assessment constraint prohibiting SQL `LIKE`, keyword search, or full-text search.
  - *Fresher Accessibility:* Zero configuration required; fully operable out-of-the-box on Windows, Linux, and macOS.

---

## Prerequisites

- **Python 3.10, 3.11, 3.12, or 3.13**
- **pip** (Python package installer)
- Git (optional, for cloning)

---

## Installation & Setup

### 1. Clone or Extract the Repository

```bash
git clone https://github.com/{yourName}_Nestack_Submission.git
cd {yourName}_Nestack_Submission
```

### 2. Create and Activate a Virtual Environment

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** The first time an embedding is generated, `sentence-transformers` automatically downloads the pre-trained weights for `all-MiniLM-L6-v2` (~80 MB) to your local Hugging Face cache.

---

## Environment & Configuration

All pipeline parameters are centralized in `config.py`:

```python
CHUNK_SIZE = 500              # Maximum character length per chunk
CHUNK_OVERLAP = 100           # Character overlap between consecutive chunks
EMBEDDING_MODEL = "all-MiniLM-L6-v2" # SentenceTransformer model identifier
CHROMA_DIR = "chroma_db"      # Local directory for ChromaDB persistence
COLLECTION_NAME = "pdf_chunks" # Name of ChromaDB collection
DEFAULT_TOP_K = 5             # Default number of chunks returned if unspecified
```

No `.env` file or external API keys are required.

---

## Running the Application

### Step 1: PDF Ingestion

Run `ingest.py` passing the target PDF using the `--file` argument:

```bash
python ingest.py --file data/document.pdf
```

**Expected output:**
```text
Reading PDF: .../data/document.pdf
Extracted 2 page(s).
Created 10 overlapping chunk(s).
Generating embeddings...
Stored 10 vector(s) in ChromaDB.
```

> **Tip:** You can ingest any other multi-page PDF at any time. Running `ingest.py` resets and refreshes the ChromaDB collection with the newly ingested document.

---

### Step 2: Start Retrieval API Server

Start the FastAPI HTTP server using Uvicorn:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

The server will be available at:
- **Health Check:** `http://127.0.0.1:8000/` or `http://127.0.0.1:8000/health`
- **Retrieval Endpoint:** `POST http://127.0.0.1:8000/query`
- **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

---

### Step 3: Run Evaluation Queries

To execute the 3 sample assessment queries and generate `results.json`:

```bash
python run_queries.py
```

This script queries the vector database and formats the results into `results.json`.

---

### Step 4: Run Automated Tests

To run the automated test suite verifying extraction, chunking, embeddings, storage, search, and API endpoints:

```bash
python test_pipeline.py
```

**Output:**
```text
Running automated test suite...

[PASS] PDF Extraction test passed.
[PASS] Chunking test passed.
[PASS] Embedding generation test passed.
[PASS] Similarity search test passed.
[PASS] API endpoints test passed.

ALL TESTS PASSED SUCCESSFULLY!
```

---

## API Usage & Endpoints

### 1. `POST /query`

Retrieves the top-k most semantically similar chunks for a given query text.

#### Request Headers
```http
Content-Type: application/json
```

#### Request Body
```json
{
  "query": "What are the submission requirements for the assessment?",
  "top_k": 3
}
```

#### Response Body (`200 OK`)
```json
[
  {
    "chunk_text": "submission must include: - A ZIP file of your complete codebase - A live deployment link - Any necessary credentials if your project includes authentication Additionally, ensure your repository includes a README.md with: - The deployment link clearly mentioned - Setup and run instructions if applicable NOTE: PUBLIC REPOSITORIES ARE DISQUALIFIED FROM THE HIRING PROCESS",
    "page_number": 2,
    "score": 0.4547
  },
  {
    "chunk_text": "entries are semantically relevant to each query. Code clarity and README completeness 15% Readable code; setup instructions work on a clean machine. Instructions Kindly create a private GitHub repository named: {yourName_Nestack_Submission} (e.g., roy_Nestack_Submission) and add the following contributors for evaluation: - bishal@nestack.com - sannidhya@nestack.com - sanjay@nestack.com Your submission must include: - A ZIP file of your complete codebase - A live deployment link - Any necessary",
    "page_number": 2,
    "score": 0.3979
  }
]
```

#### Example cURL Request

```bash
curl -X POST "http://127.0.0.1:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"query": "Which HTTP method and endpoint are used?", "top_k": 2}'
```

#### Example PowerShell Request

```powershell
Invoke-RestMethod -Method POST -Uri "http://127.0.0.1:8000/query" `
  -ContentType "application/json" `
  -Body '{"query": "Which HTTP method and endpoint are used?", "top_k": 2}'
```

---

## Sample Output from Provided PDF

The table below summarizes the top retrieved chunk for the queries executed against `data/document.pdf`:

| Query | Top Match Page | Similarity Score | Retrieved Context Snippet |
| :--- | :---: | :---: | :--- |
| **"What does the ingestion script do with a PDF file?"** | Page 1 | `0.4433` | `OVERVIEW Build a pipeline with two components: (1) an ingestion script that extracts text from a PDF, chunks it, generates vector embeddings, and stores them in a vector database...` |
| **"Which HTTP method and endpoint are used for semantic retrieval?"** | Page 1 | `0.4947` | `PART 2 - RETRIEVAL ENDPOINT Expose a single HTTP endpoint that embeds the incoming query using the same model used during ingestion and performs a similarity search against the stored vectors. Method POST Endpoint /query...` |
| **"What must a private GitHub submission include besides the README?"** | Page 2 | `0.4547` | `submission must include: - A ZIP file of your complete codebase - A live deployment link - Any necessary credentials if your project includes authentication...` |

*(Complete 3-result responses for all queries are stored in `results.json`.)*

---

## Project Folder Structure

```text
Nestack Technologies/
│
├── config.py             # Centralized settings (chunk size, overlap, model name, Chroma paths)
├── extract.py            # PDF text extraction preserving 1-based page numbers (PyMuPDF)
├── chunk.py              # Word-boundary aware text chunker with configurable overlap
├── embed.py              # Embedding generation using sentence-transformers (all-MiniLM-L6-v2)
├── store.py              # ChromaDB vector store initialization, persistence, and similarity search
├── ingest.py             # CLI entrypoint for PDF ingestion (python ingest.py --file <path>)
├── app.py                # FastAPI HTTP retrieval server (POST /query)
├── run_queries.py        # Query execution script that generates results.json
├── test_pipeline.py      # Automated end-to-end unit and integration test suite
│
├── requirements.txt      # Python dependencies
├── results.json          # Results for at least 3 queries run against the assessment PDF
├── README.md             # Complete project documentation and design justifications
│
├── data/
│   └── document.pdf      # Sample assessment PDF provided
└── chroma_db/            # ChromaDB local persistent database files (generated upon ingestion)
```

---

## Troubleshooting & Common Issues

### 1. `ModuleNotFoundError: No module named 'pymupdf'` or other packages
- **Cause:** Virtual environment is not activated or packages were not installed in the active environment.
- **Solution:** Activate the virtual environment (`.\venv\Scripts\Activate.ps1` on Windows or `source venv/bin/activate` on Linux/macOS) and re-run `pip install -r requirements.txt`.

### 2. `RuntimeError: Vector database is empty. Run ingestion first`
- **Cause:** `POST /query` was called before running the ingestion script.
- **Solution:** Run `python ingest.py --file data/document.pdf` to populate the ChromaDB vector database.

### 3. Hugging Face Download / Token Warning
- **Warning:** `Warning: You are sending unauthenticated requests to the HF Hub...`
- **Solution:** This is a purely informational notice from Hugging Face for public models. The download completes automatically without any token.

### 4. Port 8000 already in use
- **Cause:** Another process is running on port 8000.
- **Solution:** Run Uvicorn on another port:
  ```bash
  uvicorn app:app --host 0.0.0.0 --port 8080
  ```

---

## Submission & Evaluation Compliance

### Checklist of Assessment Requirements:

- [x] **Language:** Python 3.
- [x] **Vector Database:** ChromaDB with Cosine Similarity Indexing.
- [x] **Raw SDK Calls:** Pure PyMuPDF, sentence-transformers, ChromaDB, and FastAPI. Zero LangChain / LlamaIndex / Agent frameworks.
- [x] **Ingestion CLI:** Callable as `python ingest.py --file document.pdf`.
- [x] **Page Numbers Preserved:** 1-based source page number stored in ChromaDB metadata for each chunk.
- [x] **Chunk Size & Overlap Justified:** Chunk size 500 chars, overlap 100 chars with word-boundary snapping.
- [x] **Identical Embedding Model:** Same `all-MiniLM-L6-v2` instance used for ingestion and query search.
- [x] **Retrieval HTTP Endpoint:** `POST /query` accepting `{"query": string, "top_k": int}` and returning `[{"chunk_text": str, "page_number": int, "score": float}]`.
- [x] **No LLM / Conversational Layer:** Returns raw chunk results only.
- [x] **Deliverables Present:**
  - `ingest.py`
  - `app.py`
  - `README.md`
  - `results.json` (3 diverse queries with semantic relevance scores)
  - `test_pipeline.py` (Automated end-to-end verification)

### Evaluation Submission Instructions:

1. Create a **private** GitHub repository named:
   `{yourName}_Nestack_Submission` (e.g. `roy_Nestack_Submission`)
2. Add the following evaluation contributors:
   - `bishal@nestack.com`
   - `sannidhya@nestack.com`
   - `sanjay@nestack.com`
3. Prepare the submission package:
   - A ZIP archive of the complete codebase
   - The live deployment link (e.g., Render, Railway, or VPS)
   - Ensure the repository remains **PRIVATE** (*Public repositories are disqualified*).
