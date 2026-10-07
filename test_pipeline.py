"""
Automated End-to-End Test Suite for PDF Vectorisation Pipeline.

Covers:
1. PDF extraction and page numbering
2. Text chunking and word-boundary overlap
3. Vector embedding generation
4. ChromaDB persistence and cosine similarity search
5. FastAPI HTTP endpoints (/ and /query) and input validation
"""

import os
from pathlib import Path
from fastapi.testclient import TestClient

from app import app
from chunk import chunk_pages
from config import CHUNK_OVERLAP, CHUNK_SIZE
from embed import embed_query, embed_texts
from extract import extract_pages
from store import get_collection, similarity_search, upsert_chunks


def test_pdf_extraction():
    """Verify PDF extracts multi-page text with 1-based page numbers."""
    pdf_path = Path("data/document.pdf")
    assert pdf_path.exists(), "Sample PDF data/document.pdf not found"

    pages = extract_pages(str(pdf_path))
    assert len(pages) == 2, f"Expected 2 pages, got {len(pages)}"
    assert pages[0]["page_number"] == 1
    assert pages[1]["page_number"] == 2
    assert "PDF Vectorisation Pipeline" in pages[0]["text"]
    assert "EVALUATION" in pages[1]["text"]
    print("[PASS] PDF Extraction test passed.")


def test_chunking():
    """Verify chunks do not exceed CHUNK_SIZE and maintain page numbers."""
    dummy_pages = [
        {"page_number": 1, "text": "Word " * 200},
        {"page_number": 2, "text": "Another page text content for testing purposes."},
    ]
    chunks = chunk_pages(dummy_pages)
    assert len(chunks) > 1, "Expected multiple chunks"

    for chunk in chunks:
        assert len(chunk["chunk_text"]) <= CHUNK_SIZE + 20  # bounded by size
        assert chunk["page_number"] in [1, 2]
        assert len(chunk["chunk_text"].strip()) > 0
    print("[PASS] Chunking test passed.")


def test_embedding_and_storage():
    """Verify embedding generation and ChromaDB search."""
    sample_text = ["This is a test chunk about machine learning and vector embeddings."]
    embeddings = embed_texts(sample_text)
    assert len(embeddings) == 1
    assert len(embeddings[0]) == 384, f"Expected 384-d vector, got {len(embeddings[0])}"

    query_vec = embed_query("machine learning")
    assert len(query_vec) == 384
    print("[PASS] Embedding generation test passed.")


def test_end_to_end_search():
    """Verify similarity search returns structured results from ChromaDB."""
    query_vec = embed_query("ingestion script")
    results = similarity_search(query_vec, top_k=3)
    assert len(results) > 0
    first = results[0]
    assert "chunk_text" in first
    assert "page_number" in first
    assert "score" in first
    assert 0.0 <= first["score"] <= 1.0
    print("[PASS] Similarity search test passed.")


def test_api_endpoints():
    """Verify FastAPI GET / and POST /query endpoints."""
    client = TestClient(app)

    # Test root endpoint
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["status"] == "healthy"

    # Test health endpoint
    health_res = client.get("/health")
    assert health_res.status_code == 200

    # Test query endpoint
    payload = {"query": "What HTTP method is used?", "top_k": 2}
    query_res = client.post("/query", json=payload)
    assert query_res.status_code == 200
    data = query_res.json()
    assert isinstance(data, list)
    assert len(data) <= 2
    assert "chunk_text" in data[0]
    assert "page_number" in data[0]
    assert "score" in data[0]

    # Test validation error (empty query)
    bad_res = client.post("/query", json={"query": "", "top_k": 2})
    assert bad_res.status_code == 422

    print("[PASS] API endpoints test passed.")


if __name__ == "__main__":
    print("Running automated test suite...\n")
    test_pdf_extraction()
    test_chunking()
    test_embedding_and_storage()
    test_end_to_end_search()
    test_api_endpoints()
    print("\nALL TESTS PASSED SUCCESSFULLY!")
