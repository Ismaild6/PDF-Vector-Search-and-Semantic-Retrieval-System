"""
Retrieval server.

POST /query
Body: {"query": string, "top_k": int}
Response: [{"chunk_text": str, "page_number": int, "score": float}, ...]
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import DEFAULT_TOP_K
from embed import embed_query
from store import similarity_search

app = FastAPI(
    title="PDF Vector Search API",
    description="Raw semantic similarity search retrieval endpoint for ingested PDF documents without LLMs or conversational layers.",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Plain-text search query",
        examples=["What are the requirements for ingestion?"],
    )
    top_k: int = Field(
        DEFAULT_TOP_K,
        ge=1,
        le=100,
        description="Maximum number of semantically similar chunks to return",
        examples=[3],
    )


class ChunkResponse(BaseModel):
    chunk_text: str = Field(..., description="Extracted chunk text content")
    page_number: int = Field(..., description="Source page number in the original PDF (1-based)")
    score: float = Field(..., description="Cosine similarity score (higher is more similar)")


@app.get("/", tags=["Health"])
def root():
    return {
        "status": "healthy",
        "service": "PDF Vectorisation Pipeline",
        "version": "1.0.0",
        "documentation": "/docs",
        "query_endpoint": "POST /query",
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}


@app.post("/query", response_model=list[ChunkResponse], tags=["Retrieval"])
def query_chunks(body: QueryRequest):
    """
    Embed the incoming query using the same sentence-transformers model
    and perform cosine similarity search against stored chunk vectors.
    """
    try:
        embedding = embed_query(body.query)
        return similarity_search(embedding, body.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Internal server error: {exc}") from exc
