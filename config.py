"""Shared settings for ingestion and retrieval."""

# Character-based chunking. MiniLM has a 256-token input limit (~1,000 chars).
# 500 chars is still a complete idea, and on short PDFs it keeps topics (ingest vs
# constraints vs evaluation) in separate chunks so search stays more precise.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

EMBEDDING_MODEL = "text-embedding-3-small"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "pdf_chunks"
DEFAULT_TOP_K = 5
