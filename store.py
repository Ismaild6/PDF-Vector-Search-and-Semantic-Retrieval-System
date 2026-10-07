"""ChromaDB persistence and cosine similarity search."""

import uuid
from pathlib import Path

import chromadb
from chromadb.config import Settings

from config import CHROMA_DIR, COLLECTION_NAME


def _client() -> chromadb.PersistentClient:
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),
    )


def get_collection():
    client = _client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection():
    client = _client()
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
    return get_collection()


def upsert_chunks(chunks: list[dict], embeddings: list[list[float]]) -> int:
    collection = reset_collection()
    ids = [str(uuid.uuid4()) for _ in chunks]
    documents = [c["chunk_text"] for c in chunks]
    metadatas = [{"page_number": int(c["page_number"])} for c in chunks]

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    return collection.count()


def similarity_search(query_embedding: list[float], top_k: int) -> list[dict]:
    collection = get_collection()
    count = collection.count()
    if count == 0:
        raise RuntimeError(
            "Vector database is empty. Run ingestion first: python ingest.py --file <path>.pdf"
        )

    k = min(top_k, count)
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    hits = []
    for text, meta, distance in zip(documents, metadatas, distances):
        # Chroma cosine distance is 1 - cosine_similarity when space=cosine.
        score = 1.0 - float(distance)
        hits.append(
            {
                "chunk_text": text,
                "page_number": int(meta["page_number"]),
                "score": round(score, 4),
            }
        )
    return hits
