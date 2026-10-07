"""Create embeddings using OpenAI text-embedding-3-small."""

from openai import OpenAI
import os

_client = None

EMBEDDING_MODEL = "text-embedding-3-small"


def get_client():
    global _client

    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

        _client = OpenAI(api_key=api_key)

    return _client


def embed_texts(texts: list[str]) -> list[list[float]]:
    client = get_client()

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )

    return [item.embedding for item in response.data]


def embed_query(text: str) -> list[float]:
    client = get_client()

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[text]
    )

    return response.data[0].embedding