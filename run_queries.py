"""Run sample queries against the stored vectors and write results.json."""

import json
from pathlib import Path

from embed import embed_query
from store import similarity_search

QUERIES = [
    {
        "query": "What does the ingestion script do with a PDF file?",
        "top_k": 3,
    },
    {
        "query": "Which HTTP method and endpoint are used for semantic retrieval?",
        "top_k": 3,
    },
    {
        "query": "What must a private GitHub submission include besides the README?",
        "top_k": 3,
    },
]


def main() -> None:
    output = []
    print("Running evaluation queries against the vector database...\n")
    for item in QUERIES:
        embedding = embed_query(item["query"])
        hits = similarity_search(embedding, item["top_k"])
        output.append(
            {
                "query": item["query"],
                "top_k": item["top_k"],
                "response": hits,
                "results": hits,
            }
        )
        print(f"Query: \"{item['query']}\"")
        for idx, hit in enumerate(hits, 1):
            print(f"  [{idx}] Page {hit['page_number']} | Similarity Score: {hit['score']}")
            preview = hit['chunk_text'].replace('\n', ' ')
            print(f"      Text: {preview[:120]}...\n")

    path = Path("results.json")
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Successfully generated {path.resolve()}")


if __name__ == "__main__":
    main()
