"""
PDF ingestion: extract -> chunk -> embed -> store in ChromaDB.

Usage:
    python ingest.py --file document.pdf
"""

import argparse
from pathlib import Path
import sys

from chunk import chunk_pages
from embed import embed_texts
from extract import extract_pages
from store import upsert_chunks


def ingest(pdf_path: str) -> int:
    """
    Executes the ingestion pipeline:
    1. Extract all text from PDF, preserving page numbers.
    2. Split extracted text into overlapping chunks.
    3. Generate a vector embedding for each chunk.
    4. Store each embedding with chunk text and page number in ChromaDB.
    """
    print(f"Reading PDF: {pdf_path}")
    pages = extract_pages(pdf_path)
    print(f"Extracted {len(pages)} page(s).")

    chunks = chunk_pages(pages)
    print(f"Created {len(chunks)} overlapping chunk(s).")

    print("Generating embeddings...")
    embeddings = embed_texts([c["chunk_text"] for c in chunks])

    stored = upsert_chunks(chunks, embeddings)
    print(f"Stored {stored} vector(s) in ChromaDB.")
    return stored


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a PDF into the vector database.")
    parser.add_argument("--file", required=True, help="Path to the PDF file")
    args = parser.parse_args()

    pdf_file = Path(args.file).expanduser()
    if not pdf_file.exists():
        print(f"Error: File not found at '{args.file}'")
        sys.exit(1)

    try:
        pdf_path = str(pdf_file.resolve())
        ingest(pdf_path)
    except Exception as exc:
        print(f"Ingestion failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
