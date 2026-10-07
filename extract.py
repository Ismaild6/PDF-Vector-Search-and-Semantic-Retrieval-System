"""Extract page-numbered text from a PDF using PyMuPDF."""

from pathlib import Path

import pymupdf


def extract_pages(pdf_path: str) -> list[dict]:
    """
    Return a list of {"page_number": int, "text": str}.
    Page numbers are 1-based to match how people read PDFs.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = []
    with pymupdf.open(path) as doc:
        if doc.page_count == 0:
            raise ValueError("PDF has no pages.")

        for index, page in enumerate(doc):
            text = page.get_text("text") or ""
            pages.append(
                {
                    "page_number": index + 1,
                    "text": text.strip(),
                }
            )

    return pages
