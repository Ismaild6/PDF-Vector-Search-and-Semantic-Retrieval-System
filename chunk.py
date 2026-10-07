"""Split page text into overlapping character chunks."""

from config import CHUNK_OVERLAP, CHUNK_SIZE


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _split_with_overlap(text: str, page_number: int) -> list[dict]:
    chunks = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + CHUNK_SIZE, length)
        # If not at the end of text, snap end to the nearest word boundary
        if end < length:
            space = text.rfind(" ", start + 1, end)
            if space > start:
                end = space

        piece = text[start:end].strip()
        if piece:
            chunks.append(
                {
                    "chunk_text": piece,
                    "page_number": page_number,
                }
            )

        if end == length:
            break

        # Calculate target overlap start
        target_start = max(end - CHUNK_OVERLAP, start + 1)
        # Snap start backwards to the nearest preceding space so words aren't sliced
        prev_space = text.rfind(" ", start, target_start)
        if prev_space > start:
            start = prev_space + 1
        else:
            start = target_start

    return chunks


def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Chunk each page separately so every chunk keeps a single source page number.
    Empty pages are skipped.
    """
    all_chunks = []
    for page in pages:
        text = _normalize(page.get("text") or "")
        if not text:
            continue
        all_chunks.extend(_split_with_overlap(text, page["page_number"]))

    if not all_chunks:
        raise ValueError("No text could be extracted and chunked from the PDF.")

    return all_chunks
