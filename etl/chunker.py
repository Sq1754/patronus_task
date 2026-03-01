"""Chunker — splits extracted pages into indexable chunks for the vector store."""

from __future__ import annotations

import re
from loguru import logger
import config


def _table_to_text(table: list[list[str]], page: int) -> str:
    """Convert a parsed table into a readable text representation."""
    if not table:
        return ""

    lines = []
    header = table[0]
    lines.append(" | ".join(header))
    lines.append("-" * len(lines[0]))

    for row in table[1:]:
        # Pad row to header length
        padded = row + [""] * (len(header) - len(row))
        lines.append(" | ".join(padded[:len(header)]))

    return "\n".join(lines)


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks, preferring sentence boundaries."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size

        # Try to break at a sentence boundary
        if end < len(text):
            # Look for sentence-ending punctuation near the end
            boundary = text.rfind(". ", start + chunk_size // 2, end)
            if boundary == -1:
                boundary = text.rfind("\n", start + chunk_size // 2, end)
            if boundary != -1:
                end = boundary + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


def chunk_pages(pages_data: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Process extracted pages into text chunks and table chunks.

    Returns:
        (text_chunks, table_chunks)

    Each chunk dict:
        {
            "id": str,
            "content": str,
            "metadata": {
                "page": int,
                "type": "text" | "table",
                "chunk_index": int,
            }
        }
    """
    text_chunks = []
    table_chunks = []
    text_idx = 0
    table_idx = 0

    for page_data in pages_data:
        page_num = page_data["page"]
        text = page_data["text"]
        tables = page_data["tables"]

        # ── Text chunks ────────────────────────────────────────────
        if text.strip():
            splits = _split_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
            for split in splits:
                text_chunks.append({
                    "id": f"text_p{page_num}_{text_idx}",
                    "content": split,
                    "metadata": {
                        "page": page_num,
                        "type": "text",
                        "chunk_index": text_idx,
                    },
                })
                text_idx += 1

        # ── Table chunks (kept atomic — never split) ───────────────
        for t_i, table in enumerate(tables):
            table_text = _table_to_text(table, page_num)
            if table_text.strip():
                table_chunks.append({
                    "id": f"table_p{page_num}_{table_idx}",
                    "content": table_text,
                    "metadata": {
                        "page": page_num,
                        "type": "table",
                        "chunk_index": table_idx,
                        "table_index_on_page": t_i,
                    },
                })
                table_idx += 1

    logger.info(
        f"Chunking complete: {len(text_chunks)} text chunks, "
        f"{len(table_chunks)} table chunks"
    )
    return text_chunks, table_chunks
