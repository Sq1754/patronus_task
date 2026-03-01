"""Loader — loads chunks into ChromaDB with sentence-transformer embeddings."""

from __future__ import annotations

import chromadb
from chromadb.utils import embedding_functions
from loguru import logger

import config


def _get_chroma_client():
    """Create a persistent ChromaDB client."""
    return chromadb.PersistentClient(path=config.CHROMA_DB_DIR)


def _get_embedding_fn():
    """Get the sentence-transformer embedding function."""
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=config.EMBEDDING_MODEL
    )


def load_chunks(
    text_chunks: list[dict],
    table_chunks: list[dict],
) -> None:
    """Load text and table chunks into separate ChromaDB collections."""
    client = _get_chroma_client()
    ef = _get_embedding_fn()

    # ── Text collection ────────────────────────────────────────────
    text_col = client.get_or_create_collection(
        name=config.TEXT_COLLECTION,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    if text_chunks:
        # ChromaDB has a batch limit; chunk in batches of 500
        batch_size = 500
        for i in range(0, len(text_chunks), batch_size):
            batch = text_chunks[i : i + batch_size]
            text_col.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["content"] for c in batch],
                metadatas=[c["metadata"] for c in batch],
            )
        logger.info(
            f"Loaded {len(text_chunks)} text chunks into '{config.TEXT_COLLECTION}'"
        )

    # ── Table collection ───────────────────────────────────────────
    table_col = client.get_or_create_collection(
        name=config.TABLE_COLLECTION,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    if table_chunks:
        batch_size = 500
        for i in range(0, len(table_chunks), batch_size):
            batch = table_chunks[i : i + batch_size]
            table_col.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["content"] for c in batch],
                metadatas=[c["metadata"] for c in batch],
            )
        logger.info(
            f"Loaded {len(table_chunks)} table chunks into '{config.TABLE_COLLECTION}'"
        )


def get_collections():
    """Return the text and table collections for querying."""
    client = _get_chroma_client()
    ef = _get_embedding_fn()
    text_col = client.get_collection(
        name=config.TEXT_COLLECTION,
        embedding_function=ef,
    )
    table_col = client.get_collection(
        name=config.TABLE_COLLECTION,
        embedding_function=ef,
    )
    return text_col, table_col
