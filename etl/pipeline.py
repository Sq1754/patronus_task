"""ETL Pipeline — orchestrates extraction, chunking, and loading."""

import sys
import os
import json

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from loguru import logger
import config
from etl.extractor import extract_pdf
from etl.chunker import chunk_pages
from etl.loader import load_chunks


def run_pipeline(pdf_path: str | None = None) -> dict:
    """
    Run the full ETL pipeline: Extract → Chunk → Load.

    Returns a summary dict with counts.
    """
    pdf_path = pdf_path or config.PDF_PATH

    os.makedirs(config.LOGS_DIR, exist_ok=True)

    # Configure logging
    logger.add(
        os.path.join(config.LOGS_DIR, "etl_pipeline.log"),
        rotation="10 MB",
        level="DEBUG",
    )

    logger.info("=" * 60)
    logger.info("ETL PIPELINE START")
    logger.info("=" * 60)

    # Step 1: Extract
    logger.info("[1/3] Extracting PDF...")
    pages_data = extract_pdf(pdf_path)

    # Step 2: Chunk
    logger.info("[2/3] Chunking content...")
    text_chunks, table_chunks = chunk_pages(pages_data)

    # Step 3: Load into vector store
    logger.info("[3/3] Loading into ChromaDB...")
    load_chunks(text_chunks, table_chunks)

    # Save raw extracted data for debugging
    raw_output_path = os.path.join(config.LOGS_DIR, "extracted_pages.json")
    with open(raw_output_path, "w", encoding="utf-8") as f:
        json.dump(pages_data, f, indent=2, ensure_ascii=False)
    logger.info(f"Raw extracted data saved to {raw_output_path}")

    # Save chunks for debugging
    chunks_output_path = os.path.join(config.LOGS_DIR, "chunks.json")
    all_chunks = {
        "text_chunks": text_chunks,
        "table_chunks": table_chunks,
    }
    with open(chunks_output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)
    logger.info(f"Chunks saved to {chunks_output_path}")

    summary = {
        "total_pages": len(pages_data),
        "total_tables": sum(len(p["tables"]) for p in pages_data),
        "text_chunks": len(text_chunks),
        "table_chunks": len(table_chunks),
    }

    logger.info(f"ETL PIPELINE COMPLETE: {summary}")
    return summary


if __name__ == "__main__":
    result = run_pipeline()
    print(f"\n[OK] ETL Pipeline completed successfully!")
    print(f"     Pages processed: {result['total_pages']}")
    print(f"     Tables found:    {result['total_tables']}")
    print(f"     Text chunks:     {result['text_chunks']}")
    print(f"     Table chunks:    {result['table_chunks']}")
