"""PDF Extractor — extracts text and tables page-by-page using pdfplumber."""

import pdfplumber
from loguru import logger


def extract_pdf(pdf_path: str) -> list[dict]:
    """
    Extract text and tables from every page of the PDF.

    Returns a list of dicts:
        {
            "page": int,           # 1-indexed page number
            "text": str,           # full page text
            "tables": list[list],  # list of tables (each table is list of rows)
        }
    """
    pages_data = []

    with pdfplumber.open(pdf_path) as pdf:
        logger.info(f"Opened PDF: {pdf_path} ({len(pdf.pages)} pages)")

        for page in pdf.pages:
            page_num = page.page_number  # 1-indexed

            # ── Extract raw text ───────────────────────────────────────
            text = page.extract_text() or ""

            # ── Extract tables ─────────────────────────────────────────
            tables = page.extract_tables() or []
            cleaned_tables = []
            for table in tables:
                # Clean up None values and whitespace
                cleaned = []
                for row in table:
                    cleaned_row = [
                        (cell.strip() if cell else "") for cell in row
                    ]
                    cleaned.append(cleaned_row)
                cleaned_tables.append(cleaned)

            pages_data.append({
                "page": page_num,
                "text": text,
                "tables": cleaned_tables,
            })

            n_tables = len(cleaned_tables)
            text_len = len(text)
            logger.debug(
                f"Page {page_num}: {text_len} chars, {n_tables} table(s)"
            )

    logger.info(
        f"Extraction complete: {len(pages_data)} pages, "
        f"{sum(len(p['tables']) for p in pages_data)} total tables"
    )
    return pages_data
