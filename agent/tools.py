"""Agent Tools — retrieval, math, and citation tools for the ReAct agent."""

from __future__ import annotations

import json
import math
from sympy import sympify, N
from loguru import logger

from etl.loader import get_collections
import config


# ── Lazy-loaded collections ──────────────────────────────────────────────
_text_col = None
_table_col = None
_pages_data = None


def _ensure_collections():
    global _text_col, _table_col
    if _text_col is None:
        _text_col, _table_col = get_collections()


def _load_pages_data():
    """Load the raw extracted pages data for full-page retrieval."""
    global _pages_data
    if _pages_data is None:
        import os
        pages_path = os.path.join(config.LOGS_DIR, "extracted_pages.json")
        with open(pages_path, "r", encoding="utf-8") as f:
            _pages_data = json.load(f)
    return _pages_data


# ═══════════════════════════════════════════════════════════════════════════
# TOOL: search_document
# ═══════════════════════════════════════════════════════════════════════════
def search_document(query: str, n_results: int = 8) -> str:
    """
    Semantic search over text chunks of the document.
    Returns top matching text passages with page numbers.

    Args:
        query: The search query string.
        n_results: Number of results to return (default 8).

    Returns:
        A formatted string of matching text passages with metadata.
    """
    _ensure_collections()
    results = _text_col.query(
        query_texts=[query],
        n_results=min(n_results, 15),
    )

    output_parts = []
    for i, (doc, meta) in enumerate(
        zip(results["documents"][0], results["metadatas"][0])
    ):
        output_parts.append(
            f"[Result {i+1}] (Page {meta['page']}, Chunk {meta['chunk_index']})\n{doc}"
        )

    result = "\n\n---\n\n".join(output_parts)
    logger.debug(f"search_document('{query[:50]}...') → {len(output_parts)} results")
    return result if result else "No results found."


# ═══════════════════════════════════════════════════════════════════════════
# TOOL: search_tables
# ═══════════════════════════════════════════════════════════════════════════
def search_tables(query: str, n_results: int = 8) -> str:
    """
    Semantic search over table data in the document.
    Returns top matching tables with page numbers.

    Args:
        query: The search query string.
        n_results: Number of results to return (default 8).

    Returns:
        A formatted string of matching table data with metadata.
    """
    _ensure_collections()
    results = _table_col.query(
        query_texts=[query],
        n_results=min(n_results, 15),
    )

    output_parts = []
    for i, (doc, meta) in enumerate(
        zip(results["documents"][0], results["metadatas"][0])
    ):
        output_parts.append(
            f"[Table Result {i+1}] (Page {meta['page']})\n{doc}"
        )

    result = "\n\n---\n\n".join(output_parts)
    logger.debug(f"search_tables('{query[:50]}...') → {len(output_parts)} results")
    return result if result else "No table results found."


# ═══════════════════════════════════════════════════════════════════════════
# TOOL: get_page_content
# ═══════════════════════════════════════════════════════════════════════════
def get_page_content(page_number: int) -> str:
    """
    Retrieve the full raw text content of a specific page for verification.

    Args:
        page_number: The 1-indexed page number to retrieve.

    Returns:
        The full text content of that page, plus any table data.
    """
    pages = _load_pages_data()
    page_number = int(page_number)

    for page in pages:
        if page["page"] == page_number:
            parts = [f"=== PAGE {page_number} — FULL TEXT ===\n{page['text']}"]

            if page["tables"]:
                for t_i, table in enumerate(page["tables"]):
                    header = table[0] if table else []
                    lines = [" | ".join(header)]
                    lines.append("-" * len(lines[0]))
                    for row in table[1:]:
                        padded = row + [""] * (len(header) - len(row))
                        lines.append(" | ".join(padded[:len(header)]))
                    parts.append(
                        f"\n=== TABLE {t_i + 1} ON PAGE {page_number} ===\n"
                        + "\n".join(lines)
                    )

            result = "\n\n".join(parts)
            logger.debug(f"get_page_content({page_number}) → {len(result)} chars")
            return result

    return f"Page {page_number} not found in the document."


# ═══════════════════════════════════════════════════════════════════════════
# TOOL: calculate
# ═══════════════════════════════════════════════════════════════════════════
def calculate(expression: str) -> str:
    """
    Evaluate a mathematical expression safely using SymPy.
    Supports arithmetic, percentages, CAGR, and other math operations.

    Args:
        expression: A mathematical expression string (e.g., '(17000/5000)**(1/8) - 1').

    Returns:
        The numerical result as a string.
    """
    try:
        # Replace common patterns
        expr = expression.replace("^", "**")
        result = N(sympify(expr))
        result_str = str(result)
        logger.debug(f"calculate('{expression}') → {result_str}")
        return f"Result: {result_str}"
    except Exception as e:
        error_msg = f"Calculation error: {str(e)}. Expression: '{expression}'"
        logger.error(error_msg)
        return error_msg


# ═══════════════════════════════════════════════════════════════════════════
# Tool registry for the agent
# ═══════════════════════════════════════════════════════════════════════════
TOOL_REGISTRY = {
    "search_document": {
        "fn": search_document,
        "description": (
            "Semantic search over text content of the Cyber Ireland 2022 report. "
            "Use this to find narrative text, statistics, and general information. "
            "Args: query (str), n_results (int, optional, default 8)."
        ),
        "parameters": {
            "query": {"type": "string", "required": True},
            "n_results": {"type": "integer", "required": False, "default": 8},
        },
    },
    "search_tables": {
        "fn": search_tables,
        "description": (
            "Semantic search over tables in the Cyber Ireland 2022 report. "
            "Use this to find regional data, statistics tables, and comparative data. "
            "Args: query (str), n_results (int, optional, default 8)."
        ),
        "parameters": {
            "query": {"type": "string", "required": True},
            "n_results": {"type": "integer", "required": False, "default": 8},
        },
    },
    "get_page_content": {
        "fn": get_page_content,
        "description": (
            "Retrieve the full raw text and tables from a specific page number. "
            "Use this to verify citations or get complete context from a known page. "
            "Args: page_number (int)."
        ),
        "parameters": {
            "page_number": {"type": "integer", "required": True},
        },
    },
    "calculate": {
        "fn": calculate,
        "description": (
            "Perform mathematical calculations safely. Use for any arithmetic, "
            "percentages, CAGR, growth rates, etc. Never do math in your head. "
            "Args: expression (str) — e.g. '(17000/5000)**(1/8) - 1'."
        ),
        "parameters": {
            "expression": {"type": "string", "required": True},
        },
    },
}
