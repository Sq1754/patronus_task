"""FastAPI Application — exposes the /query endpoint for the agentic system."""

from __future__ import annotations

import os
import sys

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from loguru import logger

import config
from agent.agent import run_agent

# ── Configure logging ──────────────────────────────────────────────────────
os.makedirs(config.LOGS_DIR, exist_ok=True)
logger.add(
    os.path.join(config.LOGS_DIR, "api.log"),
    rotation="10 MB",
    level="DEBUG",
)

# ── FastAPI App ────────────────────────────────────────────────────────────
app = FastAPI(
    title="Cyber Ireland 2022 — Autonomous Intelligence System",
    description=(
        "An agentic RAG backend that ingests the Cyber Ireland 2022 Report "
        "and answers complex, multi-step queries with citations and calculations."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ──────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str


class TraceStep(BaseModel):
    step: int
    type: str
    thought: str | None = None
    tool: str | None = None
    args: dict | None = None
    result_preview: str | None = None
    content: str | None = None
    answer: str | None = None


class Citation(BaseModel):
    page: int
    snippet: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    trace: list[dict]
    citations: list[Citation]
    total_steps: int
    timestamp: str


# ── Endpoints ──────────────────────────────────────────────────────────────
@app.get("/")
def root():
    """Health check."""
    return {
        "status": "online",
        "system": "Cyber Ireland 2022 — Autonomous Intelligence System",
        "endpoints": {
            "POST /query": "Submit a query to the agentic system",
            "GET /health": "System health check",
        },
    }


@app.get("/health")
def health():
    """System health check."""
    from etl.loader import get_collections

    try:
        text_col, table_col = get_collections()
        model_info = (
            f"{config.LLM_PROVIDER}: {config.GROQ_MODEL}"
            if config.LLM_PROVIDER == "groq"
            else f"{config.LLM_PROVIDER}: {config.GEMINI_MODEL}"
        )
        return {
            "status": "healthy",
            "text_chunks": text_col.count(),
            "table_chunks": table_col.count(),
            "llm_provider": config.LLM_PROVIDER,
            "model": model_info,
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"System not ready: {str(e)}")


@app.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest):
    """
    Submit a query to the autonomous intelligence system.

    The agent will:
    1. Search the document for relevant information
    2. Use tools for math calculations when needed
    3. Verify citations by checking page content
    4. Return a detailed answer with execution traces
    """
    logger.info(f"Query received: {request.query}")

    try:
        result = run_agent(request.query)
        logger.info(
            f"Query answered in {result['total_steps']} steps. "
            f"Citations: {result['citations']}"
        )
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
