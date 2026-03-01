"""Central configuration for the autonomous intelligence system."""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────
PDF_PATH = os.path.join(os.path.dirname(__file__),
                        "State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf")
CHROMA_DB_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
LOGS_DIR = os.path.join(os.path.dirname(__file__), "logs")

# ── LLM Provider ──────────────────────────────────────────────────────
# Supported: "groq" (recommended, 30 RPM free) or "gemini" (5 RPM free)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")

# ── Groq (recommended — 30 RPM / 14,400 RPD free tier) ────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.1-8b-instant"  # 14,400 RPD / 6,000 TPM free tier (70B daily quota exhausted)

# ── Gemini (fallback — 5 RPM / ~20 RPD free tier) ─────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-2.5-flash"

# ── Embedding ──────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ── Chunking ───────────────────────────────────────────────────────────
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 200       # overlap characters

# ── Retrieval ──────────────────────────────────────────────────────────
TEXT_COLLECTION = "text_chunks"
TABLE_COLLECTION = "table_chunks"
TOP_K = 8
