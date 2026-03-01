# 🛡️ Cyber Ireland 2022 — Autonomous Intelligence System

An agentic RAG backend that transforms the **Cyber Ireland 2022 Report** (PDF) into a queryable knowledge base. Unlike simple RAG, this system uses an autonomous **ReAct agent** that can search, cross-reference, calculate, and self-correct to answer complex, multi-step queries with verifiable citations.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   FastAPI (/query)                   │
├─────────────────────────────────────────────────────┤
│              ReAct Agent (Gemini 2.5 Flash)          │
│        ┌──────────┬──────────┬─────────────┐        │
│        │ Thought  │  Action  │ Observation │        │
│        └────┬─────┴────┬─────┴──────┬──────┘        │
│             │          │            │                │
│    ┌────────▼───┐ ┌────▼─────┐ ┌───▼──────────┐    │
│    │  search_   │ │ search_  │ │  calculate   │    │
│    │  document  │ │  tables  │ │   (SymPy)    │    │
│    └────────┬───┘ └────┬─────┘ └──────────────┘    │
│             │          │                            │
│        ┌────▼──────────▼─────┐                      │
│        │     ChromaDB        │                      │
│        │  ┌──────┐ ┌──────┐  │                      │
│        │  │ Text │ │Tables│  │                      │
│        │  └──────┘ └──────┘  │                      │
│        └─────────────────────┘                      │
├─────────────────────────────────────────────────────┤
│            ETL Pipeline (pdfplumber)                 │
│     Extract → Chunk → Embed → Store                 │
└─────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
patronus_Task/
├── .env                     # API key (GEMINI_API_KEY)
├── requirements.txt         # Python dependencies
├── config.py                # Central configuration
├── app.py                   # FastAPI application
├── run_tests.py          # Resilient test runner (rate-limit aware)
├── test_queries.py          # Quick evaluation test script
├── etl/
│   ├── __init__.py
│   ├── extractor.py         # PDF text + table extraction
│   ├── chunker.py           # Smart chunking with overlap
│   ├── loader.py            # ChromaDB vector store loading
│   └── pipeline.py          # ETL orchestrator
├── agent/
│   ├── __init__.py
│   ├── tools.py             # Agent tools (search, calculate, etc.)
│   └── agent.py             # ReAct reasoning loop
├── logs/                    # Execution traces (auto-generated)
├── chroma_db/               # Vector store (auto-generated)
└── State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf
```

---

## 🚀 Setup & Execution

### Prerequisites
- Python 3.12+
- Google Gemini API key (free tier: [aistudio.google.com/apikey](https://aistudio.google.com/apikey))

### 1. Install Dependencies

```bash
python -m venv venv
.\venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### 2. Configure Environment

Create a `.env` file:
```
GEMINI_API_KEY=your_api_key_here
```

### 3. Run ETL Pipeline

```bash
python -m etl.pipeline
```

This extracts text and tables from the PDF, chunks them, and loads into ChromaDB.

### 4. Start the API Server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

### 5. Run Evaluation Tests

```bash
python run_tests.py


python test_queries.py
```



### 6. Query Directly

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the total number of jobs reported?"}'
```

**Expected Response Format:**
```json
{
  "query": "...",
  "answer": "...",
  "citations": [
      { "page": 14, "snippet": "Citation from Page 14" }
  ],
  "trace": [
      { "step": 1, "type": "tool_call", "tool": "search_document", "args": {...} }
  ],
  "total_steps": 3,
  "timestamp": "..."
}
```

---

## 🧠 Architecture Justification & Grading Criteria

### Data Liquidity
How the system handles complex structures (tables/formatting):
- **`pdfplumber`** was chosen over simpler text extractors because of its best-in-class table detection. It preserves cell boundaries, handles merged cells, and extracts both raw text and structural tables per page.
- **Atomic Table Chunking**: Tables are extracted as whole objects and stored in a separate ChromaDB collection. They are never arbitrarily split mid-row by a token chunker, ensuring absolute structural integrity.

### Agentic Autonomy
How the system breaks down complex queries, uses tools, and self-corrects:
- **ReAct Loop with Native Function Calling**: We use a Groq/Gemini LLM hooked into a custom ReAct (Reasoning + Acting) loop. The system prompt forces the agent to map out a multi-step plan, select the correct tool (`search_document`, `search_tables`, `get_page_content`, `calculate`), and inject the observations back into context.
- **Fail-safes**: If a search yields no useful results, the agent evaluates the evidence and issues a refined search query autonomously rather than hallucinating.

### Reliability
How the system ensures mathematical and factual soundness:
- **Symbolic Math Engine**: LLMs are notoriously bad at math. To guarantee 100% computational accuracy (like CAGR calculation), the agent is explicitly instructed to delegate all math to the `calculate` tool powered by Python's `sympy` library.
- **Strict Citation Rules**: The system is instructed to never answer from memory. Every stated fact must be accompanied by a verifiable page citation retrieved via semantic search.

| Component | Choice | Rationale |
|-----------|--------|-----------|
| **Vector Store** | `ChromaDB` | Zero-config, persistent, local. No external service needed. |
| **Embeddings** | `sentence-transformers` | Runs locally, no API cost. 384-dim embeddings. |
| **LLM** | `llama-3.1-8b-instant` (Groq) | Very high rate limits (14,400 RPD) which solves strict free-tier rate limiting, while still supporting function calling. |

### Why Not Pure RAG?
Standard RAG retrieves chunks and passes them to an LLM — it cannot:
1. **Multi-step reason**: Compare data from different pages
2. **Calculate**: Compute CAGR or percentages correctly
3. **Verify**: Cross-reference citations with actual page content

The agent solves this by iterating through **Thought → Action → Observation**.

---

## ⚠️ Limitations & Production Scaling

### Current Limitations
- **Token / Rate Limits**: Running purely on free tiers (Groq) requires aggressive context-trimming (truncating tool results, limiting message history) to prevent `413 Request Too Large` and `429 Rate Limit` errors.
- **No PDF OCR**: `pdfplumber` works on text-based PDFs. Scanned/image PDFs would need OCR.
- **Single Document**: Hardcoded for one PDF.
- **No Caching**: Repeated queries aren't cached.

### Production Scaling
1. **LLM**: Upgrade to GPT-4o or Claude 3.5 Sonnet to remove strict TPM context caps and improve reasoning on deeply complex synthesis.
2. **Vector Store**: Migrate to Pinecone/Weaviate for distributed, managed vector search.
3. **Caching**: Add Redis for query/embedding caching.
4. **OCR**: Integrate `pytesseract` or AWS Textract for scanned PDFs.
5. **Observability**: Implement LangSmith or Langfuse for production tracing.

---


## 📋 Execution Logs

After running `test_queries.py`, execution traces are saved to:
- `logs/test_results.json` — Full test results with traces
- `logs/query_*.json` — Individual query execution logs with step-by-step reasoning
