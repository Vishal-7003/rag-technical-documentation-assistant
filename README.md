# RAG Technical Documentation Assistant

A **self-corrective Retrieval-Augmented Generation** system built with LangGraph, FastAPI, ChromaDB, and Groq.

---

## Table of Contents
1. [Overview](#overview)
2. [Demo](#demo)
3. [Screenshots](#screenshots)
4. [Architecture](#architecture)
5. [Project Structure](#project-structure)
6. [Setup](#setup)
7. [Running the Application](#running-the-application)
8. [API Reference](#api-reference)
9. [Design Decisions & Tradeoffs](#design-decisions--tradeoffs)
10. [What I Would Improve](#what-i-would-improve)
11. [Assumptions](#assumptions)

---

## Overview

The system answers natural-language questions about technical documentation. A **LangGraph StateGraph** orchestrates a self-corrective pipeline:

1. **Query Analysis** - rewrites and classifies the query for better retrieval
2. **Retrieval** - semantic similarity search over a ChromaDB vector store
3. **Document Grading** - an LLM grades each chunk as relevant/irrelevant
4. **Generation** - grounded answer with source citations
5. **Hallucination Check** *(bonus)* - verifies the answer is supported by context
6. **Web Search Fallback** *(bonus, requires Tavily key)* - used when the corpus has nothing relevant

If grading finds no relevant chunks, the graph **rewrites the query and retries** (up to `MAX_RETRIES` times) before falling back to web search or giving up.

### Corpus

The default corpus includes 4 technical documentation pages:
- **FastAPI Introduction** - routing, path params, request body
- **Pydantic v2 Overview** - BaseModel, validators, field types
- **LangChain LCEL** - pipe operator, Runnable interface, RAG chain
- **ChromaDB Getting Started** - collections, querying, embedding functions

Additional documents can be added at runtime via the `/ingest` endpoint or Streamlit UI.

---

## Demo

[Watch the demo video](https://drive.google.com/file/d/1S2v42rvxBzYuurLhMBeYJMY4Tc82drM7/view?usp=sharing)

> The demo covers: asking questions, viewing pipeline details, ingesting a new URL, and the FastAPI swagger UI.

---

## Screenshots

### Answering a Question
![Q&A Screenshot](screenshots/qa_answer.png)

---

### Pipeline Details
![Pipeline Details](screenshots/pipeline_details.png)

---

### Fallback Behavior
> When no relevant context is found — `retry_count: 2`, `fallback_used: true`

![Fallback Behavior](screenshots/fallback_behavior.png)

---

### Document Ingestion & Indexed Documents

<p align="center">
  <img src="screenshots/ingestion.png" width="30%" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="screenshots/indexed_docs.png" width="30%" />
</p>

---

### FastAPI Swagger UI
![Swagger UI](screenshots/swagger.png)

---

## Architecture

```
+--------------------+
|   query_analysis   |<----------------------------------+
+--------+-----------+                                  |
         |                                              | rewrite_query
+--------v-----------+                     +------------+-----------+
|     retrieval      |                     |    increment_retry     |
+--------+-----------+                     +------------^-----------+
         |                                              |
+--------v-----------+                                  |
|  document_grading  |----------------------------------+
+--------+-----------+
         |
         +-- (relevant docs found)   ------> generation
         +-- (no docs, retries left) ------> increment_retry -> query_analysis
         +-- (no docs, Tavily on)    ------> web_search_fallback -> generation
         +-- (no docs, no Tavily)    ------> give_up -> END
                                                  |
                                       hallucination_check
                                                  |
                                                 END
```

### State Schema (GraphState)

The `GraphState` TypedDict holds all data flowing between nodes:

| Field | Type | Purpose |
|---|---|---|
| `original_query` | str | User's raw question |
| `rewritten_query` | str | Expanded query for retrieval |
| `retrieved_chunks` | List[DocumentChunk] | Raw results from vector store |
| `relevant_chunks` | List[DocumentChunk] | Grader-filtered subset |
| `answer` | str | Final generated answer |
| `citations` | List[str] | Source names referenced |
| `retry_count` | int | Tracks query-rewrite loop iterations |
| `fallback_used` | bool | Whether web search was used |
| `hallucination_check` | str | "supported" / "unsupported" / "skipped" |
| `chat_history` | List[dict] | Prior turns for conversation memory |

### Chunking Strategy

`RecursiveCharacterTextSplitter` with **chunk_size=800, overlap=100**.

- **Why 800 chars?** Technical documentation is dense. Smaller chunks risk splitting mid-explanation; larger chunks dilute similarity scores. 800 chars is roughly 2-3 paragraphs of docs prose.
- **Why recursive?** Splits prefer paragraph breaks first, then line breaks, then words - keeps semantic units together.
- **Why 100 char overlap?** Prevents answers that straddle chunk boundaries from being missed.

### Embeddings

`all-MiniLM-L6-v2` (HuggingFace sentence-transformers, runs locally, ~90 MB).

**Why local?** Zero cost, no network dependency, no API rate limits during ingestion.

### LLM

Groq's `llama-3.3-70b-versatile` (free tier, fast inference).

**Why Groq?** 14,400 free requests/day, ~500 tokens/sec, strong structured JSON output compliance needed by the grading node.

---

## Project Structure

```
rag-assistant/
├── app/
│   ├── __init__.py
│   ├── config.py          # Settings from .env
│   ├── graph.py           # LangGraph StateGraph assembly
│   ├── llm.py             # LLM + embeddings factory
│   ├── main.py            # FastAPI app + endpoints
│   ├── nodes.py           # All 4 nodes + routing functions
│   ├── ingestion.py       # File/URL loader -> vector store
│   ├── state.py           # GraphState TypedDict
│   └── vector_store.py    # ChromaDB wrapper
├── corpus/                # Technical docs (created by fetch_corpus.py)
├── screenshots/           # Screenshots for README
├── tests/
│   └── test_nodes.py
├── ui.py                  # Streamlit frontend (bonus)
├── fetch_corpus.py        # Downloads 4 docs into corpus/
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/Vishal-7003/rag-technical-documentation-assistant.git
cd rag-technical-documentation-assistant

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY (get one free at console.groq.com)
# Optionally add TAVILY_API_KEY for web-search fallback
```

### 3. Create corpus folder and fetch documents

```bash
mkdir corpus
python fetch_corpus.py
# Creates 4 markdown files inside corpus/
```

---

## Running the Application

### FastAPI server

```bash
uvicorn app.main:app --port 8000
```

The server auto-ingests `corpus/` on first startup if the vector store is empty.

Interactive docs: http://localhost:8000/docs

### Streamlit UI (bonus)

```bash
# In a second terminal
streamlit run ui.py
```

Opens at http://localhost:8501

### Tests

```bash
pytest tests/ -v
```

---

## API Reference

### `POST /query`

Ask a question.

**Request:**
```json
{
  "question": "How do I add path parameters in FastAPI?",
  "session_id": "optional-uuid-for-conversation-memory"
}
```

**Response:**
```json
{
  "query_id": "abc123",
  "question": "How do I add path parameters in FastAPI?",
  "answer": "In FastAPI, path parameters are declared in the path string...",
  "citations": ["fastapi_intro.md"],
  "rewritten_query": "FastAPI path parameters route variables URL declaration Python",
  "retry_count": 0,
  "fallback_used": false,
  "hallucination_check": "supported"
}
```

---

### `POST /ingest`

Ingest a URL into the vector store.

**Request (form data):**
```bash
curl -X POST http://localhost:8000/ingest \
  -F "url=https://docs.python.org/3/library/pathlib.html"
```

**Response:**
```json
{
  "ingested": [
    {"source": "https://docs.python.org/3/library/pathlib.html", "chunks": 85}
  ],
  "total_chunks": 85
}
```

---

### `POST /ingest/files`

Ingest file uploads.

```bash
curl -X POST http://localhost:8000/ingest/files \
  -F "files=@my_doc.md"
```

---

### `GET /documents`

List all indexed sources.

```bash
curl http://localhost:8000/documents
```

```json
{
  "sources": ["chromadb_getting_started.md", "fastapi_intro.md", "langchain_lcel.md", "pydantic_overview.md"],
  "total_sources": 4,
  "total_chunks": 42
}
```

---

### `POST /feedback`

Submit thumbs-up/down feedback on an answer.

```bash
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"query_id": "abc123", "rating": "up", "comment": "Perfect answer"}'
```

```json
{
  "status": "recorded",
  "query_id": "abc123"
}
```

---

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "indexed_chunks": 42,
  "indexed_sources": 4
}
```

---

## Design Decisions & Tradeoffs

### 1. LangGraph over a simple chain

A linear chain cannot express the retry loop (grade -> rewrite -> retrieve -> grade again). LangGraph's StateGraph makes this control flow explicit as graph edges rather than deeply nested if/else. The tradeoff is added complexity in setting up the graph, but the self-corrective behaviour is only possible with this pattern.

### 2. JSON-structured LLM outputs for grading

The grading node prompts the LLM to return structured JSON. This is more reliable than free-text parsing but still fragile under model surprises. A production system would use tool-calling with Pydantic `.with_structured_output()`.

### 3. Fail-open grading on parse errors

If the grading LLM returns malformed JSON, all chunks are passed through rather than blocking the request. This prioritises availability over precision.

### 4. Local embeddings, hosted LLM

Embedding is done locally (free, fast for small corpora). Inference is delegated to Groq (free tier). The downside is the first run downloads ~90 MB of model weights.

### 5. Separate ingest endpoints for URLs vs files

FastAPI does not handle mixing JSON body and file uploads cleanly in a single endpoint. Splitting into `/ingest` (form URL) and `/ingest/files` (multipart) avoids validation conflicts.

### 6. In-memory feedback and session store

Both are stored in Python dicts and lost on restart. A production system needs SQLite or Postgres for feedback and Redis for session history.

---

## What I Would Improve

1. **Structured outputs** - Use Pydantic `.with_structured_output()` for grading and query-analysis nodes instead of manual JSON parsing.

2. **Persistent feedback store** - Replace the in-memory dict with SQLite (quick) or Postgres (production).

3. **Re-ranker** - Add a cross-encoder re-ranking step after retrieval to improve precision before grading.

4. **Async graph execution** - Use `graph.ainvoke()` and FastAPI async endpoints for better throughput under load.

5. **Streaming responses** - Stream the generation node output token-by-token to the client.

6. **Observability** - Add LangSmith tracing to visualise node execution times and token counts.

7. **Hybrid search** - Combine dense vector search with BM25 keyword search. Technical docs have precise terminology where BM25 outperforms cosine similarity.

8. **Document deduplication** - Check if a URL is already ingested before re-adding it.

---

## Assumptions

- Corpus fits in RAM (ChromaDB pages to disk, sentence-transformers loads model into memory).
- Single instance, single process (no distributed concerns).
- Groq free tier (14,400 req/day) is sufficient for demo usage.
- Feedback is informational only - no fine-tuning or re-ranking based on it.
