"""
app/main.py
-----------
FastAPI application.

Endpoints:
  POST /query      – Ask a question
  POST /ingest     – Add documents (file upload or URLs)
  GET  /documents  – List indexed sources
  POST /feedback   – Submit thumbs-up/down feedback
  GET  /health     – Liveness check
"""

from __future__ import annotations

import os
import uuid
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import settings
from app.graph import build_graph
from app.ingestion import ingest_corpus, ingest_file, ingest_url
from app.state import GraphState
from app.vector_store import get_store


# App setup 

app = FastAPI(
    title="RAG Technical Documentation Assistant",
    version="1.0.0",
    description="Self-corrective RAG pipeline built with LangGraph + ChromaDB + Groq",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_feedback_store: Dict[str, dict] = {}
_session_history: Dict[str, List[dict]] = {}


# Startup 

@app.on_event("startup")
async def startup_event():
    print("Building LangGraph workflow...")
    build_graph()

    if os.path.isdir(settings.corpus_dir):
        files = [f for f in os.listdir(settings.corpus_dir)
                 if os.path.isfile(os.path.join(settings.corpus_dir, f))]
        if files and get_store().count() == 0:
            print(f"Auto-ingesting {len(files)} files from corpus/...")
            ingest_corpus()

    print("Ready.")


# Pydantic models

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    query_id: str
    question: str
    answer: str
    citations: List[str]
    rewritten_query: str
    retry_count: int
    fallback_used: bool
    hallucination_check: Optional[str]


class IngestResponse(BaseModel):
    ingested: List[dict]
    total_chunks: int


class FeedbackRequest(BaseModel):
    query_id: str
    rating: str = Field(..., pattern="^(up|down)$")
    comment: Optional[str] = None


class FeedbackResponse(BaseModel):
    status: str
    query_id: str


# Endpoints 

@app.get("/health")
async def health():
    store = get_store()
    return {
        "status": "ok",
        "indexed_chunks": store.count(),
        "indexed_sources": len(store.list_sources()),
    }


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    graph = build_graph()
    query_id = str(uuid.uuid4())
    session_id = req.session_id or str(uuid.uuid4())
    chat_history = _session_history.get(session_id, [])

    initial_state: GraphState = {
        "query_id": query_id,
        "original_query": req.question,
        "session_id": session_id,
        "chat_history": chat_history,
        "rewritten_query": "",
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "grading_notes": "",
        "answer": "",
        "citations": [],
        "hallucination_check": None,
        "retry_count": 0,
        "fallback_used": False,
        "web_search_results": [],
        "error": None,
    }

    try:
        final_state: GraphState = graph.invoke(initial_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {e}")

    _session_history.setdefault(session_id, [])
    _session_history[session_id].append({"role": "user", "content": req.question})
    _session_history[session_id].append(
        {"role": "assistant", "content": final_state.get("answer", "")}
    )
    _session_history[session_id] = _session_history[session_id][-10:]

    return QueryResponse(
        query_id=query_id,
        question=req.question,
        answer=final_state.get("answer", ""),
        citations=final_state.get("citations", []),
        rewritten_query=final_state.get("rewritten_query", req.question),
        retry_count=final_state.get("retry_count", 0),
        fallback_used=final_state.get("fallback_used", False),
        hallucination_check=final_state.get("hallucination_check"),
    )


# Two separate ingest endpoints to avoid FastAPI conflict

@app.post("/ingest", response_model=IngestResponse)
async def ingest_url_endpoint(url: str = Form(...)):
    """Ingest a single URL."""
    ingested = []
    try:
        result = ingest_url(url)
        ingested.append(result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to ingest URL: {e}")

    total_chunks = sum(r.get("chunks", 0) for r in ingested)
    return IngestResponse(ingested=ingested, total_chunks=total_chunks)


@app.post("/ingest/files", response_model=IngestResponse)
async def ingest_files_endpoint(files: List[UploadFile] = File(...)):
    """Ingest file uploads."""
    import tempfile
    ingested = []

    for upload in files:
        suffix = os.path.splitext(upload.filename or "doc.txt")[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await upload.read())
            tmp_path = tmp.name

        try:
            result = ingest_file(tmp_path)
            result["source"] = upload.filename or tmp_path
            ingested.append(result)
        finally:
            os.unlink(tmp_path)

    total_chunks = sum(r.get("chunks", 0) for r in ingested)
    return IngestResponse(ingested=ingested, total_chunks=total_chunks)


@app.get("/documents")
async def list_documents():
    store = get_store()
    sources = store.list_sources()
    return {
        "sources": sources,
        "total_sources": len(sources),
        "total_chunks": store.count(),
    }


@app.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(req: FeedbackRequest):
    _feedback_store[req.query_id] = {
        "query_id": req.query_id,
        "rating": req.rating,
        "comment": req.comment,
    }
    return FeedbackResponse(status="recorded", query_id=req.query_id)